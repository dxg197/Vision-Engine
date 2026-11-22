#!/usr/bin/env python3
"""Score the card and banknote reference test (docs/PREREG_CARD_BILL_DETECTION.md).

Usage:
    python scripts/score_card_bill.py --renders DIR --results RESULTS.jsonl --first 1 --last 2000 \
        [--paper-baseline BASE.jsonl --paper-now NOW.jsonl --paper-tests-passed] [--json OUT.json]

DIR holds <seed>.json truth files from scripts/render_card_bill.py; RESULTS.jsonl is written by
`cargo run --release --features cli --example reference_eval -- renders DIR FIRST LAST RESULTS.jsonl`
(references ["id1_card", "us_banknote"], profile diamond-mobile, each render run with its true intrinsics and
without intrinsics). Criteria C1-C5 are judged in the with-intrinsics mode only (clarification made before
the held-out run, docs/PREREG_CARD_BILL_DETECTION.md); the without-intrinsics runs are reported
descriptively: cards and banknotes must then be refused, and the number refused with the reason
"card and banknote references need camera intrinsics" is counted (any returned reference there is listed).

Outcomes per render: Hit = the right reference with corner RMS <= 3 px against the truth (the projected
straight-edge rectangle; corners compared clockwise, minimum over the four cyclic starts); Wrong = any other
returned reference, or the right one with RMS > 3 px; Miss = nothing returned ("ok" null). On a negative any
returned reference is a detection.

C6 (paper unchanged): the `reference_eval paper` output before the change (BASE) and now (NOW) must be
byte-identical, and the paper parity tests must pass (`--paper-tests-passed`, set by the caller after
`cargo test --test paper_parity` and `cargo test --no-default-features --test paper_parity` pass).
"""
import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

MODES = ("with_intrinsics", "without_intrinsics")
JUDGED_MODE = "with_intrinsics"
NEEDS_INTRINSICS = "card and banknote references need camera intrinsics"
HIT_RMS_PX = 3.0
THRESHOLDS = {"C1": 0.80, "C2": 0.70, "C3": 0.01, "C4": 0.02, "C5": 0.05}


def corner_rms(found, truth):
    def cw(q):
        a = sum(q[i][0] * q[(i + 1) % 4][1] - q[(i + 1) % 4][0] * q[i][1] for i in range(4))
        return q if a > 0 else [q[0], q[3], q[2], q[1]]
    f, t = cw(found), cw(truth)
    best = math.inf
    for s in range(4):
        e = sum((f[(i + s) % 4][0] - t[i][0]) ** 2 + (f[(i + s) % 4][1] - t[i][1]) ** 2 for i in range(4)) / 4
        best = min(best, math.sqrt(e))
    return best


def outcome(truth, result):
    ok = result.get("ok") if "error" not in result else None
    if "error" in result:
        raise SystemExit(f"seed {truth['seed']}: detector error {result['error']}")
    returned = ok is not None and ok.get("reference") is not None
    if truth["kind"] == "negative":
        return ("detection" if returned else "nothing"), None, (ok or {}).get("reference")
    if not returned:
        return "miss", None, None
    rms = corner_rms(ok["corners"], truth["corners"])
    if ok["reference"] == truth["reference"] and rms <= HIT_RMS_PX:
        return "hit", rms, ok["reference"]
    return "wrong", rms, ok["reference"]


def bins(t):
    tilt = t["tilt_deg"]
    area = t["area_fraction"]
    face = t["face"]
    if t["kind"] == "card":
        face = f"{t['face']}" + ("+emboss" if t["emboss"] else "")
    return {
        "background": t["background"],
        "tilt": "0-10" if tilt < 10 else "10-20" if tilt < 20 else "20-30" if tilt < 30 else "30-40",
        "size": "4-8%" if area < 0.08 else "8-12%" if area < 0.12 else "12-18%" if area < 0.18 else "18-25%+",
        "face": face,
        "colour": t["colour"],
    }


def rate(n, d):
    return n / d if d else None


def score_mode(truths, results, mode):
    pos = defaultdict(lambda: defaultdict(int))
    errors = defaultdict(list)
    desc = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    neg = defaultdict(lambda: [0, 0])
    wrong_cases, neg_cases = [], []
    for seed, t in truths.items():
        o, rms, ref = outcome(t, results[seed][mode])
        if t["kind"] == "negative":
            neg[t["negative_type"]][0] += 1
            if o == "detection":
                neg[t["negative_type"]][1] += 1
                neg_cases.append({"seed": seed, "type": t["negative_type"], "reported": ref})
            continue
        pos[t["kind"]][o] += 1
        if rms is not None and o == "hit":
            errors[t["kind"]].append(rms)
        if o == "wrong":
            wrong_cases.append({"seed": seed, "kind": t["kind"], "reported": ref, "rms": rms})
        for k, v in bins(t).items():
            cell = desc[f"{t['kind']}/{k}"][v]
            cell[0] += 1
            cell[1] += o == "hit"
    refused = sum(1 for seed in truths if results[seed][mode].get("ok") is None
                  and results[seed][mode].get("reason") == NEEDS_INTRINSICS)
    n_card = sum(pos["card"].values())
    n_bill = sum(pos["banknote"].values())
    n_neg = sum(v[0] for v in neg.values())
    business = neg.get("business_card", [0, 0])
    business_as_card = sum(1 for c in neg_cases if c["type"] == "business_card" and c["reported"] == "id1_card")
    values = {
        "C1": rate(pos["card"]["hit"], n_card),
        "C2": rate(pos["banknote"]["hit"], n_bill),
        "C3": rate(pos["card"]["wrong"] + pos["banknote"]["wrong"], n_card + n_bill),
        "C4": rate(sum(v[1] for v in neg.values()), n_neg),
        "C5": rate(business_as_card, business[0]),
    }
    passed = {
        "C1": values["C1"] is not None and values["C1"] >= THRESHOLDS["C1"],
        "C2": values["C2"] is not None and values["C2"] >= THRESHOLDS["C2"],
        "C3": values["C3"] is not None and values["C3"] <= THRESHOLDS["C3"],
        "C4": values["C4"] is not None and values["C4"] <= THRESHOLDS["C4"],
        "C5": values["C5"] is not None and values["C5"] <= THRESHOLDS["C5"],
    }
    return {
        "counts": {"card": dict(pos["card"]), "banknote": dict(pos["banknote"]), "card_n": n_card,
                   "banknote_n": n_bill, "negative_n": n_neg,
                   "negatives_by_type": {k: {"n": v[0], "detections": v[1]} for k, v in sorted(neg.items())},
                   "business_card_as_id1": business_as_card, "refused_needs_intrinsics": refused},
        "criteria": {k: {"value": values[k], "threshold": THRESHOLDS[k], "pass": passed[k]} for k in values},
        "median_corner_rms_px_hits": {k: (statistics.median(v) if v else None) for k, v in errors.items()},
        "hit_rate_by": {k: {b: {"n": c[0], "hit_rate": rate(c[1], c[0])} for b, c in sorted(v.items(), key=lambda x: str(x[0]))}
                        for k, v in sorted(desc.items())},
        "wrong_cases": wrong_cases,
        "negative_detections": neg_cases,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--renders", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--first", type=int, required=True)
    ap.add_argument("--last", type=int, required=True)
    ap.add_argument("--paper-baseline")
    ap.add_argument("--paper-now")
    ap.add_argument("--paper-tests-passed", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args()
    seeds = range(a.first, a.last + 1)
    truths = {s: json.load(open(Path(a.renders) / f"{s}.json")) for s in seeds}
    results = {}
    for line in open(a.results):
        r = json.loads(line)
        results[r["seed"]] = r
    missing = [s for s in seeds if s not in results]
    if missing:
        raise SystemExit(f"{len(missing)} seeds have no result (first {missing[:5]})")
    report = {"seeds": [a.first, a.last], "judged_mode": JUDGED_MODE,
              "modes": {m: score_mode(truths, results, m) for m in MODES}}
    if a.paper_baseline and a.paper_now:
        same = Path(a.paper_baseline).read_bytes() == Path(a.paper_now).read_bytes()
        report["C6"] = {"paper_outputs_identical": same, "paper_tests_passed": a.paper_tests_passed,
                        "pass": same and a.paper_tests_passed}
    else:
        report["C6"] = {"pass": None, "note": "paper outputs not supplied"}
    ms = [results[s][k] for s in seeds for k in ("ms_with", "ms_without")]
    report["timing_ms"] = {"median": statistics.median(ms), "max": max(ms)}
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1))
    for m in MODES:
        r = report["modes"][m]
        label = "JUDGED" if m == JUDGED_MODE else "descriptive only (must refuse)"
        print(f"== {m} [{label}]: refused for lack of intrinsics {r['counts']['refused_needs_intrinsics']} of {len(truths)}")
        print(f"   cards {r['counts']['card']} of {r['counts']['card_n']}, banknotes {r['counts']['banknote']} "
              f"of {r['counts']['banknote_n']}, negatives {r['counts']['negative_n']}")
        for k, c in r["criteria"].items():
            v = "n/a" if c["value"] is None else f"{100 * c['value']:.2f}%"
            verdict = ('PASS' if c['pass'] else 'FAIL') if m == JUDGED_MODE else '(not judged)'
            print(f"   {k}: {v} (threshold {100 * c['threshold']:.0f}%) {verdict}")
        print(f"   median corner RMS of hits: {r['median_corner_rms_px_hits']}")
        print(f"   negatives by type: {r['counts']['negatives_by_type']}")
        for k, v in r["hit_rate_by"].items():
            cells = ", ".join(f"{b} {100 * c['hit_rate']:.0f}% ({c['n']})" for b, c in v.items())
            print(f"   {k}: {cells}")
    print(f"C6: {report['C6']}")
    print(f"timing: {report['timing_ms']}")


if __name__ == "__main__":
    main()
