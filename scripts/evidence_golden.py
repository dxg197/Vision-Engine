"""Golden vectors so mobile/core.js and vision_engine/evidence.py hash records identically, and decide() matches.
python scripts/evidence_golden.py mobile/tests/evidence_golden.json"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vision_engine import evidence  # noqa: E402
from vision_engine.station import decide  # noqa: E402

recs = [
    {"schema": evidence.SCHEMA, "request_id": "req-1", "result_id": "res-1", "seq": 1, "previous_audit_hash": "genesis",
     "measurements": {"score": 1e-05, "ratio": 0.8500000000000001, "threshold": 2.3276, "big": 1e21, "zero": -0.0, "one": 1.0},
     "quality_flags": [], "outcome": None, "operator_id": "Zoë", "nested": [{"b": 2, "a": [1.5e-06, 7]}]},
    {"schema": evidence.SCHEMA, "request_id": "req-2", "result_id": "res-2", "text": "line\nbreak \"quoted\" \\ tab\t  ",
     "measurements": {"ratio": 123.456, "tiny": 5e-324, "neg": -2.5e-08}},
]
cases = [(0.5, 0.2, 60, 0.15), (0.9, 0.2, 60, 0.15), (1.3, 0.2, 60, 0.15), (0.2, 0.1, 1.0, 0.15), (3.0, 1.6, 60, 0.15),
         (0.85, 0.3, 5, 0.15), (0.7, 0.79, 60, 0.15), (0.7, 0.81, 60, 0.15)]
json.dump({"records": [{"record": r, "canonical": evidence.canonical(r).decode(), "record_hash": evidence.record_hash(r)}
                       for r in recs],
           "decide": [{"args": list(c), "outcome": decide(*c)[0], "flags": decide(*c)[1]} for c in cases]},
          open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
print("wrote", sys.argv[1])
