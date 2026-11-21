"""Truth scoring: point-to-nearest-true-surface distance within r px of each observation."""
import json, numpy as np
def load_truth(case_dir):
    tr = json.load(open(f"{case_dir}/truth/truth.json")); tf = {}
    for f in tr["frames"]:
        z = np.load(f"{case_dir}/truth/frame-{f['frame_index']:03d}.npz", allow_pickle=False)
        tf[f["frame_index"]] = dict(pose=np.asarray(f["world_from_camera"], float), depth=z["depth_z_m"], lab=z["instance_labels"])
    return tr, tf
def point_errors(rep, tf, r=3):
    K = rep["frames"][0]["intrinsics"]; out = []
    for p in rep["points"]:
        X = np.asarray(p["point_world_m"]); per = []; edge = False; labs = set()
        for o in p["observations"]:
            t = tf[o["frame_id"]]; x, y = o["pixel"]; ix, iy = int(round(x)), int(round(y))
            ys, xs = np.mgrid[max(iy-r,0):min(iy+r+1,t["depth"].shape[0]), max(ix-r,0):min(ix+r+1,t["depth"].shape[1])]
            z = t["depth"][ys, xs]; ok = np.isfinite(z)
            if np.nanmax(z)-np.nanmin(z) > .05: edge = True
            rays = np.stack([(xs-K["cx"])/K["fx"], (ys-K["cy"])/K["fy"], np.ones_like(xs, float)], -1)[ok]*z[ok][:, None]
            W = rays @ t["pose"][:3,:3].T + t["pose"][:3,3]
            d = np.linalg.norm(W-X, axis=1); per.append(d.min()); labs.add(int(t["lab"][iy, ix]))
        out.append(dict(err=float(np.median(per)), edge=edge, n=len(p["observations"]), obj=max(labs) > 0))
    return out
if __name__ == "__main__":
    import sys
    root = sys.argv[1]
    for case in ["baseline", "size_outlier", "blur_noise", "low_texture"]:
        rep = json.load(open(f"{root}/{case}/reconstruction.json")); _, tf = load_truth(f"{root}/{case}")
        rows = point_errors(rep, tf); e = np.array([r["err"] for r in rows]); edge = np.array([r["edge"] for r in rows]); n = np.array([r["n"] for r in rows])
        print(f"{case}: {len(e)} pts; >50mm off-surface: {np.sum(e>.05)} ({np.mean(e>.05):.1%}); edge {np.sum((e>.05)&edge)}, interior {np.sum((e>.05)&~edge)}; 2-view {np.sum((e>.05)&(n==2))}; median {1000*np.median(e):.1f} mm p99 {1000*np.percentile(e,99):.0f}")
