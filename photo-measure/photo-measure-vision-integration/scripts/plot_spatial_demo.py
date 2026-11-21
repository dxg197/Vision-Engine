"""Draw a reproducible comparison of the rendered input and recovered geometry.

Matplotlib is optional and used only for this documentation figure.
"""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, default=ROOT / "examples/spatial/results/scan.json")
    parser.add_argument("--output", type=Path, default=ROOT / "examples/spatial/reconstruction_preview.png")
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    xyz = np.asarray([p["point_world_m"] for p in report["points"]])
    fig = plt.figure(figsize=(15, 6.8), facecolor="#f5f6f0")
    fig.suptitle("Diamond 3D Scan", x=.045, y=.965, ha="left", fontsize=25, weight="bold", color="#173c3b")
    fig.text(.045, .892, "One verified reference puts the connected reconstruction into real units.", fontsize=13, color="#486159")
    left = fig.add_axes([.04, .17, .45, .65])
    left.imshow(Image.open(ROOT / "examples/spatial/frame-000.png"))
    left.axis("off")
    left.set_title("A source view from the generated clip", loc="left", fontsize=13, pad=12, color="#173c3b")
    right = fig.add_axes([.53, .13, .43, .71], projection="3d", facecolor="#f5f6f0")
    colors = np.where(xyz[:, 2] < .08, "#be8a38", np.where(xyz[:, 2] < .26, "#267b7a", np.where(xyz[:, 2] < .41, "#3e858e", "#3863a0")))
    right.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=colors, s=3, alpha=.65, depthshade=False)
    right.set_title("Reconstructed visible points at different depths", loc="left", fontsize=13, pad=12, color="#173c3b")
    right.set_xlabel("x in metres", labelpad=7)
    right.set_ylabel("y in metres", labelpad=7)
    right.set_zlabel("z in metres", labelpad=7)
    right.set_xlim(-.52, .52);right.set_ylim(-.13, .65);right.set_zlim(-.05, .68)
    right.view_init(elev=22, azim=-62)
    right.set_box_aspect((1, .8, .75))
    right.tick_params(labelsize=9)
    for axis in (right.xaxis, right.yaxis, right.zaxis):
        axis.pane.fill=False
    fig.text(.045, .09, f"{report['quality']['registered_frame_count']} registered views   •   {len(report['points']):,} tracked 3D points   •   {len(report.get('dense',{}).get('points',[])):,} additional stereo samples", fontsize=11, color="#173c3b")
    fig.text(.045, .035, "Synthetic functional example. Visible surfaces only; phone accuracy and defect detection have not been validated.", fontsize=10, color="#62716d")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
