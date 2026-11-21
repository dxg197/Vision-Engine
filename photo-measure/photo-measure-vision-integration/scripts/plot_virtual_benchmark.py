"""Plot actual virtual-lab inputs, recovered geometry, and recorded outcomes."""
from pathlib import Path
import argparse
import json
import itertools

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--doc-output", type=Path)
    args = parser.parse_args()
    summary = json.loads((args.results / "benchmark.json").read_text())
    cases = {case["scenario"]: case for case in summary["cases"]}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig = plt.figure(figsize=(13.5, 10), facecolor="white")
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=.18, wspace=.14)
    for column, (scenario, title, subtitle) in enumerate([
        ("baseline", "Virtual room: equal-sized objects", "Each box: 22 × 30 × 18 cm; different distances"),
        ("size_outlier", "Controlled variation: one wider object", "Green box: 28.6 cm wide; other dimensions unchanged")]):
        ax = fig.add_subplot(grid[0, column])
        ax.imshow(Image.open(args.results / scenario / "inputs/frame-004.png"))
        ax.axis("off")
        ax.set_title(title, loc="left", fontweight="bold", fontsize=13, pad=23)
        ax.text(0, 1.025, subtitle, transform=ax.transAxes, fontsize=10, color="#445365")
    ax = fig.add_subplot(grid[1, 0], projection="3d")
    reconstruction = json.loads((args.results / "baseline/reconstruction.json").read_text())
    truth = json.loads((args.results / "baseline/truth/truth.json").read_text())
    for obj in truth["objects"]:
        low, high = np.array(obj["bounds_min_m"]), np.array(obj["bounds_max_m"])
        vertices = [np.array([high[i] if bits[i] else low[i] for i in range(3)])
                    for bits in itertools.product([0, 1], repeat=3)]
        for a, b in itertools.combinations(vertices, 2):
            if np.count_nonzero(a != b) == 1:
                ax.plot([a[0], b[0]], [a[2], b[2]], [a[1], b[1]], color="#263b50", lw=1.1, alpha=.8)
    points = np.asarray([point["point_world_m"] for point in reconstruction.get("points", [])])
    if len(points):
        ax.scatter(points[:, 0], points[:, 2], points[:, 1], s=1.8, c="#168ba1", alpha=.65, depthshade=False)
    ax.set_xlim(-.6, .6); ax.set_ylim(-.1, .8); ax.set_zlim(-.55, .2)
    ax.set_box_aspect([1.2, .9, .75]); ax.view_init(elev=23, azim=-63)
    ax.set_xlabel("X (m)", labelpad=3); ax.set_ylabel("Depth axis (m)", labelpad=3); ax.set_zlabel("Height (m)", labelpad=3)
    ax.tick_params(labelsize=8)
    ax.set_title("Recovered scene region and true outlines", loc="left", fontweight="bold", fontsize=12, pad=8)
    ax.text2D(0, -.06, "Scene-region view; table includes all scored points.\nTrue geometry is used only after reconstruction.", transform=ax.transAxes, fontsize=9, color="#445365")
    table_ax = fig.add_subplot(grid[1, 1]); table_ax.axis("off")
    table_ax.text(0, .98, "Recorded benchmark outcomes", fontweight="bold", fontsize=13, transform=table_ax.transAxes)
    labels = {"baseline": "Equal boxes", "size_outlier": "Wider box", "blur_noise": "Blur + noise",
              "low_texture": "Low texture", "pure_rotation": "Rotation only", "missing_reference": "No reference"}
    rows = []
    for case in summary["cases"]:
        value = case["metrics"]["object_depth_absolute_error_m"]["median"]
        errors = case["metrics"]["object_depth_absolute_error_m"]
        error = f"{1000*value:.1f} / {1000*errors['p90']:.1f}" if value is not None else "—"
        maximum = f"{1000*errors['maximum']:.0f}" if value is not None else "—"
        status = "Retake" if case["status"] == "retake" else "Reconstructed"
        rows.append([labels[case["scenario"]], status, error, maximum])
    table = table_ax.table(cellText=rows, colLabels=["Scene", "App result", "Median / p90*", "Worst*"],
                          cellLoc="left", colLoc="left", bbox=[0, .30, 1, .60], colWidths=[.26, .27, .32, .15])
    table.auto_set_font_size(False); table.set_fontsize(9)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#dbe3e9"); cell.set_linewidth(.6)
        cell.set_facecolor("#e9f1f6" if row == 0 else "white" if row % 2 else "#f6f8fa")
        if row == 0: cell.set_text_props(fontweight="bold")
    table_ax.text(0, .23, "*Depth errors in mm, on supported visible object points.\nRetake means measurements were withheld.",
                  fontsize=9, color="#445365", va="top", linespacing=1.5, transform=table_ax.transAxes)
    table_ax.text(0, .10, "Low-texture scan was accepted despite large errors.\nEven the baseline retained severe point outliers.",
                  fontsize=9.5, fontweight="bold", color="#963e34", va="top", linespacing=1.5, transform=table_ax.transAxes)
    fig.suptitle("Diamond Photo Measure · Virtual-world validation", x=.055, ha="left", fontsize=20, fontweight="bold", y=.985)
    fig.text(.055, .943, "A moving camera sees rendered images; a separate evaluator knows the exact scene.", fontsize=11, color="#445365")
    fig.text(.055, .025, "Controlled synthetic raster simulation. These results do not establish phone accuracy or automatic defect detection.", fontsize=10, color="#445365")
    fig.subplots_adjust(left=.055, right=.975, top=.89, bottom=.10)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=145, facecolor="white")
    plt.close(fig)
    print(args.output.resolve())
    if args.doc_output:
        doc_fig, doc_axes = plt.subplots(1, 2, figsize=(8.5, 3.5), facecolor="white")
        for axis, scenario, heading, detail in zip(doc_axes,
                ["baseline", "size_outlier"], ["Equal-sized boxes", "One box is 30% wider"],
                ["All: 22 × 30 × 18 cm", "Green box width: 28.6 cm"]):
            axis.imshow(Image.open(args.results / scenario / "inputs/frame-004.png"))
            axis.axis("off")
            axis.set_title(heading, fontsize=13, fontweight="bold", loc="left", pad=21)
            axis.text(0, 1.03, detail, transform=axis.transAxes, fontsize=10, color="#445365")
        doc_fig.subplots_adjust(left=.01, right=.99, top=.84, bottom=.05, wspace=.08)
        args.doc_output.parent.mkdir(parents=True, exist_ok=True)
        doc_fig.savefig(args.doc_output, dpi=190, facecolor="white")
        plt.close(doc_fig)
        print(args.doc_output.resolve())


if __name__ == "__main__":
    main()
