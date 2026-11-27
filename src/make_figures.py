"""Recreate the report figures from the Kaggle files and held-out predictions."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd
from PIL import Image

from soil_grain_solution import DIAMETERS, crop_box, load_cameras, read_groups, find_file

INK = "#202e33"
TEAL = "#006c63"
RUST = "#af512e"
GREY = "#627378"
PALE = "#eaf1ef"
GRID = "#d9e0df"
TICKS = [0.002, 0.02, 0.2, 2, 20, 200]
TICK_LABELS = ["0.002", "0.02", "0.2", "2", "20", "200"]


def save(fig, path):
    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)


def axes(ax, ylabel=True):
    ax.set_xscale("log")
    ax.set_xlim(0.0017, 240)
    ax.set_ylim(-3, 104)
    ax.set_xticks(TICKS, TICK_LABELS)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.minorticks_off()
    ax.set_xlabel("Grain diameter (mm, log scale)")
    if ylabel:
        ax.set_ylabel("Mass finer (%)")
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#a9b5b4")
    ax.tick_params(length=2.5, color="#a9b5b4", labelsize=9)


def examples(groups, labels, output):
    fig, axs = plt.subplots(1, 3, figsize=(7.8, 2.76))
    fig.subplots_adjust(left=0.004, right=0.996, bottom=0.16, top=0.91, wspace=0.09)
    for ax, sid in zip(axs, ["H368", "H038", "H405"]):
        path, cam = groups[sid][0]
        with Image.open(path) as image:
            crop = image.crop(crop_box(image.size, cam, "adjusted")).convert("RGB")
            ax.imshow(crop.resize((410, 410), Image.Resampling.LANCZOS))
        ax.set_axis_off()
        ax.set_title(sid, color=INK, fontsize=12, weight="bold", pad=3)
        proportion = labels.loc[sid, "0.63"]
        ax.text(0.5, -0.045, f"{proportion:.1f}% finer than 0.63 mm",
                ha="center", va="top", transform=ax.transAxes, fontsize=10, color=GREY)
    save(fig, output / "soil_examples.png")


def training_curves(labels, output):
    fig, ax = plt.subplots(figsize=(7.65, 2.43))
    fig.subplots_adjust(left=0.087, right=0.986, bottom=0.23, top=0.96)
    axes(ax)
    y = labels.to_numpy(float)
    ax.plot(DIAMETERS, y.T, color="#a2beba", linewidth=0.95, alpha=0.74)
    ax.plot([], [], color="#8baaa5", linewidth=1.4, label="Individual soil")
    ax.plot(DIAMETERS, np.median(y, axis=0), color=RUST, lw=2.4, marker="o", ms=3,
            label="Median of 24 soils")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    save(fig, output / "training_curves.png")


def pipeline(output):
    fig, ax = plt.subplots(figsize=(7.7, 2.28))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    labels = [
        (0.16, 0.74, "Soil photographs", "Camera + soil ID"),
        (0.50, 0.74, "Correct image scale", "100 mm crop → 192 × 192"),
        (0.84, 0.74, "Describe each view", "50 colour and texture features"),
        (0.84, 0.25, "Pool by soil", "Mean, spread and view count"),
        (0.50, 0.25, "Fit the regression", "Standardize → PCA → Ridge"),
        (0.16, 0.25, "Predict the curve", "11 ordered percentages"),
    ]
    for x, y, title, sub in labels:
        box = FancyBboxPatch((x-0.147,y-0.148),0.294,0.296,boxstyle="round,pad=0.004,rounding_size=0.02",
                             ec="#bdd0cc",lw=1, fc=PALE)
        ax.add_patch(box)
        ax.text(x,y+0.04,title,ha="center",va="center",weight="bold",size=12,color=INK)
        ax.text(x,y-0.063,sub,ha="center",va="center",size=8.8,color=GREY)
    for start, end in [((0.311,0.74),(0.349,0.74)),((0.651,0.74),(0.689,0.74)),
                       ((0.84,0.586),(0.84,0.409)),((0.688,0.25),(0.652,0.25)),
                       ((0.348,0.25),(0.312,0.25))]:
        ax.add_patch(FancyArrowPatch(start,end,arrowstyle="-|>",mutation_scale=11,shrinkA=0,shrinkB=0,color=TEAL,lw=1.4))
    save(fig, output / "pipeline.png")


def validation_curves(pred, summary, output):
    cols = [f"{d:g}" for d in DIAMETERS]
    fig, axs = plt.subplots(1, 2, figsize=(7.75, 2.8), sharey=True)
    fig.subplots_adjust(left=0.082, right=0.98, bottom=0.20, top=0.78, wspace=0.12)
    for ax, sid in zip(axs, [summary.image_model_emd.idxmin(), summary.image_model_emd.idxmax()]):
        axes(ax, ylabel=ax is axs[0])
        row = pred.loc[sid]
        for prefix, color, style, name in [("true_", INK, "-", "Laboratory"),
                                          ("nested_image_",TEAL,"--","Adjusted image model"),
                                          ("mean_curve_",RUST,":","Training-fold mean")]:
            vals = row[[prefix + c for c in cols]].to_numpy(float)
            ax.plot(DIAMETERS, vals, color=color, linestyle=style, linewidth=1.85,
                    marker="o" if prefix=="true_" else None, ms=2.7, label=name)
        ax.set_title(f"{sid}   ·   EMD {summary.loc[sid, 'image_model_emd']:.2f}",
                     color=INK, fontsize=11, fontweight="bold")
    handles, names = axs[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.52,1.0), ncol=3,
               frameon=False, fontsize=9, columnspacing=1.6, handlelength=2.7)
    save(fig, output / "held_out_curves.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--figures", type=Path, default=Path("figures"))
    args = parser.parse_args()
    args.figures.mkdir(parents=True,exist_ok=True)
    train = pd.read_csv(find_file(args.data_dir, ("Training_labels_updated.csv", "train.csv"))).set_index("sample_id")
    ts = pd.read_csv(find_file(args.data_dir, ("sample_submission.csv",)))
    cameras = load_cameras(find_file(args.data_dir, ("ppm_updated.csv", "ppm.csv")))
    groups = read_groups(args.data_dir, train.index.tolist() + ts.sample_id.tolist(), cameras)
    pred = pd.read_csv(args.results / "validation_predictions.csv").set_index("sample_id")
    summary = pd.read_csv(args.results / "validation_summary.csv").set_index("sample_id")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":INK,
                         "axes.labelcolor":INK,"xtick.color":GREY,"ytick.color":GREY})
    examples(groups, train, args.figures)
    training_curves(train, args.figures)
    pipeline(args.figures)
    validation_curves(pred, summary, args.figures)


if __name__ == "__main__":
    main()
