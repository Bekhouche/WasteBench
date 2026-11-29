#!/usr/bin/env python3
"""Generate four analytical figures for the paper from already-computed
results (no new experiments): the S2 cross-domain transfer heatmap Section
3.3 already promises as "the central figure of the paper" but never
delivers, the S5 few-shot recovery curves behind the "100 labels recovers
75-78%" headline, an efficiency Pareto plot (latency vs. accuracy) behind
Section 8's deployment recommendations, and a schematic overview figure of
the whole benchmark.

Usage:
    python3 make_paper_figures.py
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def load(name):
    with open(RESULTS / name) as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# Figure: S2 cross-domain transfer heatmap
# ---------------------------------------------------------------------------

def fig_s2_heatmap():
    s1 = load("s1_in_domain.csv")
    s2 = load("s2_cross_domain.csv")

    l0_datasets = ["sortwaste", "zerowaste", "warp", "taco", "uavvaste", "iwhr_floater"]
    l1_datasets = ["sortwaste", "zerowaste", "warp", "taco"]
    labels = {
        "sortwaste": "SortWaste", "zerowaste": "ZeroWaste-f", "warp": "WaRP-D",
        "taco": "TACO", "uavvaste": "UAVVaste", "iwhr_floater": "IWHR-Floater",
    }

    def build_matrix(datasets, level):
        n = len(datasets)
        mat = np.full((n, n), np.nan)
        idx = {d: i for i, d in enumerate(datasets)}
        for r in s1:
            if r["model"] == "yolo26s" and r["level"] == level and r["dataset"] in idx:
                i = idx[r["dataset"]]
                mat[i, i] = float(r["map50"])
        for r in s2:
            if r["level"] == level and r["train_dataset"] in idx and r["test_dataset"] in idx:
                i, j = idx[r["train_dataset"]], idx[r["test_dataset"]]
                mat[i, j] = float(r["map50"])
        return mat

    mat_l0 = build_matrix(l0_datasets, "level0")
    mat_l1 = build_matrix(l1_datasets, "level1")

    vmax = max(np.nanmax(mat_l0), np.nanmax(mat_l1))

    # Drawn at print size (the paper's text width, 6.5 in), so the font sizes below
    # are the printed sizes: 8 pt labels, 7 pt cell values.
    rc = {"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
          "xtick.labelsize": 7.5, "ytick.labelsize": 7.5}
    plt.rcParams.update(rc)
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.05),
                              gridspec_kw={"width_ratios": [6, 4.2], "wspace": 0.6})

    for ax, mat, datasets, title in [
        (axes[0], mat_l0, l0_datasets, "Level 0 (waste vs. background)"),
        (axes[1], mat_l1, l1_datasets, "Level 1 (material)"),
    ]:
        names = [labels[d] for d in datasets]
        im = ax.imshow(mat, vmin=0, vmax=vmax, cmap="viridis")
        ax.set_xticks(range(len(names)))
        ax.set_yticks(range(len(names)))
        ax.set_xticklabels(names, rotation=40, ha="right")
        ax.set_yticklabels(names)
        ax.set_xlabel("Test (target) dataset")
        if ax is axes[0]:
            ax.set_ylabel("Train (source) dataset")
        ax.set_title(title)
        for i in range(len(names)):
            for j in range(len(names)):
                v = mat[i, j]
                if np.isnan(v):
                    continue
                color = "white" if v < vmax * 0.55 else "black"
                weight = "bold" if i == j else "normal"
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                         color=color, fontsize=7, fontweight=weight)
        for s in ax.spines.values():
            s.set_visible(False)

    cbar = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.03)
    cbar.set_label("mAP@0.5")
    # No title: the caption of Fig. 2 states it.
    fig.savefig(FIG_DIR / "s2_transfer_heatmap.pdf")
    fig.savefig(FIG_DIR / "s2_transfer_heatmap.png", dpi=600)
    plt.close(fig)
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
                         "xtick.labelsize": "medium", "ytick.labelsize": "medium"})
    print("wrote s2_transfer_heatmap.pdf and .png")


# ---------------------------------------------------------------------------
# Figure: S5 few-shot recovery curves
# ---------------------------------------------------------------------------

def fig_s5_curves():
    s3 = load("s3_leave_one_out.csv")
    s5 = load("s5_few_shot.csv")
    s1 = load("s1_in_domain.csv")

    labels = {
        "sortwaste": "SortWaste", "zerowaste": "ZeroWaste-f", "warp": "WaRP-D",
        "taco": "TACO", "uavvaste": "UAVVaste", "iwhr_floater": "IWHR-Floater",
    }

    all_datasets = sorted({r["held_out_dataset"] for r in s3})
    global_color = {d: plt.get_cmap("tab10")(i) for i, d in enumerate(all_datasets)}

    def series_for(level):
        datasets = sorted({r["held_out_dataset"] for r in s3 if r["level"] == level})
        out = {}
        for d in datasets:
            k0 = [float(r["map50"]) for r in s3 if r["level"] == level and r["held_out_dataset"] == d][0]
            ks = {10: None, 50: None, 100: None}
            for r in s5:
                if r["dataset"] == d and r["level"] == level:
                    ks[int(r["k"])] = float(r["map50"])
            in_domain = [float(r["map50"]) for r in s1 if r["model"] == "yolo26s"
                         and r["level"] == level and r["dataset"] == d][0]
            out[d] = ([0, 10, 50, 100], [k0, ks[10], ks[50], ks[100]], in_domain)
        return out

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)

    for ax, level, title in [(axes[0], "level1", "Level 1 (material)"),
                              (axes[1], "level0", "Level 0 (waste vs. background)")]:
        series = series_for(level)
        for d, (xs, ys, in_domain) in sorted(series.items()):
            color = global_color[d]
            ax.plot(xs, ys, marker="o", color=color, label=labels[d], linewidth=2)
            ax.axhline(in_domain, color=color, linestyle=":", linewidth=1, alpha=0.6)
        ax.set_xlabel("$k$ (labeled images from the target domain)")
        ax.set_ylabel("mAP@0.5 (test set)")
        ax.set_title(title)
        ax.set_xticks([0, 10, 50, 100])
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.5, loc="lower right")

    fig.suptitle(
        "S5 few-shot fine-tuning from the S3 checkpoint (k=0); dotted lines are each dataset's S1 in-domain ceiling",
        y=1.02, fontsize=11.5,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "s5_fewshot_curves.png")
    plt.close(fig)
    print("wrote s5_fewshot_curves.png")


# ---------------------------------------------------------------------------
# Figure: efficiency Pareto plot
# ---------------------------------------------------------------------------

def fig_efficiency_pareto():
    s1 = load("s1_in_domain.csv")
    s4 = load("s4_zeroshot.csv")
    s8 = load("s8_efficiency.csv")

    def mean_l0(model, rows, model_key="model", level_key="level"):
        vals = [float(r["map50"]) for r in rows if r[model_key] == model and r[level_key] == "level0"]
        return sum(vals) / len(vals)

    accuracy = {
        "yolo26s": mean_l0("yolo26s", s1),
        "rfdetr-small": mean_l0("rfdetr-small", s1),
        "fasterrcnn-r50fpn": mean_l0("fasterrcnn-r50fpn", s1),
        "owlv2-base": mean_l0("owlv2-base-zs", s4),
    }
    display_names = {
        "yolo26s": "YOLO26-s", "rfdetr-small": "RF-DETR-small",
        "fasterrcnn-r50fpn": "Faster R-CNN", "owlv2-base": "OWLv2 (zero-shot)",
    }
    model_colors = {
        "yolo26s": "#1b9e77", "rfdetr-small": "#d95f02",
        "fasterrcnn-r50fpn": "#7570b3", "owlv2-base": "#e7298a",
    }
    device_marker = {"cpu": "s", "cuda": "o"}
    precision_alpha = {"fp32": 1.0, "fp16": 0.55, "int8": 0.3}

    fig, ax = plt.subplots(figsize=(9.5, 6))
    seen_models, seen_devices = set(), set()
    for r in s8:
        model, device, precision = r["model"], r["device"], r["precision"]
        lat = float(r["latency_ms_median"])
        acc = accuracy[model]
        ax.scatter(lat, acc, s=140, marker=device_marker[device],
                   facecolor=model_colors[model], edgecolor="black", linewidth=0.8,
                   alpha=precision_alpha[precision], zorder=3)
        label = precision if precision != "fp32" else None
        if label:
            ax.annotate(label, (lat, acc), textcoords="offset points", xytext=(6, -3), fontsize=7.5, color="#444")
        seen_models.add(model)
        seen_devices.add(device)

    ax.set_xscale("log")
    ax.set_xlabel("Latency at batch size 1, median of 50 runs (ms, log scale)")
    ax.set_ylabel("Mean Level 0 mAP@0.5\n(S1 in-domain for the 3 closed-set models; S4 zero-shot for OWLv2)")
    ax.set_title("Accuracy vs. deployment cost")
    ax.grid(alpha=0.25, which="both")

    model_handles = [mpatches.Patch(color=model_colors[m], label=display_names[m]) for m in
                      ["yolo26s", "rfdetr-small", "fasterrcnn-r50fpn", "owlv2-base"] if m in seen_models]
    device_handles = [plt.Line2D([0], [0], marker=device_marker[d], color="gray", linestyle="",
                                  markersize=9, label=d.upper()) for d in ["cpu", "cuda"] if d in seen_devices]
    leg1 = ax.legend(handles=model_handles, loc="upper left", bbox_to_anchor=(1.02, 1.0),
                      fontsize=9, title="Model", title_fontsize=9, borderaxespad=0)
    ax.add_artist(leg1)
    leg2 = ax.legend(handles=device_handles, loc="upper left", bbox_to_anchor=(1.02, 0.55),
                      fontsize=9, title="Device", title_fontsize=9, borderaxespad=0)

    fig.subplots_adjust(right=0.78)
    fig.savefig(FIG_DIR / "efficiency_pareto.png", bbox_extra_artists=(leg1, leg2), bbox_inches="tight")
    plt.close(fig)
    print("wrote efficiency_pareto.png")


# ---------------------------------------------------------------------------
# Figure: schematic overview
# ---------------------------------------------------------------------------

def _box(ax, xy, w, h, text, fc="white", ec="#444", fontsize=9, weight="normal", ha="center"):
    x, y = xy
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                            linewidth=1.1, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha=ha, va="center", fontsize=fontsize,
            fontweight=weight, wrap=True, zorder=3)
    return (x, y, w, h)


def _arrow(ax, p1, p2, color="#666"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=14,
                                  linewidth=1.3, color=color, zorder=1))


def fig_overview():
    fig, ax = plt.subplots(figsize=(13, 8))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 8)
    ax.axis("off")

    ax.text(0.1, 7.7, "WasteBench", fontsize=20, fontweight="bold", va="top")
    ax.text(0.1, 7.25, "Six fragmented waste datasets, one taxonomy, a five-setting protocol\n"
                        "across three model families, with the accuracy-cost trade-off measured for every one.",
            fontsize=10, va="top", color="#444")

    datasets = ["SortWaste", "ZeroWaste-f", "WaRP-D", "TACO", "UAVVaste", "IWHR floater"]
    domains = ["Industrial conveyor", "Industrial conveyor", "Industrial conveyor",
               "Litter in the wild", "Aerial", "Inland water"]
    ds_x, ds_w, ds_h = 0.1, 2.5, 0.62
    ys = np.linspace(5.85, 5.85 - 5 * 0.78, 6)
    for y, name, dom in zip(ys, datasets, domains):
        _box(ax, (ds_x, y), ds_w, ds_h, f"{name}\n{dom}", fc="#f7f6f3", fontsize=8.3)

    tax_x, tax_y, tax_w, tax_h = 3.35, 3.0, 2.3, 1.5
    _box(ax, (tax_x, tax_y), tax_w, tax_h,
         "Unified taxonomy\n\nLevel 0: waste vs. background\nLevel 1: 5 material classes\n+ ignore",
         fc="#eaf1f8", ec="#3a6ea5", fontsize=8.6)
    mid_y = tax_y + tax_h / 2
    for y in ys:
        _arrow(ax, (ds_x + ds_w, y + ds_h / 2), (tax_x - 0.05, mid_y), color="#aaa")

    proto_x, proto_w = 6.4, 6.2
    proto_y, proto_h = 0.35, 7.0
    ax.add_patch(FancyBboxPatch((proto_x, proto_y), proto_w, proto_h,
                                 boxstyle="round,pad=0.02,rounding_size=0.1",
                                 linewidth=1.0, edgecolor="#9aa7b0", facecolor="#f4f6f7", zorder=1))
    ax.text(proto_x + 0.15, proto_y + proto_h - 0.3, "THE PROTOCOL", fontsize=9, fontweight="bold", color="#555")
    _arrow(ax, (tax_x + tax_w, mid_y), (proto_x, mid_y), color="#3a6ea5")

    header_text = ("3 model families: closed-set (YOLO26-s, RF-DETR, Faster R-CNN) | open-vocabulary\n"
                    "(Grounding DINO, OWLv2, YOLOE) | vision-language (Florence-2, Qwen3-VL)\n"
                    "+ deployment axis: latency, memory, GPU power for every model (~11ms to ~1.6s)")
    _box(ax, (proto_x + 0.15, proto_y + proto_h - 1.35), proto_w - 0.3, 0.95, header_text,
         fc="white", ec="#9aa7b0", fontsize=7.6)

    settings = [
        ("S1 · In-domain", "Upper bound per domain", "mean mAP@0.5: 0.416 (L1) / 0.692 (L0)"),
        ("S2 · Pairwise cross-domain", "Train on one domain, test on another",
         "domain gap severe: 18-25% of in-domain accuracy survives"),
        ("S3 · Leave-one-domain-out", "Train on all but one, test on the held-out domain",
         "pooling helps: 1.7-2.1x higher than single-source"),
        ("S4 · Zero-shot", "Open-vocabulary + VLMs, no WasteBench training",
         "OWLv2 matches a fine-tuned detector on UAVVaste, ~24x the cost"),
        ("S5 · Few-shot", "Fine-tune the S3 checkpoint on k=10/50/100",
         "100 labels recover 75-78% of the domain gap"),
    ]
    s_h = 0.78
    s_ys = np.linspace(proto_y + proto_h - 1.55 - s_h, proto_y + 0.15, 5)
    for y, (name, q, finding) in zip(s_ys, settings):
        _box(ax, (proto_x + 0.15, y), proto_w - 0.3, s_h,
             f"{name}\n{q}\n→ {finding}", fc="white", ec="#c7cdd2", fontsize=7.8)
    for i in range(4):
        _arrow(ax, (proto_x + proto_w / 2, s_ys[i]), (proto_x + proto_w / 2, s_ys[i + 1] + s_h), color="#888")

    ax.text(0.1, 0.15, "github.com/Bekhouche/WasteBench  ·  huggingface.co/datasets/Bekhouche/WasteBench",
            fontsize=8, color="#888", family="monospace")

    fig.savefig(FIG_DIR / "overview.png")
    plt.close(fig)
    print("wrote overview.png")


if __name__ == "__main__":
    fig_s2_heatmap()
    fig_s5_curves()
    fig_efficiency_pareto()
    fig_overview()
