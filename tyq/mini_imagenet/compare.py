"""Check the four 20-epoch runs and plot their learning curves."""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

folder = Path(__file__).resolve().parent
runs = {}
for variant in ("laprop", "claprop", "maskonly", "scaleonly"):
    path = folder / f"results_miniimagenet_{variant}_seed42_e20.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    history = result["history"]
    if result["optimizer"] != variant or result["epochs"] != 20:
        raise ValueError(f"Wrong run: {path}")
    if [row["epoch"] for row in history] != list(range(1, 21)):
        raise ValueError(f"Incomplete history: {path}")
    for row in history:
        if not all(math.isfinite(v) for v in row.values()):
            raise ValueError(f"Non-finite metric in {path}: {row}")
        if not 0 <= row["val_top1"] <= 1 or not 0 <= row["train_acc"] <= 1:
            raise ValueError(f"Invalid accuracy in {path}")
    if result["final_val_top1"] != history[-1]["val_top1"] or result["best_val_top1"] != max(
        row["val_top1"] for row in history
    ):
        raise ValueError(f"Inconsistent accuracy summary in {path}")
    runs[variant] = result

base = runs["laprop"]
full, masked, scaled = runs["claprop"], runs["maskonly"], runs["scaleonly"]
for key in ("model", "seed", "batch_size", "lr", "weight_decay", "num_workers",
            "dataset", "train_samples", "val_samples", "eval_split", "gpu",
            "timm_version", "torch_version", "parquet_dir"):
    if any(run[key] != base[key] for run in runs.values()):
        raise ValueError(f"Mismatched {key}")
if len({tuple(r["lr"] for r in run["history"]) for run in runs.values()}) != 1:
    raise ValueError("Different learning-rate schedules")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
fig.subplots_adjust(left=.07, right=.97, top=.73, bottom=.16, wspace=.22)
fig.text(.07, .90, "Mini-ImageNet  /  C-LaProp ablation", fontsize=18, weight="bold")
fig.text(.07, .83, "ViT-Small   ·   50,000 training images   ·   10,000 validation images   ·   seed 42")
for ax, metric, label, factor in zip(axes, ["val_top1", "train_loss"],
                                    ["Validation Top-1 (%)", "Training loss"], [100, 1]):
    ax.set_title(label, loc="left", weight="bold", pad=10)
    for run, name, color in [(base, "LaProp", "#333943"), (full, "C-LaProp", "#c85025"), (masked, "Mask only", "#16816c"),
                             (scaled, "Scale only", "#4359b4")]:
        history = run["history"]
        ax.plot([row["epoch"] for row in history], [row[metric]*factor for row in history],
                color=color, label=name, marker="s" if run is base else "o",
                linestyle="--" if run is base else "-", markersize=3.8, linewidth=2)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_xlabel("Epoch")
    ax.grid(axis="y", color="#dce3e8")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False, loc="lower right", fontsize=9)
fig.savefig(folder / "comparison.png", dpi=180)
for name, run in runs.items():
    best = max(run["history"], key=lambda row: row["val_top1"])
    print(name, "final", run["final_val_top1"], "best", best["val_top1"],
          "at", best["epoch"], "seconds", round(run["elapsed_seconds"], 1))
for left, right in [("claprop", "laprop"), ("maskonly", "laprop"), ("scaleonly", "laprop"),
                    ("claprop", "scaleonly"), ("claprop", "maskonly")]:
    delta = 100 * (runs[left]["final_val_top1"] - runs[right]["final_val_top1"])
    print(f"{left} minus {right}: {delta:+.2f} percentage points")
