"""Plot matched LaProp runs from the group's CIFAR-100 training script."""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

parser = argparse.ArgumentParser()
parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent)
root = parser.parse_args().results_dir
runs = []
names = ["laprop", "claprop"]
if any(root.glob("results_maskonly_*.json")):
    names.append("maskonly")
for name in names:
    files = list(root.glob(f"results_{name}_*.json"))
    if len(files) != 1:
        raise ValueError(f"Expected one result for {name}, found {files}")
    run = json.loads(files[0].read_text(encoding="utf-8"))
    if run["optimizer"] != name or len(run["history"]) != run["epochs"]:
        raise ValueError(f"Incomplete run: {name}")
    for i, row in enumerate(run["history"], 1):
        if row["epoch"] != i or not all(math.isfinite(v) for v in row.values()):
            raise ValueError(f"Invalid row: {row}")
    runs.append(run)

for field in ("seed", "model", "train_size", "test_size", "lr", "weight_decay",
              "epochs", "batch_size", "num_workers", "gpu", "torch_version", "timm_version"):
    if any(r[field] != runs[0][field] for r in runs[1:]):
        raise ValueError(f"Mismatched {field}")

fig, axes = plt.subplots(2, 2, figsize=(11, 7))
fig.subplots_adjust(left=.11, right=.96, top=.81, bottom=.11, wspace=.26, hspace=.42)
fig.text(.08, .93, "LaProp on CIFAR-100", fontsize=21, weight="bold")
fig.text(.08, .88, f"{runs[0]['model']}   /   seed {runs[0]['seed']}   /   {runs[0]['epochs']} epochs")
metrics = [("train_loss", "Training loss", 1), ("test_acc", "Test accuracy (%)", 100),
           ("elapsed_seconds", "Total time (min)", 1/60), ("peak_gpu_memory_gb", "Peak allocated GPU memory (GB)", 1)]
for ax, (metric, title, scale) in zip(axes.flat, metrics):
    ax.set_title(title, loc="left", weight="bold", pad=10)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="y", color="#dfe5ec")
    ax.set_axisbelow(True)
    for run, label, color in zip(runs, ["LaProp", "C-LaProp", "Mask only"],
                                 ["#39568a", "#c85025", "#16816c"]):
        if metric in run:
            value = run[metric] * scale
            ax.barh(label, value, height=.5, color=color)
            ax.text(value, label, f"  {value:.2f}", va="center")
            ax.set_xlim(0, max(r[metric] for r in runs) * scale * 1.22)
        else:
            ax.plot([r["epoch"] for r in run["history"]],
                    [r[metric]*scale for r in run["history"]],
                    label=label, color=color, marker="o", markersize=4, linewidth=2)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_xlabel("Epoch")
fig.legend(*axes[0,0].get_legend_handles_labels(), loc="upper right",
           bbox_to_anchor=(.96,.96), ncol=3, frameon=False)
fig.savefig(root / "comparison.png", dpi=170)
for run in runs:
    print(run["optimizer"], run["final_test_acc"], run["best_test_acc"], run["elapsed_seconds"])
print("Final delta (percentage points)", 100*(runs[1]["final_test_acc"]-runs[0]["final_test_acc"]))

if len(runs) == 3:
    print("Rescaling delta (percentage points)", 100*(runs[1]["final_test_acc"]-runs[2]["final_test_acc"]))
