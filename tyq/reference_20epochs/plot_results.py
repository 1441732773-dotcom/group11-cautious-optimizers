#!/usr/bin/env python3
"""Summarize the CIFAR-100 and Mini-ImageNet reproduction results.

Run from tyq/reference_20epochs/ to plot the supplied summary.csv:
    python plot_results.py
or specify paths explicitly:
    python plot_results.py --results-dir ../.. --out-dir ../../runs/summary
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--results-dir",
        default=None,
        help="Directory containing results_*.json files",
    )
    p.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent),
        help="Output directory for summary CSV files and figures",
    )
    return p.parse_args()


def load_results(results_dir):
    records = []
    for path in sorted(Path(results_dir).glob("results_*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue

        if data.get("epochs") != 20:
            continue

        optimizer = data.get("optimizer")
        if optimizer not in {"adamw", "cadamw", "laprop", "claprop"}:
            continue

        final = data.get("final_test_acc", data.get("final_val_top1"))
        best = data.get("best_test_acc", data.get("best_val_top1"))
        if final is None or best is None:
            continue

        dataset = (
            "Mini-ImageNet"
            if "miniimagenet" in path.name.lower()
            else "CIFAR-100"
        )
        records.append(
            {
                "dataset": dataset,
                "seed": int(data.get("seed", 0)),
                "optimizer": optimizer,
                "final_top1_pct": round(float(final) * 100, 2),
                "best_top1_pct": round(float(best) * 100, 2),
                "elapsed_seconds": round(float(data.get("elapsed_seconds", 0)), 2),
                "peak_gpu_memory_gb": round(float(data.get("peak_gpu_memory_gb", 0)), 4),
            }
        )

    records.sort(key=lambda r: (r["dataset"], r["seed"], r["optimizer"]))
    return records


def write_csv(path, records):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "seed",
                "optimizer",
                "final_top1_pct",
                "best_top1_pct",
                "elapsed_seconds",
                "peak_gpu_memory_gb",
            ],
        )
        writer.writeheader()
        writer.writerows(records)


def mean_rows(records):
    groups = defaultdict(list)
    for r in records:
        groups[(r["dataset"], r["optimizer"])].append(r)

    rows = []
    for (dataset, optimizer), rows_in_group in sorted(groups.items()):
        rows.append(
            {
                "dataset": dataset,
                "optimizer": optimizer,
                "n_seeds": len(rows_in_group),
                "mean_final_top1_pct": round(
                    sum(r["final_top1_pct"] for r in rows_in_group) / len(rows_in_group), 2
                ),
                "mean_best_top1_pct": round(
                    sum(r["best_top1_pct"] for r in rows_in_group) / len(rows_in_group), 2
                ),
            }
        )
    return rows


def write_mean_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "optimizer",
                "n_seeds",
                "mean_final_top1_pct",
                "mean_best_top1_pct",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def plot_dataset(records, dataset, out_dir):
    subset = [r for r in records if r["dataset"] == dataset]
    if not subset:
        return

    optimizers = ["adamw", "cadamw"]
    labels = ["AdamW", "C-AdamW"]
    colors = ["#4C72B0", "#DD8452"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    metrics = [("final_top1_pct", "Final Top-1"), ("best_top1_pct", "Best Top-1")]

    for ax, (metric, title) in zip(axes, metrics):
        means = []
        for optimizer in optimizers:
            values = [r[metric] for r in subset if r["optimizer"] == optimizer]
            means.append(float(np.mean(values)) if values else 0.0)

        bars = ax.bar(
            np.arange(len(optimizers)),
            means,
            color=colors,
            width=0.58,
            label=labels,
        )
        ax.set_xticks(np.arange(len(optimizers)), labels)
        ax.set_title(title)
        ax.set_ylabel("Accuracy (%)")
        ymax = max(means + [1.0]) * 1.18
        ax.set_ylim(0, ymax)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

        for bar, value in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + ymax * 0.015,
                f"{value:.2f}%",
                ha="center",
                va="bottom",
                fontsize=10,
            )

        rng = np.random.default_rng(0)
        for i, optimizer in enumerate(optimizers):
            values = [r[metric] for r in subset if r["optimizer"] == optimizer]
            if not values:
                continue
            xs = i + rng.uniform(-0.16, 0.16, size=len(values))
            ax.scatter(xs, values, color="black", s=24, zorder=4, label="individual seeds")

    fig.suptitle(f"{dataset} (n=2 seeds)", fontsize=13)
    fig.tight_layout()
    safe_dataset = dataset.lower().replace("-", "").replace(" ", "_")
    fig.savefig(out_dir / f"{safe_dataset}_compare.png", dpi=220)
    plt.close(fig)


def plot_extension(records, dataset, out_dir):
    """Plot the one-seed LaProp vs C-LaProp extension on Mini-ImageNet."""
    subset = [
        r for r in records
        if r["dataset"] == dataset and r["optimizer"] in {"laprop", "claprop"}
    ]
    if not subset:
        return

    optimizers = ["laprop", "claprop"]
    labels = ["LaProp", "C-LaProp"]
    colors = ["#8172B3", "#C44E52"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    metrics = [("final_top1_pct", "Final Top-1"), ("best_top1_pct", "Best Top-1")]

    for ax, (metric, title) in zip(axes, metrics):
        means = []
        for optimizer in optimizers:
            values = [r[metric] for r in subset if r["optimizer"] == optimizer]
            means.append(float(np.mean(values)) if values else 0.0)

        bars = ax.bar(
            np.arange(len(optimizers)),
            means,
            color=colors,
            width=0.58,
        )
        ax.set_xticks(np.arange(len(optimizers)), labels)
        ax.set_title(title)
        ax.set_ylabel("Accuracy (%)")
        ymax = max(means + [1.0]) * 1.18
        ax.set_ylim(0, ymax)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

        for bar, value in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + ymax * 0.015,
                f"{value:.2f}%",
                ha="center",
                va="bottom",
                fontsize=10,
            )

    fig.suptitle(f"{dataset}: LaProp vs C-LaProp (seed 42, n=1)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / f"{dataset.lower().replace('-', '').replace(' ', '_')}_laprop_compare.png", dpi=220)
    plt.close(fig)


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(exist_ok=True)

    if args.results_dir:
        records = load_results(args.results_dir)
        if not records:
            raise SystemExit("No 20-epoch results found")
        if out_dir.resolve() == Path(__file__).resolve().parent:
            raise SystemExit("Choose another --out-dir to preserve the supplied summaries")
        write_csv(out_dir / "summary.csv", records)
    else:
        summary = Path(__file__).with_name("summary.csv")
        with summary.open(encoding="utf-8-sig", newline="") as f:
            records = list(csv.DictReader(f))
        for row in records:
            for key in ("final_top1_pct", "best_top1_pct"):
                row[key] = float(row[key])
    write_mean_csv(out_dir / "summary_mean.csv", mean_rows(records))

    for dataset in ["CIFAR-100", "Mini-ImageNet"]:
        plot_dataset(records, dataset, out_dir / "figures")

    plot_extension(records, "Mini-ImageNet", out_dir / "figures")

    print("Wrote summary_mean.csv")
    print("Wrote figures to", out_dir / "figures")


if __name__ == "__main__":
    main()
