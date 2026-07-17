"""
hp_sweep.py — small hyperparameter sweep for KnowDDI (DrugBank).

Runs train.py once per config (each with its own experiment_name / short epochs),
reads the best validation macro-F1 from each run's metrics.csv, and writes:
    sweep_results.csv          one row per config, sorted best-first
    sweep_comparison.png       bar chart of best val macro-F1 per config

Edit CONFIGS below. Change ONE hyperparameter at a time so results are interpretable.
Keep epochs low here (sweeps are for ranking configs, not final training).

Usage:
    python hp_sweep.py --epochs 15 --gpu 0 --num_workers 2
"""

import os
import csv
import argparse
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ── EDIT THIS: each entry = (label, {train.py arg overrides}) ────────────────
# Only override what changes; everything else uses train.py defaults.
CONFIGS = [
    ("lr_0.001",       {"lr": 0.001}),
    ("lr_0.005_base",  {"lr": 0.005}),      # this is the default (baseline)
    ("lr_0.01",        {"lr": 0.01}),
    ("dropout_0.3",    {"gcn_dropout": 0.3}),
    ("emb_dim_64",     {"emb_dim": 64}),
]
# ────────────────────────────────────────────────────────────────────────────


def best_val_macro_f1(exp_dir):
    """Return the max val_macro_f1 across epochs from a run's metrics.csv."""
    path = os.path.join(exp_dir, "metrics.csv")
    if not os.path.exists(path):
        return None
    best = None
    with open(path) as f:
        for row in csv.DictReader(f):
            try:
                v = float(row["val_macro_f1"])
            except (KeyError, ValueError):
                continue
            if v == v and (best is None or v > best):   # v==v skips NaN
                best = v
    return best


def run_config(label, overrides, base_args):
    exp_name = f"sweep_{label}"
    cmd = [
        "python", "train.py",
        "--dataset", "drugbank",
        "--experiment_name", exp_name,
        "--gpu", str(base_args.gpu),
        "--num_workers", str(base_args.num_workers),
        "--num_epochs", str(base_args.epochs),
        "--hop", "2",
    ]
    for k, v in overrides.items():
        cmd += [f"--{k}", str(v)]

    print("\n" + "=" * 70)
    print("RUN:", label, "->", " ".join(cmd))
    print("=" * 70)
    subprocess.run(cmd, check=False)

    exp_dir = os.path.join("experiments", exp_name)
    score = best_val_macro_f1(exp_dir)
    print(f"[{label}] best val macro-F1 = {score}")
    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15, help="epochs per config (keep small)")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--out_dir", default=".")
    args = ap.parse_args()

    results = []
    for label, overrides in CONFIGS:
        score = run_config(label, overrides, args)
        results.append({"config": label,
                        "overrides": ";".join(f"{k}={v}" for k, v in overrides.items()),
                        "best_val_macro_f1": score if score is not None else float("nan")})

    results.sort(key=lambda r: (r["best_val_macro_f1"] != r["best_val_macro_f1"],
                                -(r["best_val_macro_f1"] if r["best_val_macro_f1"] == r["best_val_macro_f1"] else 0)))

    csv_path = os.path.join(args.out_dir, "sweep_results.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["config", "overrides", "best_val_macro_f1"])
        w.writeheader(); w.writerows(results)
    print("\nWrote", csv_path)

    labels = [r["config"] for r in results]
    scores = [r["best_val_macro_f1"] for r in results]
    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 1.1), 4.5))
    bars = ax.bar(labels, scores, color="#1f77b4")
    ax.set(ylabel="Best Validation Macro-F1", title="Hyperparameter Sweep Comparison")
    ax.set_xticklabels(labels, rotation=30, ha="right")
    for b, s in zip(bars, scores):
        if s == s:
            ax.text(b.get_x() + b.get_width() / 2, s, f"{s:.3f}",
                    ha="center", va="bottom", fontsize=9)
    ax.grid(alpha=0.3, axis="y")
    png = os.path.join(args.out_dir, "sweep_comparison.png")
    fig.savefig(png, dpi=200, bbox_inches="tight")
    print("Wrote", png)

    print("\n=== SWEEP SUMMARY (best first) ===")
    for r in results:
        print(f"  {r['config']:20s} {r['overrides']:20s} -> {r['best_val_macro_f1']}")


if __name__ == "__main__":
    main()
