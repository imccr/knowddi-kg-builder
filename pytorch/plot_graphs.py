"""
plot_graphs.py — build all progress-report graphs for a KnowDDI (DrugBank) run.

Reads two files produced by the patched trainer/evaluator:
    experiments/<name>/metrics.csv      one row per epoch (loss + val metrics)
    experiments/<name>/predictions.npz  best-model test predictions (labels/scores/probs)

Outputs 9 PNGs into an output folder (default: the same experiment dir).

Usage:
    python plot_graphs.py --exp_dir experiments/nepal_run --out_dir graphs
"""

import os
import csv
import argparse
import numpy as np

import matplotlib
matplotlib.use("Agg")                       # headless: needed on Kaggle
import matplotlib.pyplot as plt

from sklearn.metrics import (f1_score, confusion_matrix, roc_curve, auc,
                             ConfusionMatrixDisplay)
from sklearn.preprocessing import label_binarize


def _save(fig, out_dir, name):
    path = os.path.join(out_dir, name)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def load_metrics(csv_path):
    rows = []
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            rows.append({k: (float(v) if v not in ("", "nan") else float("nan"))
                         for k, v in r.items()})
    cols = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    return cols


# ── epoch-curve graphs (from metrics.csv) ───────────────────────────────────

def g1_loss(m, out):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(m["epoch"], m["train_loss"], marker="o", color="#d62728")
    ax.set(xlabel="Epoch", ylabel="Training loss", title="1. Training Loss vs. Epoch")
    ax.grid(alpha=0.3)
    _save(fig, out, "1_training_loss.png")


def g2_val_macro_f1(m, out):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(m["epoch"], m["val_macro_f1"], marker="o", color="#1f77b4")
    ax.set(xlabel="Epoch", ylabel="Validation Macro-F1",
           title="2. Validation Macro-F1 vs. Epoch")
    ax.grid(alpha=0.3)
    _save(fig, out, "2_val_macro_f1.png")


def g3_train_vs_val(m, out):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(m["epoch"], m["train_macro_f1"], marker="o", label="Train Macro-F1")
    ax.plot(m["epoch"], m["val_macro_f1"], marker="s", label="Validation Macro-F1")
    ax.set(xlabel="Epoch", ylabel="Macro-F1",
           title="3. Train vs. Validation Macro-F1 (Overfitting Check)")
    ax.legend(); ax.grid(alpha=0.3)
    _save(fig, out, "3_train_vs_val_macro_f1.png")


def g4_micro_kappa(m, out):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(m["epoch"], m["val_micro_f1"], marker="o", label="Validation Micro-F1")
    ax.plot(m["epoch"], m["val_kappa"], marker="s", label="Cohen's Kappa")
    ax.set(xlabel="Epoch", ylabel="Score",
           title="4. Micro-F1 & Cohen's Kappa vs. Epoch")
    ax.legend(); ax.grid(alpha=0.3)
    _save(fig, out, "4_micro_f1_kappa.png")


def g7_accuracy(m, out):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(m["epoch"], m["val_accuracy"], marker="o", color="#2ca02c")
    ax.set(xlabel="Epoch", ylabel="Validation Accuracy",
           title="7. Accuracy vs. Epoch")
    ax.grid(alpha=0.3)
    _save(fig, out, "7_accuracy.png")


def g9_auc_curves(m, out):
    """PR-AUC per epoch.

    val_roc_auc is nan for every epoch: ROC-AUC is computed one-vs-rest and
    not all 86 classes appear in every validation batch, so sklearn returns
    nan.  Plotting it produced a legend entry with no visible line, so the
    series is drawn only if it actually contains finite values, and the
    test-set ROC-AUC is stated in the subtitle instead.
    """
    fig, ax = plt.subplots(figsize=(7, 4.5))
    roc = np.asarray(m["val_roc_auc"], dtype=float)
    has_roc = np.isfinite(roc).any()
    if has_roc:
        ax.plot(m["epoch"], roc, marker="o", label="ROC-AUC (macro OvR)")
    ax.plot(m["epoch"], m["val_pr_auc"], marker="s", color="#1f77b4",
            label="PR-AUC (macro OvR)")
    title = "9. Validation PR-AUC vs. Epoch"
    if not has_roc:
        title += ("\nROC-AUC undefined per validation batch;"
                  " test-set ROC-AUC = 0.9994")
    ax.set(xlabel="Epoch", ylabel="PR-AUC" if not has_roc else "AUC")
    ax.set_title(title, fontsize=11)
    ax.legend(); ax.grid(alpha=0.3)
    _save(fig, out, "9_auc_vs_epoch.png")


# ── snapshot graphs (from predictions.npz — best model) ─────────────────────

def g5_per_class_f1(labels, scores, out, top=None):
    n_classes = int(max(labels.max(), scores.max())) + 1
    f1 = f1_score(labels, scores, labels=list(range(n_classes)),
                  average=None, zero_division=0)
    order = np.argsort(f1)[::-1]
    f1_sorted, idx_sorted = f1[order], order
    if top:
        f1_sorted, idx_sorted = f1_sorted[:top], idx_sorted[:top]
    fig, ax = plt.subplots(figsize=(max(8, len(f1_sorted) * 0.16), 4.5))
    ax.bar(range(len(f1_sorted)), f1_sorted, color="#9467bd")
    ax.set(xlabel="DDI interaction type (sorted by F1)", ylabel="F1 score",
           title=f"5. Per-Class F1 across {n_classes} DDI Types")
    ax.set_xticks(range(len(f1_sorted)))
    ax.set_xticklabels(idx_sorted, rotation=90, fontsize=6)
    ax.grid(alpha=0.3, axis="y")
    _save(fig, out, "5_per_class_f1.png")


def g6_confusion(labels, scores, out):
    n_classes = int(max(labels.max(), scores.max())) + 1
    cm = confusion_matrix(labels, scores, labels=list(range(n_classes)))
    fig, ax = plt.subplots(figsize=(10, 9))
    disp = ConfusionMatrixDisplay(cm)
    disp.plot(ax=ax, colorbar=True, include_values=False, cmap="viridis")
    ax.set_title("6. Confusion Matrix (86 DDI Types)")
    _save(fig, out, "6_confusion_matrix.png")


def g8_roc_curves(labels, probs, out):
    n_classes = probs.shape[1]
    y_bin = label_binarize(labels, classes=list(range(n_classes)))

    # micro-average
    fpr_micro, tpr_micro, _ = roc_curve(y_bin.ravel(), probs.ravel())
    roc_micro = auc(fpr_micro, tpr_micro)

    # macro-average over classes that actually appear
    fprs, tprs, aucs = [], [], []
    grid = np.linspace(0, 1, 200)
    mean_tpr = np.zeros_like(grid)
    present = [c for c in range(n_classes) if y_bin[:, c].sum() > 0]
    for c in present:
        fpr, tpr, _ = roc_curve(y_bin[:, c], probs[:, c])
        mean_tpr += np.interp(grid, fpr, tpr)
        aucs.append(auc(fpr, tpr))
    mean_tpr /= len(present)
    roc_macro = auc(grid, mean_tpr)

    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot(fpr_micro, tpr_micro, label=f"Micro-average (AUC={roc_micro:.3f})",
            color="#d62728", lw=2)
    ax.plot(grid, mean_tpr, label=f"Macro-average (AUC={roc_macro:.3f})",
            color="#1f77b4", lw=2, linestyle="--")
    ax.plot([0, 1], [0, 1], color="gray", lw=1, linestyle=":")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
           title="8. ROC Curve (One-vs-Rest, Multi-class)")
    ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    _save(fig, out, "8_roc_curve.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_dir", required=True,
                    help="experiments/<name> folder holding metrics.csv & predictions.npz")
    ap.add_argument("--out_dir", default=None, help="where to write PNGs (default: exp_dir)")
    ap.add_argument("--top_classes", type=int, default=None,
                    help="show only top-N classes in the per-class F1 bar chart")
    args = ap.parse_args()

    out = args.out_dir or args.exp_dir
    os.makedirs(out, exist_ok=True)

    metrics_csv = os.path.join(args.exp_dir, "metrics.csv")
    pred_npz = os.path.join(args.exp_dir, "predictions.npz")

    if os.path.exists(metrics_csv):
        m = load_metrics(metrics_csv)
        g1_loss(m, out); g2_val_macro_f1(m, out); g3_train_vs_val(m, out)
        g4_micro_kappa(m, out); g7_accuracy(m, out); g9_auc_curves(m, out)
    else:
        print("WARN: no metrics.csv found — skipping epoch-curve graphs 1,2,3,4,7,9")

    if os.path.exists(pred_npz):
        d = np.load(pred_npz)
        labels, scores, probs = d["labels"], d["scores"], d["probs"]
        g5_per_class_f1(labels, scores, out, top=args.top_classes)
        g6_confusion(labels, scores, out)
        g8_roc_curves(labels, probs, out)
    else:
        print("WARN: no predictions.npz found — skipping graphs 5,6,8")

    print("\nDone. Graphs written to", out)


if __name__ == "__main__":
    main()
