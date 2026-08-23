"""
Readable confusion-matrix figures for the 86-class DrugBank DDI model.

The original graph 6 plotted all 86x86 cells with every tick labelled by a bare
integer, which is unreadable at report or slide size.  This produces two
figures instead:

    6a_confusion_top15.png   the 15 most frequent interaction types, row-
                             normalised to "% of true class", cells annotated,
                             axes labelled with the interaction meaning.
                             This is the one to put in the report and slides.
    6b_confusion_full.png    all 86 classes as a log-scaled heat map with
                             sparse ticks, for an appendix.
    6c_confusion_binary.png  the whole result collapsed to one 2x2 TP/FP/FN/TN
                             panel (micro-averaged one-vs-rest).

Class names come from the EMPIRICAL relation map recovered from the dataset
itself (see build_relation_map below) -- NOT from raw_data/Drugbank/id2rel.txt,
whose row order does not match the relation IDs used in data/drugbank/*.txt.

Usage:
    python plot_confusion_readable.py --exp-dir results --out results/graphs
"""

import argparse, collections, csv, html, json, os, re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from sklearn.metrics import confusion_matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ── relation names ──────────────────────────────────────────────────────────

def build_relation_map(sample_per_rel=400):
    """Recover relation_id -> DrugBank description straight from the data.

    Samples base-dataset edges from train.txt, maps node IDs back to DrugBank
    IDs, and looks the pair up in drugbank_ddi.csv.  Purity of the recovered
    mapping is ~0.998, so the majority description per relation is definitive.
    """
    node2id = json.load(open(os.path.join(ROOT, "raw_data/Drugbank/node2id.json")))
    id2node = {v: k for k, v in node2id.items()}

    pairs, seen = {}, collections.Counter()
    with open(os.path.join(ROOT, "data/drugbank/train.txt")) as f:
        for line in f:
            h, t, r = map(int, line.split())
            if h >= 34124 or t >= 34124 or seen[r] >= sample_per_rel:
                continue
            a, b = id2node.get(h), id2node.get(t)
            if a and b:
                pairs[(a, b)] = r
                seen[r] += 1

    votes = collections.defaultdict(collections.Counter)
    with open(os.path.join(ROOT, "drugbank_ddi.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            r = pairs.get((row["drug_id"], row["partner_id"]))
            if r is None:
                continue
            d = html.unescape(row["description"]).strip().rstrip(".")
            d = d.replace(row["drug_name"], "#Drug1").replace(row["partner_name"], "#Drug2")
            votes[r][d] += 1

    return {r: c.most_common(1)[0][0] for r, c in votes.items()}


_RULES = [
    (r"may (increase|decrease) the (.+?) activit", lambda m: f"{_ar(m[1])} {m[2]}"),
    (r"The risk or severity of (.+?) can be increased", lambda m: f"↑ risk of {m[1]}"),
    (r"The risk of a (.+?) to #Drug", lambda m: f"↑ risk of {m[1]}"),
    (r"may (increase|decrease) the excretion rate", lambda m: f"{_ar(m[1])} excretion rate"),
    (r"can cause a[n]? (increase|decrease) in the absorption", lambda m: f"{_ar(m[1])} absorption"),
    (r"The (.+?) of the active metabolites of #Drug\d can be (increased|reduced|decreased)",
     lambda m: f"{_ar(m[2])} {m[1]} (active metabolites)"),
    (r"The (.+?) of #Drug\d can be (increased|reduced|decreased)", lambda m: f"{_ar(m[2])} {m[1]}"),
    (r"may decrease effectiveness of #Drug\d as a diagnostic agent", lambda m: "↓ diagnostic efficacy"),
]


def _ar(word):
    return "↓" if word.startswith(("dec", "red")) else "↑"


def short_name(desc, rel_id, width=42):
    for pat, fn in _RULES:
        m = re.search(pat, desc)
        if m:
            s = fn(m)
            break
    else:
        s = desc
    s = s.replace("central nervous system depressant (CNS depressant)", "CNS depressant")
    s = s.replace("atrioventricular blocking (AV block)", "AV block")
    if len(s) > width:
        s = s[: width - 1] + "…"
    return f"{rel_id}  {s}"


# ── figures ─────────────────────────────────────────────────────────────────

def fig_top(labels, preds, names, out, top_n=15):
    support = collections.Counter(labels.tolist())
    keep = [c for c, _ in support.most_common(top_n)]
    cov = sum(support[c] for c in keep) / len(labels)

    idx = np.isin(labels, keep)
    cm = confusion_matrix(labels[idx], preds[idx], labels=keep).astype(float)
    row_tot = confusion_matrix(labels, preds, labels=keep).sum(axis=1, keepdims=True)
    pct = np.divide(cm, row_tot, out=np.zeros_like(cm), where=row_tot > 0) * 100

    fig, ax = plt.subplots(figsize=(13, 10.5))
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)

    for i in range(len(keep)):
        for j in range(len(keep)):
            v = pct[i, j]
            if v >= 0.5:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=9,
                        color="white" if v > 55 else "#222")

    tick = [short_name(names.get(c, f"relation {c}"), c) for c in keep]
    ax.set_xticks(range(len(keep)))
    ax.set_yticks(range(len(keep)))
    ax.set_xticklabels([str(c) for c in keep], fontsize=10)
    ax.set_yticklabels(tick, fontsize=9)
    ax.set_xlabel("Predicted interaction type (ID)", fontsize=11)
    ax.set_ylabel("True interaction type", fontsize=11)
    ax.set_title(f"6a. Confusion Matrix — {top_n} most frequent DDI types\n"
                 f"row-normalised (% of true class); these types cover "
                 f"{cov*100:.1f}% of the test set",
                 fontsize=13, pad=14)
    ax.set_xticks(np.arange(-.5, len(keep), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(keep), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", length=0)
    fig.colorbar(im, ax=ax, shrink=.8, label="% of true class")
    fig.tight_layout()
    p = os.path.join(out, "6a_confusion_top15.png")
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p, f"(coverage {cov*100:.1f}%)")


def fig_full(labels, preds, out):
    cm = confusion_matrix(labels, preds, labels=list(range(86)))
    fig, ax = plt.subplots(figsize=(9, 7.6))
    im = ax.imshow(np.maximum(cm, 0.5), cmap="viridis",
                   norm=LogNorm(vmin=0.5, vmax=max(cm.max(), 1)))
    ax.set_xticks(range(0, 86, 10))
    ax.set_yticks(range(0, 86, 10))
    ax.set_xlabel("Predicted interaction type (ID)")
    ax.set_ylabel("True interaction type (ID)")
    diag = np.trace(cm) / cm.sum()
    ax.set_title("6b. Full Confusion Matrix — all 86 DDI types (log scale)\n"
                 f"{diag*100:.1f}% of test predictions fall on the diagonal",
                 fontsize=12, pad=12)
    fig.colorbar(im, ax=ax, shrink=.85, label="test pairs (log scale)")
    fig.tight_layout()
    p = os.path.join(out, "6b_confusion_full.png")
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p, f"(diagonal {diag*100:.1f}%)")


def fig_binary(labels, preds, out):
    """Collapse the 86-class result to a single 2x2 TP/FP/FN/TN panel.

    This is the micro-averaged one-vs-rest view: every test pair contributes
    one decision per class, so the four cells sum to 86 x N.  A correct
    prediction is one TP (and 85 TNs); a wrong one is one FP plus one FN
    (and 84 TNs).  FP therefore equals FN by construction, and precision,
    recall and F1 all collapse to the same number -- the micro-F1.
    """
    n, n_cls = len(labels), 86
    correct = int((labels == preds).sum())
    wrong = n - correct
    tp, fp, fn = correct, wrong, wrong
    tn = n_cls * n - tp - fp - fn
    cm = np.array([[tp, fn], [fp, tn]], dtype=float)

    prec, rec = tp / (tp + fp), tp / (tp + fn)
    f1 = 2 * tp / (2 * tp + fp + fn)
    spec = tn / (tn + fp)

    fig, ax = plt.subplots(figsize=(9.4, 8.2))
    norm = LogNorm(vmin=max(cm.min(), 1), vmax=cm.max())
    im = ax.imshow(cm, cmap="Blues", norm=norm)

    names = [["True Positive", "False Negative"],
             ["False Positive", "True Negative"]]
    notes = [["interaction type\ncorrectly called", "interaction type\nmissed"],
             ["interaction type\nwrongly called", "interaction type\ncorrectly ruled out"]]
    for i in range(2):
        for j in range(2):
            dark = norm(cm[i, j]) > 0.55
            fg = "white" if dark else "#1a2b3c"
            sub = "#dbe8f5" if dark else "#4a5b6c"
            ax.text(j, i - .26, names[i][j], ha="center", va="center",
                    fontsize=15, weight="bold", color=fg)
            ax.text(j, i + .01, f"{cm[i, j]:,.0f}", ha="center", va="center",
                    fontsize=30, weight="bold", color=fg)
            ax.text(j, i + .29, notes[i][j], ha="center", va="center",
                    fontsize=10.5, style="italic", color=sub, linespacing=1.5)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted: this type", "Predicted: not this type"], fontsize=12)
    ax.set_yticklabels(["Actually\nthis type", "Actually\nnot this type"],
                       fontsize=12, linespacing=1.5)
    ax.tick_params(axis="both", length=0, pad=8)
    ax.set_xticks(np.arange(-.5, 2, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 2, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=3)
    ax.tick_params(which="minor", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)

    ax.set_title("6c. Binary Confusion Matrix (micro-averaged, one-vs-rest)\n"
                 f"{n:,} test drug pairs x 86 interaction types = "
                 f"{n_cls * n:,} yes/no decisions",
                 fontsize=13.5, pad=16)
    cb = fig.colorbar(im, ax=ax, shrink=.72, pad=.03)
    cb.set_label("decisions (log scale)", fontsize=10.5)

    fig.text(.5, .02,
             f"Precision {prec:.4f}     Recall {rec:.4f}     "
             f"F1 {f1:.4f}     Specificity {spec:.4f}\n"
             f"{correct:,} of {n:,} test pairs received the correct interaction type. "
             f"Each miss counts once as a false positive and once as a false negative, "
             f"so FP = FN.",
             ha="center", fontsize=10.5, color="#333", linespacing=1.7)
    fig.tight_layout(rect=[0, .075, 1, 1])
    path = os.path.join(out, "6c_confusion_binary.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path, f"(TP={tp} FP={fp} FN={fn} TN={tn})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results/graphs"))
    ap.add_argument("--top-n", type=int, default=15)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    d = np.load(os.path.join(a.exp_dir, "predictions.npz"))
    labels, preds = d["labels"], d["scores"]

    print("recovering relation names from the dataset …")
    names = build_relation_map()
    json.dump({str(k): v for k, v in sorted(names.items())},
              open(os.path.join(a.out, "relation_names.json"), "w"), indent=1)

    fig_top(labels, preds, names, a.out, a.top_n)
    fig_full(labels, preds, a.out)
    fig_binary(labels, preds, a.out)


if __name__ == "__main__":
    main()
