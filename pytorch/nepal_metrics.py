#!/usr/bin/env python3
"""
Nepal-only evaluation for Checkpoint C.

Slices the test-set predictions down to the held-out Nepal edges and reports
their metrics beside the overall ones, so the report can state how well the
model does on the drugs this project actually added.

Reads  <exp_dir>/predictions.npz   (labels, scores, probs) written by train.py
       data/drugbank/test.txt      (the pairs, in the same row order)
       data/nepal_split/nepal_test.txt
Writes <out_dir>/nepal_metrics.json and prints a summary table.
"""
import argparse
import json
import os

import numpy as np
from sklearn.metrics import (cohen_kappa_score, f1_score, accuracy_score,
                             precision_score, recall_score)


def read_triples(path):
    out = []
    with open(path) as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 3:
                out.append((int(parts[0]), int(parts[1]), int(parts[2])))
    return out


def block(labels, scores, name):
    """Metrics for one slice of the predictions."""
    if len(labels) == 0:
        return {"name": name, "n": 0}
    return {
        "name": name,
        "n": int(len(labels)),
        "accuracy": float(accuracy_score(labels, scores)),
        "macro_f1": float(f1_score(labels, scores, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(labels, scores, average="micro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, scores, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(labels, scores, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(labels, scores, average="macro", zero_division=0)),
        "cohen_kappa": float(cohen_kappa_score(labels, scores)),
        "n_classes_present": int(len(set(labels.tolist()))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_dir", required=True,
                    help="experiment folder holding predictions.npz")
    ap.add_argument("--data_dir", default="../data",
                    help="folder holding drugbank/ and nepal_split/")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--relation_names", default=None,
                    help="optional relation_names.json for readable per-class rows")
    args = ap.parse_args()

    out_dir = args.out_dir or args.exp_dir
    os.makedirs(out_dir, exist_ok=True)

    npz = np.load(os.path.join(args.exp_dir, "predictions.npz"))
    labels = np.asarray(npz["labels"]).ravel()
    scores = np.asarray(npz["scores"]).ravel()

    test = read_triples(os.path.join(args.data_dir, "drugbank", "test.txt"))
    if len(test) != len(labels):
        raise SystemExit(
            f"test.txt has {len(test)} rows but predictions.npz has {len(labels)}. "
            "The predictions and the split files are out of step - do not trust "
            "any Nepal slice taken from them."
        )

    # predictions.npz is written in test.txt order; verify before relying on it
    file_rels = np.array([r for _, _, r in test])
    agree = int((file_rels == labels).sum())
    if agree != len(labels):
        raise SystemExit(
            f"Row order mismatch: only {agree}/{len(labels)} labels in "
            "predictions.npz match test.txt. Cannot map rows to drug pairs."
        )

    nepal = set(read_triples(os.path.join(args.data_dir, "nepal_split", "nepal_test.txt")))
    mask = np.array([t in nepal for t in test], dtype=bool)
    found = int(mask.sum())
    if found != len(nepal):
        print(f"WARNING: {found} of {len(nepal)} Nepal test edges located in test.txt")

    report = {
        "overall": block(labels, scores, "overall test set"),
        "nepal_only": block(labels[mask], scores[mask], "Nepal held-out edges"),
        "non_nepal": block(labels[~mask], scores[~mask], "test set minus Nepal"),
        "nepal_edges_expected": len(nepal),
        "nepal_edges_found": found,
    }

    # per-class F1, with the relations this project cares about called out
    per_class = f1_score(labels, scores, average=None,
                         labels=list(range(86)), zero_division=0)
    names = {}
    if args.relation_names and os.path.exists(args.relation_names):
        with open(args.relation_names) as fh:
            names = json.load(fh)
    report["per_class_f1"] = {
        str(i): {"f1": float(per_class[i]),
                 "support": int((labels == i).sum()),
                 "name": names.get(str(i), "")}
        for i in range(86)
    }
    # relation 25 scored 0.00 at Checkpoint B because 175 Nepal edges were
    # mislabelled onto it; relation 48 is where those edges now sit.
    report["watch"] = {str(i): report["per_class_f1"][str(i)] for i in (25, 48)}

    path = os.path.join(out_dir, "nepal_metrics.json")
    with open(path, "w") as fh:
        json.dump(report, fh, indent=2)

    hdr = f"{'slice':<26}{'n':>8}{'macro-F1':>11}{'micro-F1':>11}{'kappa':>9}"
    print("\n" + hdr)
    print("-" * len(hdr))
    for key in ("overall", "nepal_only", "non_nepal"):
        b = report[key]
        if b["n"]:
            print(f"{b['name']:<26}{b['n']:>8}{b['macro_f1']:>11.4f}"
                  f"{b['micro_f1']:>11.4f}{b['cohen_kappa']:>9.4f}")
    print("\nrelations to watch (Checkpoint B had relation 25 at F1 0.00):")
    for i in (25, 48):
        w = report["watch"][str(i)]
        print(f"  rel {i:>2}: F1 {w['f1']:.4f}  support {w['support']:>5}  {w['name'][:60]}")
    print(f"\nwritten: {path}")


if __name__ == "__main__":
    main()
