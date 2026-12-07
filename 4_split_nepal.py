#!/usr/bin/env python3
"""
4_split_nepal.py — distribute the Nepal DDI edges across train / valid / test.

Before this step all Nepal edges sat in train, so the test metrics only ever
measured original DrugBank pairs. This script holds out a share of the Nepal
edges so Nepal-specific performance can be reported.

Inputs (never modified):
  raw_data/Drugbank/{train,valid,test}.txt   original KnowDDI DrugBank splits
  out_train_edges.txt                         Nepal edges from 2_pull_edges.py

Outputs:
  data/drugbank/{train,valid,test}.txt        original split + Nepal share
  data/nepal_split/nepal_{train,valid,test}.txt   Nepal edges only, per split
  data/nepal_split/summary.json               counts, seed, per-drug breakdown

Split rules:
  * Same ratio as the original DrugBank split (70 / 10 / 20).
  * Stratified per Nepal drug, so every drug contributes to the test set in
    proportion to its edge count.
  * Every Nepal drug keeps at least one train edge.
  * Edges on the same unordered drug pair stay in the same split, so a test
    pair cannot leak via its reverse-direction edge in train.
  * Deterministic: fixed seed.

Re-running is safe: outputs are rebuilt from the untouched originals.
"""

import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).parent
RAW = ROOT / "raw_data/Drugbank"
NEPAL_EDGES = ROOT / "out_train_edges.txt"
OUT_DATA = ROOT / "data/drugbank"
OUT_NEPAL = ROOT / "data/nepal_split"

FIRST_NEPAL_ID = 34124
SEED = 42
RATIOS = {"valid": 0.10, "test": 0.20}   # remainder goes to train
SPLITS = ("train", "valid", "test")


def read_triplets(path: Path) -> list[tuple[int, int, int]]:
    with open(path) as f:
        return [tuple(map(int, line.split())) for line in f if line.strip()]


def write_triplets(path: Path, triplets) -> None:
    with open(path, "w") as f:
        for h, t, r in triplets:
            f.write(f"{h} {t} {r}\n")


def is_nepal(node: int) -> bool:
    return node >= FIRST_NEPAL_ID


def main() -> None:
    original = {s: read_triplets(RAW / f"{s}.txt") for s in SPLITS}
    nepal = read_triplets(NEPAL_EDGES)

    # Guard: the originals must not already contain Nepal nodes.
    for s, trips in original.items():
        assert not any(is_nepal(h) or is_nepal(t) for h, t, _ in trips), \
            f"raw {s}.txt already contains Nepal node IDs"
    assert all(is_nepal(h) or is_nepal(t) for h, t, _ in nepal), \
        "out_train_edges.txt contains an edge with no Nepal drug"
    assert all(0 <= r <= 85 for *_, r in nepal), "relation id outside 0-85"

    # Group edges by unordered pair (keeps both directions together).
    groups: dict[frozenset, list] = defaultdict(list)
    for e in nepal:
        groups[frozenset(e[:2])].append(e)

    # Edge count per Nepal drug, used to pick each group's owner.
    degree: dict[int, int] = defaultdict(int)
    for h, t, _ in nepal:
        for n in (h, t):
            if is_nepal(n):
                degree[n] += 1

    # Each group is owned by its Nepal drug; for Nepal-Nepal pairs, the
    # drug with fewer edges (so small drugs still get held-out edges).
    by_owner: dict[int, list[frozenset]] = defaultdict(list)
    for pair in groups:
        owner = min((n for n in pair if is_nepal(n)), key=lambda n: (degree[n], n))
        by_owner[owner].append(pair)

    rng = random.Random(SEED)
    assignment: dict[frozenset, str] = {}
    for owner in sorted(by_owner):
        pairs = sorted(by_owner[owner], key=lambda p: sorted(p))
        rng.shuffle(pairs)
        n = len(pairs)
        n_test = round(n * RATIOS["test"])
        n_valid = round(n * RATIOS["valid"])
        # Always leave at least one group in train.
        while n_test + n_valid > n - 1 and (n_test or n_valid):
            if n_valid:
                n_valid -= 1
            else:
                n_test -= 1
        for i, p in enumerate(pairs):
            assignment[p] = "test" if i < n_test else "valid" if i < n_test + n_valid else "train"

    nepal_split = {s: [] for s in SPLITS}
    for e in nepal:  # preserve original edge order inside each split
        nepal_split[assignment[frozenset(e[:2])]].append(e)

    # Every Nepal drug must keep a train edge (a group owner may also appear
    # as the partner in another drug's held-out group, so check all of them).
    train_nodes = {n for h, t, _ in nepal_split["train"] for n in (h, t)}
    starved = sorted(n for n in degree if n not in train_nodes)
    assert not starved, f"Nepal drugs with no train edge: {starved}"

    OUT_NEPAL.mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        write_triplets(OUT_DATA / f"{s}.txt", original[s] + nepal_split[s])
        write_triplets(OUT_NEPAL / f"nepal_{s}.txt", nepal_split[s])

    per_drug = {}
    for n in sorted(degree):
        per_drug[n] = {s: sum(n in (h, t) for h, t, _ in nepal_split[s]) for s in SPLITS}

    summary = {
        "seed": SEED,
        "ratios": {"train": 1 - sum(RATIOS.values()), **RATIOS},
        "nepal_edges": {s: len(nepal_split[s]) for s in SPLITS},
        "total_edges": {s: len(original[s]) + len(nepal_split[s]) for s in SPLITS},
        "original_edges": {s: len(original[s]) for s in SPLITS},
        "nepal_drugs_with_ddi": len(degree),
        "per_drug": per_drug,
    }
    with open(OUT_NEPAL / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("Nepal edges :", summary["nepal_edges"])
    print("Total edges :", summary["total_edges"])
    print(f"Nepal drugs with DDI edges: {len(degree)} (all keep >= 1 train edge)")
    print(f"Wrote data/drugbank/*.txt and {OUT_NEPAL.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
