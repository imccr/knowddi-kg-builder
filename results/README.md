# KnowDDI — Nepal NLEM 2021 — Results

Trained drug–drug interaction model for Nepal's National List of Essential
Medicines, mapped into the KnowDDI knowledge graph.

Training run `nepal_run`, 2026-08-22. This folder holds every result artifact.

---

## Headline results (test set, 38,419 drug pairs, 86 interaction classes)

| Metric | Validation | Test |
|---|---|---|
| macro-F1 | 0.9319 | **0.9253** |
| micro-F1 | 0.9418 | **0.9406** |
| Cohen's Kappa | 0.9310 | 0.9295 |
| ROC-AUC (one-vs-rest) | n/a | 0.9994 |
| PR-AUC | 0.9473 | 0.9542 |

Published KnowDDI DrugBank macro-F1 is ~0.91. Ours is comparable, but the graph
and splits differ (34 extra drugs, regenerated splits, lighter neighbourhood
sampling), so this is not a strict head-to-head.

**Dataset:** 1,744 drugs · 135,187 DDI edges · 1,690,924 biological edges.
320 of 324 NLEM drug substances mapped (98.8%); 34 Nepal-specific drugs added as
node IDs 34124–34157, contributing 546 DDI and 231 compound–gene edges.
Splits: 135,187 train / 19,224 valid / 38,419 test.

**Training:** 50 epochs on Kaggle T4 x2, ~5.6 min/epoch, ~5 h. Best checkpoint
selected on validation accuracy (12 improvement saves; the last is the kept
one). Training macro-F1 reached 0.977 vs 0.913 validation — mild overfitting,
which is why the final epoch was not kept.

---

## Contents

```
README.md                    this file
graphs/                      all report figures + relation_names.json
report_graphs.zip            graphs/ bundled, for emailing
metrics.csv                  per-epoch train and validation metrics (50 rows)
params.json                  exact hyperparameters used
log_train.txt                full training log, incl. per-class F1 for all 86 types
predictions.npz              the best model's raw test predictions
predictions/                 the same three arrays unpacked as .npy
best_graph_classifier.pth    the trained model (67 MB)
```

The subgraph cache is **not** here — it lives at
`../data/drugbank/digraph_hop_2_BKG_file/` (109 MB LMDB, 192,830 subgraphs).
It is only needed to retrain, not to read these results.

### graphs/

| File | Split | Shows |
|---|---|---|
| `1_training_loss.png` | train | loss vs epoch |
| `2_val_macro_f1.png` | validation | macro-F1 vs epoch |
| `3_train_vs_val_macro_f1.png` | both | overfitting check |
| `4_micro_f1_kappa.png` | validation | micro-F1 and Kappa vs epoch |
| `5_per_class_f1.png` | test | F1 for each of the 86 types |
| `6a_confusion_top15.png` | test | **use this one** — 15 most frequent types, readable labels, covers 90.6% of the test set |
| `6b_confusion_full.png` | test | all 86 types, log-scaled, for an appendix |
| `6c_confusion_binary.png` | test | single 2x2 TP/FP/FN/TN panel (micro-averaged) |
| `6_confusion_matrix.png` | test | ORIGINAL 86x86 version — superseded by 6a/6b, kept for reference |
| `7_accuracy.png` | validation | accuracy vs epoch |
| `8_roc_curve.png` | test | ROC, one-vs-rest |
| `9_auc_vs_epoch.png` | validation | ROC-AUC and PR-AUC vs epoch |

`relation_names.json` maps each relation ID (0–85) to its DrugBank description.
**Use this file, not `raw_data/Drugbank/id2rel.txt`** — see "Known issue" below.

Figures 1–4, 7, 9 come from `metrics.csv`; figures 5, 6*, 8 from
`predictions.npz`. Regenerate:

```bash
python ../pytorch/plot_graphs.py             --exp-dir . --out graphs   # 1-9
python ../pytorch/plot_confusion_readable.py --exp-dir . --out graphs   # 6a, 6b, 6c
```

### predictions.npz

The best model's raw test output:

```python
import numpy as np
d = np.load("predictions.npz")
d["labels"]   # (38419,)     true class, 0–85
d["scores"]   # (38419,)     predicted class, 0–85
d["probs"]    # (38419, 86)  per-class probability
```

`predictions/` holds the same three arrays as separate `.npy` files.

### best_graph_classifier.pth

Written with `torch.save(model)` — the whole object, not a `state_dict`.
Loading it needs `../pytorch/model/` and `../pytorch/manager/` importable on
`sys.path`, plus matching versions: torch 2.4.0+cu121 and dgl 2.4.0+cu121.

---

## Reading the metrics — three things that will trip you up

1. **The evaluator's key names are wrong.** In `log_train.txt` and the code,
   `auc` is actually **macro-F1** and `auc_pr` is **micro-F1**. `acc` equals
   micro-F1 by construction. DrugBank here is multi-class (argmax over 86
   labels), so the honest headline metrics are macro-F1, micro-F1 and Kappa.

2. **`val_roc_auc` is `nan` in `metrics.csv`.** Not all 86 classes appear in
   every validation batch. Use the test-set ROC-AUC (0.9994) and describe it as
   one-vs-rest.

3. **`params.json` records `max_nodes_per_hop: 200`, but the real value is 50.**
   The cache already existed when training ran, so that parameter was ignored.
   Any write-up must say 50.

Note also that neighbour sampling is **uniform random**, not by connection
strength — see `../pytorch/utils/graph_utils.py:128`. Extraction is therefore
stochastic; a different seed gives slightly different numbers.

---

## Known issue — Nepal edge relation labels are wrong

`raw_data/Drugbank/id2rel.txt` row order does **not** match the relation IDs
used in the dataset. Verified empirically by mapping node IDs back to DrugBank
IDs and looking up the real interaction descriptions (mean agreement 0.998, min
0.965); the recovered map disagrees with the file for all 86 relations. The
correct map is `graphs/relation_names.json`.

`2_pull_edges.py` used the file's row order, so **all 546 Nepal-specific DDI
edges carry incorrect relation labels.** Example: Asparaginase + Paclitaxel is
"increased risk of adverse effects" but was written as relation 25, which
actually means "may decrease antiplatelet activities".

Impact: 546 of 192,830 edges (0.28%). The headline metrics above are unaffected
— they are dominated by the base DrugBank data. But this must be fixed before
any Nepal-specific claim is made, and before the graph is expanded and
retrained.

## Second limitation — the metrics are not Nepal-specific

All 546 Nepal edges currently sit in the **training** split. The 34 new drugs
acquire learned embeddings, but the validation and test numbers above measure
performance on the original DrugBank test split, not on Nepali drug pairs. A
held-out Nepal partition is needed before claiming accuracy on Nepal's
essential medicines.
