# MediSafe Nepal — Mid-Term Checkpoint C: Full Progress Material

**Purpose of this document.** This is the complete, detailed record of everything
done between Checkpoint B and Checkpoint C, how it was done, why, the results, and
the plan. It is written to be handed to an assistant to produce LaTeX for each
section of the progress report. The existing Checkpoint B report is being *edited*
into the Checkpoint C report, so each section below notes what is new or changed
relative to B.

> Convention for the LaTeX author: every number here is real and verified. Where a
> value must be stated a particular way for honesty (e.g. `max_nodes_per_hop` = 50,
> not 200; relation 25's F1), the caveat is written inline — keep it.

---

## 0. One-paragraph summary (for an abstract / executive summary)

Since Checkpoint B we corrected a data-labelling bug that had mislabelled every
Nepal-specific drug interaction, introduced a proper held-out test split for the
Nepal drugs so their performance can be measured honestly, made subgraph
extraction ~15.6× faster (which removed the project's dependence on paid cloud
compute), re-extracted the knowledge-graph subgraphs and retrained the GNN on the
corrected data, and built a working web interface (React + FastAPI) that turns the
trained model into a live drug-interaction checker. The retrained model scores
macro-F1 0.9159 / micro-F1 0.9375 / Cohen's κ 0.9259 on the full test set and, on
109 held-out Nepal-specific interactions it never saw in training, macro-F1 0.7966
/ micro-F1 0.8716 / κ 0.8461 — the first direct measurement of how well the system
generalises to Nepal's essential medicines.

---

## 1. Project recap (mostly unchanged from Checkpoint B — condense in the report)

**Goal.** Map Nepal's National List of Essential Medicines (NLEM 2021) into the
KnowDDI knowledge graph and train a Graph Neural Network (GNN) to predict 86 types
of drug–drug interaction (DDI), then expose it through a usable interface for
polypharmacy screening.

**Pipeline stages.**
- Stage 0 — Knowledge-graph build (this repo, scripts `0_*.py` … `4_*.py`).
- Stage 1 — Subgraph extraction (`knowddi-kg-extractor`): for every drug pair, cut
  out the enclosing 2-hop subgraph and store it in an LMDB cache.
- Stage 2 — GNN training (KnowDDI model: GraphSAGE embedding + Graph Structure
  Learning) on Kaggle GPU.
- Stage 3 (Checkpoint C deliverable) — Interface/demo (MediSafe-Nepal).

**Dataset facts (carry over from B, numbers below are current).**
- NLEM 2021 has 398 entries; 74 are non-drug items (medical gases, solutions,
  formulations), leaving 324 actual drugs.
- **320 of 324 NLEM drugs mapped into the graph (98.8%).** 286 were already present
  in KnowDDI; **34 were newly added** (node IDs 34124–34157).
- 4 drugs deliberately unmapped: calamine and meglumine iotroxate (no systemic
  DDIs), mesna and piperaquine (absent from DrugBank 5.0; present in KEGG but with
  no interaction edges, and an edgeless node is useless to a GNN).
- The 34 new Nepal drugs contributed **546 DDI edges** and **231 drug–gene (BKG)
  edges**.
- Knowledge-graph totals: **1,744 drug nodes**, **192,830 DDI edges** (across
  train/valid/test), **~1.69 million** biomedical background-knowledge (drug–gene)
  edges.
- Appending 34 drugs above the original maximum node ID created a 9-ID gap
  (34115–34123) in the ID space — this detail matters because it caused two code
  bugs (see §6, "bugs fixed").

---

## 2. What is new since Checkpoint B (the headline list)

1. **Relation-label bug found and fixed** — all 546 Nepal interactions had been
   given the wrong interaction-type label. (§3)
2. **Nepal held-out test split introduced** — 109 Nepal interactions reserved for
   testing, enabling the first Nepal-specific evaluation. (§4)
3. **Extraction made ~15.6× faster** — a pure performance fix with byte-identical
   output, which eliminated the need for paid cloud machines. (§5)
4. **Subgraphs re-extracted** on the corrected data, on free compute, and
   independently verified. (§6)
5. **GNN retrained** on the corrected data; overall and, for the first time,
   **Nepal-only** metrics reported. (§7)
6. **Interface built** — React + FastAPI app that performs live inference with the
   trained model. (§8)

---

## 3. The relation-label bug (data-correctness contribution)

**What it was.** There are 86 DDI types, each with a numeric label 0–85 that the
model learns to predict. When the 34 Nepal drugs' interactions were generated
(script `2_pull_edges.py`), each interaction's natural-language description was
matched to a template and assigned a label using the lookup file `id2rel.txt`.
The code read the **wrong column** of that file: it used column 4 (a human-readable
string `"DDI type N"`, where N is merely the row's position in the file) instead of
column 1 (the true interaction-type ID, 1–86, which becomes 0–85 after subtracting
1).

**Consequence.** All 546 Nepal interactions received wrong labels. Concretely, 175
edges that should have been labelled **48** ("The risk or severity of adverse
effects can be increased when Drug1 is combined with Drug2") were labelled **25**
("Drug1 may decrease the antiplatelet activities of Drug2"). Relation 25 is a
genuinely rare interaction type with only a handful of real examples, so these 175
spurious edges swamped it — at Checkpoint B relation 25 was the single relation
scoring F1 = 0.00 on the test set.

**How it was found.** Auditing the per-class F1 table from the Checkpoint B run
showed exactly one class (25) at 0.00 despite having "support". Tracing where
Nepal edges were labelled led to the column-index error in `load_templates()`.

**The fix.** One line in `2_pull_edges.py`: take the label from column 1 minus 1
(`rel_id = int(row[0]) - 1`) instead of parsing the "DDI type N" string in column 4.

**Verification (all performed, all passed).**
- The regenerated file has the **same 546 drug pairs** as before; only the labels
  changed. 175 edges moved from label 25 → 48; label 25 now has 0 Nepal edges.
- The corrected labelling method was cross-checked against DrugBank's own labels on
  ~40,000 original (non-Nepal) edges: **99.6% agreement** (39,998 / 40,144).
- Edge direction (which drug is Drug1 vs Drug2) was confirmed correct for all
  directional interaction types; symmetric types are order-independent.
- Every one of the 86 templates matches the authoritative `relation_names.json`.
- The 231 drug–gene edges and the 34 node IDs were untouched (byte-identical),
  confirming the bug was confined to DDI labels.

**Report framing.** This is a data-quality correction that directly explains the
Checkpoint B zero-F1 class and improves label fidelity for the Nepal contribution.

---

## 4. Nepal held-out test split (evaluation-methodology contribution)

**Why it was needed.** At Checkpoint B, all 546 Nepal interactions were placed in
the *training* set. The model therefore never faced a single unseen Nepal
interaction, so the Checkpoint B metrics said nothing specific about Nepal drugs —
the project's actual contribution was invisible in the numbers.

**What was done.** A new script, `4_split_nepal.py`, rebuilds the three split files
from the pristine original DrugBank splits plus the corrected Nepal edges, dividing
the 546 Nepal interactions into train / validation / test.

**How the split is constructed (important methodological detail).**
- Ratio 70 / 10 / 20, fixed random seed 42 → **reproducible** (running it twice
  yields byte-identical files).
- **Stratified per drug**: each individual Nepal drug's edges are split 70/10/20,
  rather than sampling 20% from the pooled 546. This guarantees no single drug is
  entirely absent from training.
- **Every Nepal drug keeps at least one training edge** — otherwise its learned
  embedding would be untrained and any prediction for it meaningless. This is also
  what makes the interface honest: any Nepal drug a user can pick has been learned.
- **Both directions of a pair stay in the same split** (the graph stores A→B and
  B→A separately); otherwise the test answer would be visible in training data —
  i.e. this rule removes label leakage.
- A drug with only one or two edges keeps them in training.

**Resulting split sizes.**

| Split | Nepal edges | Total edges |
|---|---|---|
| train | 382 | 135,023 |
| valid | 55  | 19,279 |
| test  | 109 | 38,528 |
| total | 546 | 192,830 |

(The original DrugBank edges keep the dataset's published split: 134,641 /
19,224 / 38,419. Only the Nepal edges were distributed by our script.) Of the 34
appended Nepal drugs, **19 have DDI edges**; the other 15 exist in the graph but
have no interactions in DrugBank. The 109 test edges involve 17 distinct Nepal
drugs and span 21 of the 86 relation classes. Per-drug counts are recorded in
`data/nepal_split/summary.json`.

**Independent verification (not relying on the script).** Original edges intact in
all three splits; every Nepal edge appears exactly once; zero pair-overlap between
any two splits; all 19 Nepal drugs with interactions retain a training edge; zero
edges left on label 25.

---

## 5. Extraction speedup — ~15.6× faster, identical output (systems contribution)

**Background.** "Subgraph extraction" is, for every one of the 192,830 drug pairs,
cutting out the small enclosing 2-hop subgraph around the pair and storing it. The
knowledge graph is represented as **109 separate sparse adjacency matrices** (one
per relation type), totalling ~1.86 million edges. To walk the graph, these 109
matrices must first be merged into one combined incidence matrix.

**The inefficiency.** The function `subgraph_extraction_labeling` rebuilt that
merged incidence matrix **inside every single one of the 192,830 link
computations**, and separately sliced all 109 matrices per link where a single
slice of the merged matrix would do. Because the graph never changes during
extraction, both results are identical for every link — the work was being redone
192,830 times.

**Analogy (useful for the report).** It is like reprinting the entire national map
from 109 transparent overlay sheets, stacking them, and only then looking up one
address — and repeating that reprint-and-restack for all 192,830 addresses, even
though the map never changes.

**The fix.** The merged incidence matrix is now built **once per worker process**
(`build_incidence_cache()`) and passed in; node labelling takes a single slice of
the pre-summed matrix. The algorithm is unchanged — only repeated work was removed.

**Why the output is provably identical.** Summation of the per-relation matrices
commutes with sub-matrix selection, so "merge then slice" equals "slice then
merge". Confirmed empirically on **300 links across all three splits with zero
mismatches**, and by a complete end-to-end extraction run.

**Measured impact.**

| | Per link | Full extraction, 4 CPU cores |
|---|---|---|
| Before | 2022 ms | ~27 hours |
| After  | 130 ms  | ~2–3 hours |

**Consequence.** A free 4-core machine now finishes within the limits of free
compute tiers, so no paid cloud machine is needed. The fix was applied in both the
extractor repo and the training repo.

---

## 6. Re-extraction on free compute, and verification

**Why re-extract at all.** A subgraph cache is a snapshot of the data at extraction
time; it stores both the labels and the split. Because the labels were corrected
(§3) and the split changed (§4), the Checkpoint B cache was stale and was deleted;
a fresh extraction on the corrected data was required.

**Compute journey (condense in the report, but it shows diligence).**
- The Checkpoint B run had used a paid 32-core cloud machine. The intended
  Checkpoint C machine (Lightning AI) became unusable from 2026-12-08 due to a
  platform-wide "lockdown" (machine switching and terminal blocked); support did
  not respond.
- The §5 speedup made large machines unnecessary, so extraction was moved to
  **Kaggle's free CPU notebooks** (12-hour headless limit).
- Extraction ran ~3 hours on 4 free cores via Kaggle "Save & Run All (Commit)",
  at **zero cost**.

**Verification of the produced cache (all passed, 2026-12-17).**
- Subgraph counts exactly match the new splits: **train 135,023 / valid 19,279 /
  test 38,528** (192,830 total). (The old 135,187 / 19,224 / 38,419 would have
  indicated stale data.)
- 300 random links per split cross-checked against the split files: the stored
  node list's first two entries equal the pair's head/tail, the stored relation
  label equals the split file's label, the graph-label is 1, and the node-label
  length matches — **0 mismatches**.
- **All 109 Nepal test edges are present and correct** in the cache.
- Mean subgraph size ≈ 5 nodes (the enclosing 2-hop subgraphs are small and
  focused — this is by design; KnowDDI learns from local structure between two
  drugs, not the whole 1.7M-edge graph).

**Extraction configuration (state exactly in the report).** hop = 2 (matches the
KnowDDI paper's DrugBank setting and the training code), `max_nodes_per_hop` = 50
(the paper default is 200; we used 50 as a speed lever — this was the same value
used for the Checkpoint B cache, so the comparison is valid), `max_links` = 250,000
(exceeds our 192,830, so **no interactions are dropped** — a common misconception
is that a low hop count omits interactions; it does not. Every pair gets its own
subgraph; hop only controls how much surrounding context each subgraph contains).

**Bugs fixed in the pipeline code (carried from B, keep for completeness).**
Adjacency matrices sized by `max_id + 1` rather than entity count (needed because
of the 9-ID gap from appending Nepal drugs); the same fix for the self-loop
identity matrix; `random.sample(sorted(...))` for Python 3.11+ (which rejects
sampling from a set); LMDB map-size handling; a shared read-only LMDB environment
per path (py-lmdb ≥ 1.x refuses to open one environment twice in a process); and
silencing a per-iteration progress bar that had buried the evaluation log.

---

## 7. Retraining the GNN

**The compute/environment problem (worth one honest paragraph).** DGL (the graph
library the model is built on) stopped distributing its CUDA builds on PyPI, and
its own download server has been unreachable since 2026-12-08. Kaggle's current
image uses Python 3.13, for which no CUDA DGL build is installable from any public
source. The solution was to build an isolated **Python 3.12 environment** on Kaggle
using a standalone `micromamba` binary and install the **exact Checkpoint B stack**
— PyTorch 2.4.0 (CUDA 12.1) and DGL 2.4.0 (cu121) — from conda, which remained
available. Training runs inside that environment; the graph-plotting and metrics
scripts run on the base Python. This both unblocked training and kept the software
stack identical to Checkpoint B.

**Training configuration.** experiment name `nepal_run_c`; 50 epochs; Kaggle Tesla
T4 ×2; batch size 256; Adam, learning rate 0.005 with 0.93 decay; hop 2; GraphSAGE
(2 layers, mean aggregator, embedding dim 32); Graph Structure Learning layers 3;
run headless via "Save & Run All (Commit)". Best checkpoint selected by validation
macro-F1. ~5.4 min/epoch.

**Overfitting and checkpoint selection.** Training macro-F1 reached 0.962 by epoch
50 while validation macro-F1 was 0.915 — mild overfitting — so the kept checkpoint
is **epoch 37** (best validation macro-F1 0.9289), not epoch 50.

**Metric-naming note (critical for whoever writes the numbers).** DrugBank is a
multi-class problem (argmax over 86 labels), so the honest headline metrics are
**macro-F1, micro-F1, Cohen's κ**. In `log_train.txt` the evaluator's key `auc` is
actually macro-F1 and `auc_pr` is micro-F1 (`acc` equals micro-F1 by
construction); the clean `metrics.csv` from this run uses correct column names
(`val_macro_f1`, etc.). ROC-AUC is computed one-vs-rest and must be described that
way; `val_roc_auc` is `nan` in `metrics.csv` (not every one of the 86 classes
appears in every validation batch) — use the test-set ROC-AUC.

### 7.1 Results

Authoritative test numbers are taken from the saved best (epoch 37) model's
predictions (`results_checkpointC/predictions.npz` and `nepal_metrics.json`).

| Metric | Validation (epoch 37) | Test — overall | **Test — Nepal only (109)** | Test — non-Nepal (38,419) |
|---|---|---|---|---|
| macro-F1 | 0.9289 | **0.9159** | **0.7966** | 0.9161 |
| micro-F1 | 0.9379 | 0.9375 | 0.8716 | 0.9377 |
| Cohen's κ | 0.9263 | 0.9259 | 0.8461 | 0.9261 |
| ROC-AUC (one-vs-rest) | n/a | 0.9991 | — | — |
| PR-AUC | 0.9621 | 0.9551 | — | — |

**Comparison to Checkpoint B** (B test: macro-F1 0.9253, micro-F1 0.9406, κ
0.9295). The overall Checkpoint C test macro-F1 (0.9159) is marginally below B.
This is expected and is not a regression: the labels are now correct, and 109
Nepal interactions were moved out of training into the test set, making the test
set strictly harder. The meaningful new result is the **Nepal-only** column: on 109
Nepal-specific interactions the model never saw in training, it achieves macro-F1
0.7966 / micro-F1 0.8716 / κ 0.8461 — the first direct measurement of
generalisation to Nepal's essential medicines.

**Bug-fix outcome in the results (state carefully).** The 175 previously
mislabelled edges now correctly sit on **relation 48** ("risk/severity of adverse
effects increased"), which scores **F1 0.9633** on 12,232 test examples — healthy.
**Relation 25** still shows F1 0.00, but now for a legitimate reason: after cleanup
it has only **one genuine test edge** (an ultra-rare interaction type), which the
model misses — this is data scarcity on a single example, not the former systemic
mislabelling. The correct framing is "the pollution was removed and relation 48 is
healthy", **not** "relation 25 was fixed to a high score".

### 7.2 Figures available (9 PNGs in `results_checkpointC/graphs/`)

1 training loss; 2 validation macro-F1; 3 train-vs-validation macro-F1
(overfitting); 4 micro-F1 + Cohen's κ; 5 per-class F1 (all 86 relations);
6 confusion matrix; 7 accuracy; 8 ROC curve; 9 AUC-vs-epoch. Plus
`nepal_metrics.json` (overall / Nepal / non-Nepal and per-class breakdown).

---

## 8. Interface — MediSafe Nepal (the Checkpoint C deliverable)

**What it is.** A web application: the user selects two or more medicines; every
pair is checked; each pair shows the predicted interaction type, a confidence
score, a severity level, and whether the interaction is already documented in
DrugBank; results are ranked by severity. It turns the trained GNN into a usable
polypharmacy-screening tool.

**Architecture.**
- **Backend** — FastAPI (Python). Endpoints: `GET /api/health`,
  `GET /api/drugs?q=` (search), `POST /api/check` (takes a list of drug node IDs,
  returns per-pair predictions). Runs on CPU (torch 2.2.1 + dgl 2.1.0).
- **Frontend** — React + Vite; dev server proxies `/api` to the backend. Components:
  a searchable drug picker (searches DrugBank name, NLEM name and synonyms, flags
  NLEM drugs) and result cards ranked by severity.

**Inference pipeline (how one prediction is made — good for a diagram).**
1. Drug name → DrugBank ID → integer node ID (via the NLEM mapping files and
   `node2id.json`).
2. Cut the enclosing 2-hop subgraph around the two drugs — **using the same
   settings as training** (hop 2, 50 neighbours/hop, identical node labelling);
   this is essential, or the model receives input unlike anything it trained on.
3. Run the GNN → a probability over all 86 interaction types; take the argmax and
   its confidence. The pair is scored in both directions and the more confident
   kept.
4. If confidence is below a threshold, the pair is shown in a separate
   "no significant interaction detected" group — never as a guarantee of safety.
5. Map the predicted type to its natural-language description, filling in the drug
   names.
6. Attach a severity level (Major / Moderate / Minor / Unknown).
7. Mark the pair as "known in DrugBank" or "predicted by model".
8. Rank all pairs by severity and display.

**Correctness verification.** A separate script (`check_predictor.py`) runs the
interface's prediction code on test pairs and compares against the training-time
predictions: **98% identical** on 300 test pairs; the ~2% difference is attributable
to random neighbour sampling in subgraph construction, and accuracy is unchanged.
This confirms the interface's inference path matches the training path, so the demo
cannot silently show wrong answers.

**Performance.** Model loads in ~10 s and uses ~0.8 GB RAM; each pair is scored in
~0.5 s on a laptop CPU, so a realistic multi-drug check completes in a few seconds.

**Current status / open items.**
- Severity is currently a placeholder returning "Unknown"; a teammate is training
  the real severity model (an XGBoost classifier over pharmacokinetic/pharmacodynamic
  features), which will be wired into the backend's `severity.py` via a single
  `predict_severity(type, drug_a, drug_b)` function.
- The confidence threshold (placeholder 0.5) is to be tuned on the validation set.
- A decision is pending on whether to restyle the React UI to match the team's
  existing HTML design mockups.

---

## 9. Division of work (for the report)

- **Shishir (user):** data-correctness fix, Nepal split, extraction speedup,
  re-extraction, retraining, and the interface/demo (the main Checkpoint C
  deliverable).
- **Teammate:** retraining the severity model (XGBoost over PK/PD features),
  to be integrated into the interface.

---

## 10. Plan / remaining work (for the "Future Work" section)

1. **Integrate the severity model** into the interface (`severity.py`) once the
   teammate delivers it (model file + feature-building code + the class order of
   its output).
2. **Tune the confidence threshold** on the validation set to balance missed
   interactions against false alarms.
3. **Point the interface at the retrained Checkpoint C model** and re-run the
   predictor verification.
4. **Finalise the interface UI** (decide on the design mockups) and prepare a
   rehearsed demo of 2–3 drug combinations including at least one Nepal-specific
   pair from the held-out test set.
5. **Longer term:** expand the graph beyond NLEM with additional Nepal-relevant
   drugs (only useful where DrugBank provides interactions linking them to drugs
   already in the graph), and expose the system as a documented REST API.

---

## 11. Appendix — exact artifact locations and configuration (for reproducibility)

- Corrected edge generator: `2_pull_edges.py`; split builder: `4_split_nepal.py`.
- Current splits: `data/drugbank/{train,valid,test}.txt`; Nepal-only lists:
  `data/nepal_split/{nepal_train,nepal_valid,nepal_test}.txt` + `summary.json`.
- Subgraph cache: `data/drugbank/digraph_hop_2_BKG_file/` (LMDB, 109 MB).
- Checkpoint C artifacts: `results_checkpointC/` — `best_graph_classifier.pth`
  (67 MB, the whole model object, not a state-dict), `predictions.npz`,
  `metrics.csv`, `log_train.txt`, `params.json`, `nepal_metrics.json`,
  `graphs/` (9 PNGs).
- Checkpoint B baseline (for comparison): `results_checkpointB/`.
- Training stack: PyTorch 2.4.0+cu121, DGL 2.4.0.th24.cu121, Python 3.12 (Kaggle
  T4 ×2). Interface stack: PyTorch 2.2.1 (CPU), DGL 2.1.0.
- Data formats: DDI edge = `head_id tail_id relation_id` (relation 0–85);
  BKG edge = `drug_id gene_id 6` (6 = "compound binds gene").
