# Remaining Work — Mid-Term Checkpoint C

_Last updated: 2026-12-07._

Checkpoint C must show **progress since Checkpoint B (August 2026)** and include
a **small live demo of the interface**.

| Who | Owns |
|---|---|
| Shishir | Pipeline re-run (extraction + retraining), **interface + demo** |
| Teammate | Severity model retraining and benchmarking |

---

## 1. Done since Checkpoint B

### 1.1 Relation-label bug fixed (2026-12-07)
All 546 Nepal DDI edges carried the wrong interaction-type label.
`2_pull_edges.py` read column 4 of `raw_data/Drugbank/id2rel.txt`
(`DDI type N`, only a row counter) instead of column 1 (`Interaction type`,
the real 1-86 ID). Fixed: `rel_id = int(row[0]) - 1` (the dataset counts 0-85).

- Verified on ~40,000 original DrugBank edges: the new mapping reproduces the
  dataset's own labels 99.6% of the time; edge direction is correct.
- 175 Nepal edges ("risk or severity of adverse effects increased") moved from
  label 25 to the correct label 48.
- This explains Checkpoint B's only zero-F1 class: label 25 has just 5 genuine
  training edges and was swamped 35:1 by the mislabelled ones. Its single test
  pair was predicted as 48. **Expect relation 25's F1 to recover after
  retraining** — a concrete before/after for the report.

### 1.2 Nepal edges held out for evaluation (2026-12-07)
At Checkpoint B all 546 Nepal edges were in train, so the metrics measured only
DrugBank pairs. New script `4_split_nepal.py` spreads them like the original
split (70/10/20, stratified per drug, seed 42):

| | Train | Valid | Test |
|---|---|---|---|
| Nepal edges | 382 | 55 | 109 |
| Total edges | 135,023 | 19,279 | 38,528 |

Rules: every Nepal drug keeps at least one train edge; both directions of a
pair stay in the same split (no leakage). Nepal-only lists are in
`data/nepal_split/`. Verified: originals intact, each Nepal edge exactly once,
zero pair overlap between splits.

Note for the report: 114 test pairs of the *original* KnowDDI DrugBank split
also occur in its train split. This is inherited from the dataset; none are
Nepal pairs.

### 1.3 Clean-up
The stale Checkpoint B subgraph cache (old labels, old split) was deleted. New
split files are synced into `../knowddi-kg-extractor/data/drugbank/`.

---

## 2. To do for Checkpoint C

### 2.1 Re-extract subgraphs (Shishir) — DONE 2026-12-16

Ran on **Kaggle free CPU** (Accelerator None, Internet On, Save & Run All
Commit), ~3 h of the 12 h limit, **zero cost**. Made possible by the
2026-12-16 incidence-cache speedup (~15x), which removed the need for a paid
32/64-core machine. Lightning AI stayed locked ("Not available during the
lockdown"); support never replied. GitHub Codespaces offered only 2/4-core on
the Free plan (Student Pack still pending).

Kaggle dataset `shishir67/knowddi-nepal-extract-input`, built from
`../knowddi-nepal-extract-input.zip`. Two earlier versions failed: v1 because
`!shell` commands do not fail a notebook (it reported "Successful" while the
input path was wrong), v2 because Kaggle mounts datasets deeper than expected
(`/kaggle/input/datasets/...`). The working cell locates the code with
`glob.glob('/kaggle/input/**/extract_only.py', recursive=True)` and runs every
step through `subprocess.run(..., check=True)`.

**Output, verified 2026-12-17:** `data/drugbank/digraph_hop_2_BKG_file/`
(`data.mdb` 109 MB + `lock.mdb`), from `subgraph_cache.zip` (6.9 MB,
git-ignored).

| Split | num_graphs | Expected |
|---|---|---|
| train | 135,023 | 135,023 OK |
| valid | 19,279 | 19,279 OK |
| test | 38,528 | 38,528 OK |

Also checked: 300 random links per split cross-checked against
`train/valid/test.txt` — `nodes[0]`/`nodes[1]` equal head/tail, `r_label`
equals the relation, `g_label` is 1, `n_label` length matches — **0
mismatches**; all **109 Nepal test edges present and correct**; mean subgraph
size ~5 nodes.

### 2.2 Retrain the GNN (Shishir)

**Status 2026-12-17: ready to run, paused by user.** Kaggle moved to Python 3.13,
for which NO cuda DGL is installable (data.dgl.ai down since 2026-12-08 - broken
TLS; S3 wheel files 403; conda/PyPI stop at py312). Solution that WORKS NOW
(verified on Kaggle): build a py312 env with `micromamba` and the exact
Checkpoint B stack (torch 2.4.0 + dgl 2.4.0.th24.cu121 from conda), run train.py
inside it. The 3 Kaggle cells are in the 2026-12-17 chat. Key gotchas:
- Kaggle has no `conda` on PATH -> use standalone micromamba
  (`https://micro.mamba.pm/api/micromamba/linux-64/latest`).
- install dgl `--no-deps`, then pip add its helpers: numpy<2 scipy<1.14 lmdb
  networkx scikit-learn tqdm pandas **psutil requests pydantic** (psutil/requests/
  pydantic are the ones --no-deps drops; missing psutil was the last error).
- dgl needs torch's bundled CUDA libs: set
  `LD_LIBRARY_PATH=<env>/lib/python3.12/site-packages/torch/lib`.
- run train.py with the env python; run plot_graphs.py + nepal_metrics.py with
  the BASE python (py313 has matplotlib/sklearn, no dgl needed).
Upload: `../knowddi-nepal-train-input.zip` (now includes nepal_metrics.py,
requirements.txt) as the dataset; attach the extraction notebook's
subgraph_cache.zip as the cache. Experiment name `nepal_run_c`.
Alternative once data.dgl.ai is back: on the py313 image with torch 2.5.1
preinstalled, just `pip install dgl==2.5.0+cu121 -f
https://data.dgl.ai/wheels/torch-2.5/cu121/repo.html` - no env needed.

Kaggle, GPU T4 x2, **Save & Run All (Commit)**, ~5 h. Upload a fresh dataset
from this repo (`data/drugbank/` with the new cache + `pytorch/`) — **not**
`../knowddi_kaggle_upload/` or `knowddi_kaggle_upload.zip`, which hold old data.

Report:
- Overall test macro-F1 / micro-F1 / Kappa vs Checkpoint B
  (0.9253 / 0.9406 / 0.9295).
- **Nepal-only test metrics** on the 109 held-out Nepal edges — the new
  headline result. Requires slicing predictions by the Nepal test pairs
  (check that `predictions.npz` order matches `test.txt`).
- Relation 25 F1 before (0.00) vs after.

### 2.3 Interface + demo (Shishir) — the Checkpoint C deliverable

**Status 2026-12-08: built** in `../MediSafe-Nepal/` — React + Vite frontend,
FastAPI backend. Working: drug search (DrugBank name, NLEM name, synonyms;
NLEM flagged), pair checking in both directions, known-in-DrugBank tag,
ranking, low-confidence group. Predictor verified 98% identical to
training-time predictions on 300 test pairs. Remaining: severity model hook,
threshold tuning, demo script. The plan below is kept for reference.

**Demo goal:** user picks 2+ Nepal medicines → every pair is checked →
each pair shows predicted interaction type, confidence and severity, ranked
most-dangerous first.

**Two trained models run one after the other:**
GNN (`best_graph_classifier.pth`) → interaction type (1 of 86) + confidence →
severity model (teammate's XGBoost; input = that interaction type as a PK/PD
vector) → Minor / Moderate / Major + probability. Severity is **predicted by the
model, not looked up**.

**Pipeline per drug pair:**
1. Drug name (NLEM name) → DrugBank ID → node ID (`MAPPED_286.json`,
   `APPENDED_34.json`, `raw_data/Drugbank/node2id.json`).
2. Extract the pair's subgraph on the fly with the same settings as training
   (hop 2, `max_nodes_per_hop` 50).
3. Run `best_graph_classifier.pth` → probabilities over the 86 relations →
   top prediction + confidence.
4. **Confidence threshold** (from the Checkpoint B design): the GNN has no
   "no interaction" class, so if the top probability is below a threshold
   (tuned on the validation set) the pair is shown as "no significant
   interaction detected", grouped below the others — never as "safe".
5. Fill the relation's sentence from `id2rel.txt` with the two drug names.
6. **Severity model:** turn the predicted type into the PK/PD feature vector
   exactly as in the teammate's training code, run the severity model →
   Minor / Moderate / Major + probability. If features cannot be built for a
   pair, show **"Unknown"**.
7. Label each result as *known in DrugBank* or *predicted by the model*.
8. Flag a drug that is not in NLEM, but still predict for it.

**Build steps:**
1. Load the model locally on CPU. It was saved with `torch.save(model)` (whole
   object), so `pytorch/model/` and `pytorch/manager/` must be importable; use
   `map_location="cpu"`. Match torch 2.4.0 / dgl 2.4.0 (CPU builds).
2. Write a `predict_pair(drug_a, drug_b)` function.
3. **Check it against the test set:** for a sample of test pairs, the
   predictions must match `predictions.npz`. Without this the demo may show
   wrong answers silently.
4. Streamlit UI: multi-select of NLEM drug names, results table/cards ranked
   by severity, a medical disclaimer.
5. Plug in the severity model (step 6 above) using the hand-off agreed with
   the teammate (section 2.4).
6. Prepare a demo script: 2-3 rehearsed drug combinations with known
   interactions (e.g. a warfarin combination) plus one Nepal drug pair from
   the held-out test set.

**Stack:** React + Vite frontend, FastAPI backend, in `../MediSafe-Nepal/`
(the old June Streamlit prototype was removed).

**Speed:** subgraph extraction is CPU-bound (~0.5-2 s per pair on a laptop).
Fine for 3-5 drugs (3-10 pairs); show a progress indicator. If too slow,
pre-compute predictions for all NLEM pairs offline.

**Fallback:** if retraining is not finished before the demo, the interface
can run on the Checkpoint B model — the code is identical, only the `.pth`
file changes. Say so in the presentation.

### 2.4 Severity model (teammate)
- Retrain to raise the Checkpoint B baseline macro-F1 of 0.52. Main problems:
  class imbalance (Moderate is 71% of the labelled set) and Major↔Moderate
  confusion (827 Major→Moderate, 1431 Moderate→Major). Plan: add graph node
  features to the PK/PD vectors.
- Benchmark against other classifiers on a common split (macro-F1, balanced
  accuracy).
- Bring the code and metrics into this repo.
- Coverage limit: only ~11.6% of the 658,079 DDInter-joined records carry a
  severity label (Moderate 8.0%, Major 3.2%, Minor 0.4%).
- **Hand-off to Shishir (agree early):**
  - the trained model file (XGBoost, e.g. `.json` / `.pkl`) and the library
    version it was saved with;
  - the feature-building code: predicted interaction type (0-85, plus drug IDs
    if graph node features are added) → feature vector, identical to training;
  - one function the interface calls:
    `predict_severity(rel_id, drug_a, drug_b) → (Minor/Moderate/Major, probability)`;
  - the label order of the model's output classes.
  Until it arrives, the interface uses a placeholder that returns "Unknown".

### 2.5 Checkpoint C report / slides
Progress since B: bug fix (cause of the zero-F1 class), Nepal held-out
evaluation, retrained results vs baseline, severity results, live demo.

---

## 3. After Checkpoint C

- **Graph expansion beyond NLEM.** All 320 mappable NLEM drugs are already in
  the graph. Adding more needs a list of drugs sold in Nepal outside NLEM (e.g.
  the Department of Drug Administration's registered-medicines list), and a
  new drug only helps if DrugBank has interactions linking it to drugs already
  in the graph. Requires another extraction + retraining.
- REST API (FastAPI) for integration, if needed beyond the demo.

## 4. Not planned

Hyperparameter sweep and PrimeKG coverage for mesna and piperaquine are
deferred. Calamine and meglumine iotroxate are excluded permanently (no
systemic DDIs).
