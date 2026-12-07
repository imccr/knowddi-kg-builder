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

### 2.1 Re-extract subgraphs (Shishir)
On Lightning AI 32-core machine, from `knowddi-kg-extractor` (commit + push the
new data files first):

```bash
python -u extract_only.py --hop 2 --max_nodes_per_hop 50 2>&1 | tee extract.log
```

~2 h 15 min. The log must report **135,023 / 19,279 / 38,528** subgraphs; the
old 135,187 / 19,224 / 38,419 means it ran on old data. Output: folder
`data/drugbank/digraph_hop_2_BKG_file/` (`data.mdb` ~110 MB + `lock.mdb`). Zip,
download, unzip into this repo at the same path.

### 2.2 Retrain the GNN (Shishir)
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

**Demo goal:** user picks 2+ Nepal medicines → every pair is checked →
each pair shows predicted interaction type, confidence and severity, ranked
most-dangerous first.

**Pipeline per drug pair:**
1. Drug name (NLEM name) → DrugBank ID → node ID (`MAPPED_286.json`,
   `APPENDED_34.json`, `raw_data/Drugbank/node2id.json`).
2. Extract the pair's subgraph on the fly with the same settings as training
   (hop 2, `max_nodes_per_hop` 50).
3. Run `best_graph_classifier.pth` → probabilities over the 86 relations →
   top prediction + confidence.
4. Fill the relation's sentence from `id2rel.txt` with the two drug names.
5. Attach severity: known DDInter label for the pair if one exists
   (`drugbank_ddi_severity.csv`), else the teammate's severity model, else
   **"Unknown" — never shown as "no risk"**.
6. Label each result as *known in DrugBank* or *predicted by the model*.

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
5. Plug in severity (step 5 above) using the contract agreed with the
   teammate (section 2.4).
6. Prepare a demo script: 2-3 rehearsed drug combinations with known
   interactions (e.g. a warfarin combination) plus one Nepal drug pair from
   the held-out test set.

**Reuse:** `../MediSafe-Nepal/` (June prototype) already has a Streamlit app,
a FastAPI API and `src/inference/predictor.py` (`DDIPredictor`). It predates
the trained model and quotes outdated numbers (196 NLEM drugs, 91.53% F1), so
adapt and verify it rather than trusting it.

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
- **Agree the hand-off contract with Shishir early:** a function or lookup
  file `(drugbank_id_a, drugbank_id_b) → Minor / Moderate / Major / Unknown`
  (+ probability if available), so the interface can call it.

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
