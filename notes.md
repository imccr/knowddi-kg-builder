# Project notes — questions and answers

Running log. Newest entry at the bottom. Each entry is a question I asked,
with the full explanation below it.

| # | Question | Date |
|---|---|---|
| [Q1](#q1--what-are-135023--19279--38528-and-what-did-we-change-to-make-extraction-faster) | What are 135,023 / 19,279 / 38,528, and what did we change to make extraction faster? | 2026-12-16 |
| [Q2](#q2--how-is-the-data-split-done-is-it-random-do-train-valid-and-test-all-contain-nlem-drugs-and-what-exactly-is-the-input-to-gnn-training) | How is the data split done, is it random, do train/valid/test all contain NLEM drugs, and what exactly is the input to GNN training? | 2026-12-17 |

---

## Q1 — What are 135,023 / 19,279 / 38,528, and what did we change to make extraction faster?

*Asked 2026-12-16.*

**Short answer.** Those three numbers are the drug-pair links in the train,
valid and test splits — 192,830 subgraphs in total, and our check that the run
used the corrected data. The speedup came from deleting repeated work, not from
changing the algorithm: the code rebuilt the same merged graph for every one of
the 192,830 links, and sliced 109 matrices per link where one slice would do.
Doing both once instead made it 15.6× faster, with byte-identical output.


### The three numbers

These are the **drug-pair links in each data split**:

| Split | Links | What it is |
|---|---|---|
| train | 135,023 | pairs the model learns from |
| valid | 19,279 | pairs used to pick the best epoch |
| test | 38,528 | pairs the model never sees in training |
| **total** | **192,830** | **subgraphs extraction must cut** |

Every link needs its own subgraph, so these numbers are exactly how many times
the extraction loop runs.

They are also our **correctness check**. The extraction log must report these
three numbers. If it reports the old **135,187 / 19,224 / 38,419**, the run used
stale data from before two fixes made in December 2026:

1. the relation-label bug fix (546 Nepal edges had the wrong interaction type), and
2. the Nepal split (Nepal edges moved out of train into valid and test).

Same graph, different numbers — because 546 edges were redistributed.

---

### What extraction actually does

The model does not look at the whole knowledge graph when judging a drug pair.
For each pair it looks at a small neighbourhood: the two drugs, plus everything
within 2 hops of **both** of them (other drugs, genes, and the edges between
them). That neighbourhood is the "subgraph".

Extraction is the job of cutting out all 192,830 of these neighbourhoods ahead
of time and storing them in a database, so training does not have to recompute
them every epoch.

#### How the graph is stored

The combined network has about **1.83 million edges** — 135,023 drug–drug
interaction edges plus 1,690,924 drug–gene edges. But they are **not** kept in
one structure. They are kept as **109 separate sparse matrices**, one per
relation type:

```
matrix 0   → all edges of interaction type 0
matrix 1   → all edges of interaction type 1
...
matrix 85  → all edges of interaction type 85
matrix 86+ → the biological knowledge-graph relations
```

This split is deliberate: the model needs to know *which type* each edge is.

But to answer "who are this drug's neighbours?" the type does not matter — you
just need to know a connection exists. So before walking the graph, the 109
matrices must be **merged into one**. That merging step is where the waste was.

---

### The analogy

Imagine the Nepal road network stored as **109 separate transparent sheets**.
One sheet has only the highways, one only the gravel roads, one only the
footpaths, and so on. Each sheet alone is useless for navigation.

To plan any journey you first **stack all 109 sheets on a light table** to see
the complete road network. Stacking them takes about 45 seconds of work.

Now you are asked to plan **192,830 journeys**.

The sensible method: stack the sheets **once**, leave the stack on the table,
and plan all 192,830 journeys on it.

What the original code did: stack all 109 sheets, plan **one** journey,
**throw the stack away**, then stack all 109 sheets again for the next journey.
192,830 times.

And it did this **twice per journey** — once at the start and once more at the
end, as I explain below.

The road network never changes between journeys. The stack was identical every
single time.

---

### The actual code

#### Waste #1 — merging all 109 matrices, once per link

The function that handles **one** drug pair began like this:

```python
def subgraph_extraction_labeling(ind, rel, A_list, hop=1, ...):
    A_incidence = incidence_matrix(A_list)   # ← merge all 109 matrices
    A_incidence += A_incidence.T             # ← make it symmetric
    ...
    root1_nei = get_neighbor_nodes({ind[0]}, A_incidence, hop, max_nodes_per_hop)
    root2_nei = get_neighbor_nodes({ind[1]}, A_incidence, hop, max_nodes_per_hop)
```

`incidence_matrix(A_list)` walks all 109 matrices, collects all ~1.83 million
edges into one big list of (row, column) pairs, and builds a single sparse
matrix from them. Measured on this dataset: **0.76 seconds**.

That is 0.76 s of work, repeated 192,830 times, producing an **identical**
result every time, because `A_list` is never modified during extraction.

0.76 s × 192,830 = about **40 hours of pure waste** on one core.

#### Waste #2 — slicing all 109 matrices, once per link

Further down, after deciding which nodes belong in the subgraph:

```python
    subgraph = [adj[subgraph_nodes, :][:, subgraph_nodes] for adj in A_list]
    labels, enclosing_subgraph_nodes = node_label(incidence_matrix(subgraph),
                                                  max_distance=hop)
```

Read what this does carefully:

1. Take all 109 matrices.
2. Cut the chosen rows and columns out of **each one** (109 slicing operations).
3. **Merge those 109 slices** back into a single matrix.
4. Use the merged result, and throw the 109 slices away.

The 109 individual slices are never used for anything else. Only the merged
result matters. So steps 1–3 are an expensive way to compute something we can
get in one step.

In the analogy: to look at one district, the code photocopied that district
from each of the 109 sheets separately, then stacked the 109 photocopies —
instead of simply looking at that district on the stack already sitting on the
table.

---

### The fix

#### New helper, run once

```python
def build_incidence_cache(A_list):
    A_sum = incidence_matrix(A_list)          # merge the 109 matrices ONCE
    return (A_sum + A_sum.T).tocsr(), A_sum.tocsr()
```

It returns two things:

- **`A_bfs`** — the symmetric version, for finding neighbours. Symmetric means
  "if A connects to B, treat B as connected to A", because for neighbour
  searching, direction does not matter.
- **`A_slice`** — the plain merged version, for cutting out districts.

#### Called once per worker, not once per link

Extraction runs in parallel across CPU cores using `mp.Pool`. Each worker
process starts by running `intialize_worker`, so that is the natural place to
build the cache exactly once:

```python
def intialize_worker(adj_list, params, max_label_value):
    global adj_list_, params_, max_label_value_, incidence_cache_
    adj_list_, params_, max_label_value_ = adj_list, params, max_label_value
    incidence_cache_ = build_incidence_cache(adj_list)   # once per worker
```

On 4 cores that is 4 × 0.76 s ≈ 3 seconds total, instead of 192,830 × 0.76 s.

#### The per-link function now receives it

```python
def subgraph_extraction_labeling(ind, rel, A_list, hop=1, ...,
                                 incidence_cache=None):
    A_incidence, A_slice = (incidence_cache if incidence_cache is not None
                            else build_incidence_cache(A_list))
```

The `else` branch matters: if some other code calls this function without a
cache, it still works exactly as before. Nothing is broken for other callers.

#### Waste #2 becomes a single slice

```python
    labels, enclosing_subgraph_nodes = node_label(
        A_slice[subgraph_nodes, :][:, subgraph_nodes], max_distance=hop)
```

109 slices plus a merge → **one slice**.

---

### Why the output is provably identical

This is the part that matters most. A faster run is worthless if it produces
different subgraphs, because the model would then be trained on different data
and the comparison with the Checkpoint B results would be meaningless.

The fix is safe because of a basic property of addition:

> **Merging first, then cutting, gives the same result as cutting first, then merging.**

Formally, for a set of nodes *S*:

```
(matrix₁ + matrix₂ + … + matrix₁₀₉)[S, S]
    =  matrix₁[S, S] + matrix₂[S, S] + … + matrix₁₀₉[S, S]
```

The left side is the new code. The right side is the old code. They are the
same sum, just added in a different order.

In the analogy: looking at Kathmandu on the full stack of sheets shows exactly
the same roads as photocopying Kathmandu from every sheet and stacking the
photocopies.

**Nothing in the algorithm changed.** Same hop count, same neighbour sampling,
same node labelling, same pruning. Only repeated identical work was removed.

#### How it was verified

1. **300 links, all three splits.** The old code and the new code were run on
   the same 300 links with the random number generator reset to the same seed
   before each call, and the outputs compared exactly — node lists, node labels,
   subgraph size, every returned value.
   **Result: 0 mismatches.**

2. **End-to-end run.** A complete extraction was run with `--hop 4` (never
   `--hop 2` — a partial hop-2 cache would silently poison the real training
   path), writing a real LMDB database. It completed correctly, and the test
   cache was deleted.

3. **Clean-room test.** The Kaggle upload zip was unpacked into an empty
   directory and run from there, to confirm it is self-contained.

---

### The impact

| | Per link | 192,830 links on 4 cores |
|---|---|---|
| Before | 2022 ms | ~27 hours |
| After | 130 ms | **~1.7 hours** (benchmark estimate) |

Allowing for disk writes and slower cloud CPUs, expect **2–3 hours** in
practice.

#### Why this changed the whole plan

Before the fix, extraction needed a big expensive machine:

- 4 cores → ~18–27 h, which exceeded every free tier's time limit
- 32 cores → ~2.25 h, but that meant a paid machine (~5 Lightning credits)

This is why the project was stuck when Lightning AI locked the account on
8 December 2026 and never replied to the support email. The search for an
alternative kept hitting the same wall: every free tier offers only 2–4 cores.

After the fix, **4 cores is enough**, so every free option works:

| Option | Cores | Limit | Verdict |
|---|---|---|---|
| **Kaggle CPU notebook** | 4 | 12 h | ✅ chosen — runs headless, laptop can be off |
| GitHub Codespaces (free) | 4 | 120 core-hours/month | ✅ works, uses ~12 |
| Lightning AI free tier | 4 | 4 h session | ✅ would now fit, if unblocked |

The real lesson: the problem was never that we lacked hardware. It was that the
code did about 15× more work than it needed to.

---

### Where the change lives

| File | Why it needs the fix |
|---|---|
| `knowddi-kg-extractor/data_processor/subgraph_extraction.py` | the extraction tool itself; this is what Kaggle runs |
| `knowddi-kg-builder/pytorch/data_processor/subgraph_extraction.py` | `train.py` silently re-extracts if the cache is missing, so it must be just as fast |
| `MediSafe-Nepal/backend/predictor.py` | already written this way; it is why the web app answers one drug pair in ~0.5 s |

The stale `knowddi_kaggle_upload/` folder was deliberately **not** patched: it
holds the old, wrong data and must never be used again.

---

### One-paragraph summary for the report

Profiling the KnowDDI subgraph extraction showed that
`subgraph_extraction_labeling` reconstructed the merged incidence matrix of the
combined network — 109 per-relation sparse matrices totalling 1.83 million
edges — independently for each of the 192,830 links, and separately sliced all
109 matrices per link where a single slice of the merged matrix suffices. Since
the adjacency structure is constant throughout extraction, both computations
were hoisted out of the per-link path: the merged matrix is now built once per
worker process and passed in, and node labelling slices it directly. Because
summation commutes with sub-matrix selection, the output is mathematically
unchanged; this was confirmed empirically on 300 links spanning all three data
splits with zero mismatches, and by a complete end-to-end extraction run.
Per-link cost fell from 2022 ms to 130 ms (15.6×), reducing a full extraction on
four CPU cores from roughly 27 hours to under 3, which brought the preprocessing
stage within the limits of free compute tiers and removed the project's
dependence on paid cloud machines.

---

## Q2 — How is the data split done, is it random, do train/valid/test all contain NLEM drugs, and what exactly is the input to GNN training?

*Asked 2026-12-17.*

**Short answer.** The split is decided in three text files *before* extraction
ever runs, so the subgraph cache only inherits it. It is not a blind shuffle:
the original DrugBank edges keep the split that shipped with the dataset, and
our 546 Nepal edges were divided 382 / 55 / 109 by a seeded, per-drug
stratified script. Every one of train, valid and test contains NLEM edges —
that is deliberate, and the 109 Nepal edges in the test set are the new
headline result for Checkpoint C. Training reads four things: the subgraph
cache, the three split files, the drug–gene file, and the model code.

### Where the split actually happens

This is the part that is easy to get backwards. The split is **not** made by
the extractor, and **not** made by the trainer.

```
4_split_nepal.py          writes  data/drugbank/train.txt
                                  data/drugbank/valid.txt
                                  data/drugbank/test.txt
        |
        v
extract_only.py           reads each file, and writes that file's subgraphs
                          into its own section of one LMDB database:
                                  train_subgraph
                                  valid_subgraph
                                  test_subgraph
        |
        v
train.py                  opens the three sections as three datasets
```

So the cache is a mirror of the text files. If the text files change, the cache
is wrong until it is rebuilt — this is exactly why the Checkpoint B cache had
to be deleted and re-extracted (see [Q1](#q1--what-are-135023--19279--38528-and-what-did-we-change-to-make-extraction-faster)).

### Is the split random?

Partly, and only in a controlled way. There are two populations of edges and
they were treated differently.

#### 1. The original DrugBank edges — not touched at all

| Split | Original edges |
|---|---|
| train | 134,641 |
| valid | 19,224 |
| test | 38,419 |

These come from `raw_data/Drugbank/`, exactly as the KnowDDI dataset shipped
them. We did not reshuffle them. Keeping the published split is what makes our
overall numbers comparable to the KnowDDI paper's and to our own Checkpoint B
run.

One inherited quirk worth knowing for the report: 114 drug pairs appear in both
the original train and test files. That is the dataset's own doing, not ours,
and none of them are Nepal pairs.

#### 2. Our 546 Nepal edges — split by `4_split_nepal.py`

| Split | Nepal edges |
|---|---|
| train | 382 |
| valid | 55 |
| test | 109 |
| **total** | **546** |

The ratios are 70 / 10 / 20 with `seed = 42`, so the split is reproducible:
running the script twice gives byte-identical files. But four rules constrain
the randomness, and each exists to prevent a specific failure:

1. **Stratified per drug.** Each Nepal drug's own edges are divided 70/10/20,
   rather than drawing 20% from the pooled 546. Without this, a plain shuffle
   could put all of one drug's edges in the test set and that drug would be
   untrained.
2. **Every Nepal drug keeps at least one training edge.** A drug the model has
   never seen in training has an untrained embedding row, so predicting for it
   is meaningless. This rule is what makes the interface honest: any Nepal drug
   the user picks has been learned.
3. **Both directions of a pair stay in the same split.** The graph stores A→B
   and B→A as separate edges. If A→B were in train and B→A in test, the test
   answer would literally be visible in the training data. This is leakage, and
   this rule removes it.
4. **A drug with only one or two edges keeps them in train.** Visible in
   `summary.json`: node 34145 has a single edge and it is in train, node 34143
   has two and both are in train. Testing on a drug's only edge would cost us
   the drug entirely.

The exact per-drug breakdown is recorded in `data/nepal_split/summary.json`.
Only **19 of the 34** appended Nepal drugs have DDI edges at all; the other 15
are in the graph but have no interactions in DrugBank.

### Do train, valid and test all contain NLEM drugs?

Yes, all three, and by two separate routes.

**Route 1 — the 34 newly appended Nepal drugs** (node IDs 34124–34157):

| Split | Nepal edges | Distinct Nepal drugs involved |
|---|---|---|
| train | 382 | 19 |
| valid | 55 | 15 |
| test | 109 | 17 |

The lists are in `data/nepal_split/nepal_train.txt`, `nepal_valid.txt` and
`nepal_test.txt`.

**Route 2 — the 286 NLEM drugs that were already in DrugBank.** These were
never added by us; they were in KnowDDI from the start, so they sit wherever
the dataset's original split put them. They are far more widespread than the
new 34:

| Split | Edges touching an NLEM drug | Share of split | NLEM on both sides |
|---|---|---|---|
| train | 46,156 | 34.2% | 5,025 |
| valid | 6,543 | 33.9% | 767 |
| test | 13,215 | 34.3% | 1,483 |

So about **a third of every split already involves a Nepal essential medicine**.
That is a useful fact for the report: the model is not being asked to
generalise to an unfamiliar class of drug, because NLEM drugs are ordinary,
widely-studied medicines that DrugBank covers well. What was genuinely missing
was the 34 Nepal-specific additions, and those are what the 109 held-out test
edges measure.

### What and where is the input to GNN training?

Four things, all under `knowddi-kg-builder/`:

| Input | Path | Size | What it provides |
|---|---|---|---|
| **Subgraph cache** | `data/drugbank/digraph_hop_2_BKG_file/` | 109 MB | the 192,830 pre-cut 2-hop subgraphs — the main input |
| **Split files** | `data/drugbank/{train,valid,test}.txt` | 2.2 MB | the drug pairs and their correct labels (0–85) |
| **Drug–gene edges** | `data/drugbank/BKG_file.txt` | 23 MB | builds the global graph the subgraphs are cut from |
| **Code** | `pytorch/` | 376 KB | `train.py`, the model, the evaluator |

Two points about this that are easy to miss:

- **The split files are still read during training**, even though the cache
  already holds the labels. `train.py` rebuilds the global graph from them. So
  the cache and the text files must come from the same version of the data —
  mixing a new cache with old text files, or the reverse, produces wrong
  results with no error.
- **The folder name `digraph_hop_2_BKG_file` is load-bearing.** `train.py`
  looks for `digraph_hop_{hop}_{BKG_file_name}`, and if that exact folder is
  missing it silently starts re-extracting from scratch rather than failing.
  Renaming the folder therefore costs hours, not an error message.

For Kaggle these are packed as `../knowddi-nepal-train-input.zip` (7.9 MB —
code, split files, drug–gene file, Nepal lists) plus the cache as its own
dataset, so the 110 MB cache never has to be downloaded and re-uploaded.
