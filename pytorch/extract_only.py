"""
extract_only.py — build the subgraph cache WITHOUT installing torch or dgl.

Subgraph extraction is pure graph preprocessing (BFS over sparse adjacency
matrices), not machine learning. It needs only numpy / scipy / lmdb / networkx /
tqdm. This script runs just that step, so you can build the cache on a cheap
CPU-only machine and then do the actual GPU training elsewhere.

Run it from inside the `pytorch/` directory (paths in the extraction code are
relative to it):

    cd pytorch
    pip install numpy scipy lmdb networkx tqdm
    python extract_only.py --hop 2 --max_nodes_per_hop 50

The cache is written to:
    data/<dataset>/digraph_hop_<hop>_<BKG_file_name>/

Afterwards, zip that folder and reuse it on your GPU machine — training will
find it and skip extraction entirely.
"""

import os
import sys
import time
import logging
import argparse

# make `from utils...` / `from data_processor...` resolve when run from pytorch/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_processor.subgraph_extraction import generate_subgraph_datasets


class Params:
    """Plain attribute bag — the extraction code expects params.<attr>."""
    pass


def main():
    ap = argparse.ArgumentParser(description="Build the KnowDDI subgraph cache (CPU only).")
    ap.add_argument("--dataset", type=str, default="drugbank")
    ap.add_argument("--BKG_file_name", type=str, default="BKG_file")
    ap.add_argument("--train_file", type=str, default="train")
    ap.add_argument("--valid_file", type=str, default="valid")
    ap.add_argument("--test_file", type=str, default="test")
    ap.add_argument("--hop", type=int, default=2,
                    help="enclosing subgraph hop count (must match training)")
    ap.add_argument("--max_links", type=int, default=250000,
                    help="cap on interactions per split; default keeps ALL of them")
    ap.add_argument("--max_nodes_per_hop", type=int, default=50,
                    help="neighbours sampled per hop; lower = faster, keeps all interactions")
    ap.add_argument("--enclosing_subgraph", type=bool, default=True)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")

    # the extraction code builds paths relative to the pytorch/ directory
    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(here)

    p = Params()
    p.dataset = args.dataset
    p.BKG_file_name = args.BKG_file_name
    p.hop = args.hop
    p.max_links = args.max_links
    p.max_nodes_per_hop = args.max_nodes_per_hop
    p.enclosing_subgraph = args.enclosing_subgraph
    p.main_dir = here

    # Find the data folder in either layout: ./data/<dataset> (standalone
    # extractor repo) or ../data/<dataset> (inside the full repo's pytorch/).
    data_dir = None
    for candidate in (os.path.join(here, 'data', p.dataset),
                      os.path.join(here, '..', 'data', p.dataset)):
        if os.path.isdir(candidate):
            data_dir = os.path.normpath(candidate)
            break
    if data_dir is None:
        sys.exit(f"Could not find a 'data/{p.dataset}' folder next to or above {here}")

    p.file_paths = {
        'train': os.path.join(data_dir, f'{args.train_file}.txt'),
        'valid': os.path.join(data_dir, f'{args.valid_file}.txt'),
        'test':  os.path.join(data_dir, f'{args.test_file}.txt'),
    }
    p.BKG_path = os.path.join(data_dir, f'{p.BKG_file_name}.txt')
    p.db_path = os.path.join(data_dir, f'digraph_hop_{p.hop}_{p.BKG_file_name}')

    for name, path in list(p.file_paths.items()) + [('BKG', p.BKG_path)]:
        if not os.path.exists(path):
            sys.exit(f"Missing {name} file: {path}")

    print("=" * 62)
    print("  Subgraph extraction (CPU only — no torch/dgl needed)")
    print("=" * 62)
    print(f"  dataset            : {p.dataset}")
    print(f"  hop                : {p.hop}")
    print(f"  max_nodes_per_hop  : {p.max_nodes_per_hop}")
    print(f"  max_links          : {p.max_links}  (all interactions kept)")
    print(f"  cache output       : {os.path.normpath(p.db_path)}")
    print("=" * 62)

    if os.path.isdir(p.db_path):
        print("\nNOTE: cache directory already exists — delete it to re-extract:")
        print(f"      rm -rf {os.path.normpath(p.db_path)}\n")

    t0 = time.time()
    generate_subgraph_datasets(p)
    mins = (time.time() - t0) / 60

    print("\n" + "=" * 62)
    print(f"  DONE in {mins:.1f} min")
    print(f"  Cache: {os.path.normpath(p.db_path)}")
    print("=" * 62)
    print("\nNext: zip the cache folder and copy it to your GPU machine, e.g.")
    print(f"  zip -r subgraph_cache.zip {os.path.normpath(p.db_path)}")


if __name__ == "__main__":
    main()
