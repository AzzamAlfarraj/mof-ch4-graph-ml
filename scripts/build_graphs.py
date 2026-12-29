"""
Build the periodic bond graphs of all CIFs (same bond rule as the descriptors) for GNN training.
Parallel, chunked, resumable; finishes by merging all chunks into OUT_DIR/graphs.npz.

Usage , from project root:
  uv run python scripts/build_graphs.py data/raw/kou2026_figshare29937104/cifs data/processed/graphs_v1 --workers 10
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, glob, time, argparse, warnings
from multiprocessing import Pool
import numpy as np
from mofspec.cifio import read_cif
from mofspec.graphs.graph_store import graph_arrays, merge

warnings.filterwarnings("ignore")


def work(path):
    name = os.path.splitext(os.path.basename(path))[0]
    try:
        atoms, _ = read_cif(path)
        if len(atoms) > 1500:
            return None
        return (name,) + graph_arrays(atoms)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cif_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--chunk", type=int, default=5000)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    final = os.path.join(a.out_dir, "graphs.npz")
    if os.path.exists(final):
        print("graphs.npz already exists:", final)
        return
    paths = sorted(glob.glob(os.path.join(a.cif_dir, "*.cif")))
    if a.limit:
        paths = paths[: a.limit]
    print(f"{len(paths)} CIFs, {a.workers} workers", flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        for ci, s in enumerate(range(0, len(paths), a.chunk)):
            out = os.path.join(a.out_dir, f"chunk_{ci:05d}.npz")
            if os.path.exists(out):
                continue
            parts = [p for p in pool.imap(work, paths[s:s + a.chunk], chunksize=16) if p is not None]
            np.savez(out + ".tmp.npz", **merge(parts))
            os.replace(out + ".tmp.npz", out)
            print(f"chunk {ci}: {len(parts)} graphs | {min(s + a.chunk, len(paths))}/{len(paths)} | {time.time()-t0:.0f}s", flush=True)
    merge_chunks(sorted(glob.glob(os.path.join(a.out_dir, "chunk_*.npz"))), final)


def merge_chunks(chunks, final):
    """Concatenate chunk stores with pointer offsets. Each chunk is read ONCE (np.load returns a lazy NpzFile that
    re-reads an array on every access, so arrays are materialized first); memory stays ~ the size of the result."""
    keys = ("names", "z", "src", "dst", "elen")
    acc = {k: [] for k in keys}
    nptr, eptr = [np.zeros(1, dtype=np.int64)], [np.zeros(1, dtype=np.int64)]
    n_off = e_off = 0
    for c in chunks:
        with np.load(c) as g:
            arr = {k: g[k] for k in g.files}
        for k in keys:
            acc[k].append(arr[k])
        nptr.append(arr["node_ptr"][1:] + n_off)
        eptr.append(arr["edge_ptr"][1:] + e_off)
        n_off += int(arr["node_ptr"][-1])
        e_off += int(arr["edge_ptr"][-1])
    st = {k: np.concatenate(v) for k, v in acc.items()}
    st["node_ptr"], st["edge_ptr"] = np.concatenate(nptr), np.concatenate(eptr)
    np.savez(final + ".tmp.npz", **st)
    os.replace(final + ".tmp.npz", final)
    print(f"merged {len(st['names'])} graphs: {len(st['z'])} nodes, {len(st['src'])} directed edges -> {final}")


if __name__ == "__main__":
    main()
