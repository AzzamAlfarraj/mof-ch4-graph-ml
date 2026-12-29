"""
Extract periodic-graph spectral features (normalized AND combinatorial Bloch Laplacians, plus composition baseline)
for a folder of CIFs. Parallel, chunked, resumable.

Usage , from the project root:
    uv run python scripts/extract_features.py CIF_DIR OUT_DIR [--limit N] [--seed S]
        [--workers W] [--grid G] [--mult M] [--max-atoms A] [--chunk C]
    uv run python scripts/extract_features.py --merge OUT_DIR

Outputs (in OUT_DIR): params.json, names.txt, chunk_*.csv, and after --merge, features.csv.gz.
Re-running the same command resumes: finished chunks are skipped.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one BLAS thread per worker process

import argparse, glob, json, random, time, warnings
from multiprocessing import Pool
import pandas as pd
from mofspec.cifio import read_cif
from mofspec.graphs.periodic_spectral import features, graph_stats, composition_features, bond_type_features, topological_indices

warnings.filterwarnings("ignore")
P = {}


def init(params):
    P.update(params)


def work(path):
    name = os.path.splitext(os.path.basename(path))[0]
    row = {"name": name}
    t0 = time.time()
    try:
        atoms, fb = read_cif(path)
        row["meta_cif_fallback"] = int(fb)
    except Exception as e:
        row["status"] = f"read_error:{type(e).__name__}"
        return row
    row["meta_n_atoms"] = len(atoms)
    if len(atoms) > P["max_atoms"]:
        row["status"] = "skipped_large"
        return row
    try:
        row.update({f"meta_{k}": v for k, v in graph_stats(atoms, P["mult"]).items()})
        if P["only_bonds"]:
            row.update(bond_type_features(atoms, P["mult"]))
            row.update(topological_indices(atoms, P["mult"]))
        else:
            f = features(atoms, grid=(P["grid"],) * 3, mult=P["mult"])
            f.pop("n_atoms_cell")                      # cell-dependent: never a feature
            row.update(f)
        row.update(composition_features(atoms))
        row["status"] = "ok"
    except Exception as e:
        row["status"] = f"graph_error:{type(e).__name__}"
    row["meta_seconds"] = time.time() - t0
    return row


def merge(out):
    parts = sorted(glob.glob(os.path.join(out, "chunk_*.csv")))
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    df.to_csv(os.path.join(out, "features.csv.gz"), index=False)
    print(f"merged {len(parts)} chunks, {len(df)} rows")
    print(df.status.value_counts().to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cif_dir", nargs="?")
    ap.add_argument("out_dir")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--grid", type=int, default=2)
    ap.add_argument("--mult", type=float, default=1.15)
    ap.add_argument("--max-atoms", type=int, default=1500)
    ap.add_argument("--chunk", type=int, default=2000)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--only-bonds", action="store_true", help="bond-type baseline + topological indices only (no eigenvalue work)")
    a = ap.parse_args()
    if a.merge:
        merge(a.out_dir)
        return
    os.makedirs(a.out_dir, exist_ok=True)
    params = dict(grid=a.grid, mult=a.mult, max_atoms=a.max_atoms, only_bonds=a.only_bonds)
    pf = os.path.join(a.out_dir, "params.json")
    if os.path.exists(pf):
        if json.load(open(pf)) != params:
            raise SystemExit("params differ from the existing run in OUT_DIR; use a new OUT_DIR")
    else:
        json.dump(params, open(pf, "w"))
    nf = os.path.join(a.out_dir, "names.txt")
    if os.path.exists(nf):
        paths = open(nf).read().split("\n")
    else:
        paths = sorted(glob.glob(os.path.join(a.cif_dir, "*.cif")))
        if a.limit:
            paths = sorted(random.Random(a.seed).sample(paths, min(a.limit, len(paths))))
        open(nf, "w").write("\n".join(paths))
    print(f"{len(paths)} CIFs, {a.workers} workers, params={params}", flush=True)
    t_all = time.time()
    with Pool(a.workers, initializer=init, initargs=(params,)) as pool:
        for ci, s in enumerate(range(0, len(paths), a.chunk)):
            out = os.path.join(a.out_dir, f"chunk_{ci:05d}.csv")
            if os.path.exists(out):
                continue
            t0 = time.time()
            rows = list(pool.imap(work, paths[s:s + a.chunk], chunksize=8))
            pd.DataFrame(rows).to_csv(out + ".tmp", index=False)
            os.replace(out + ".tmp", out)
            done = min(s + a.chunk, len(paths))
            print(f"chunk {ci}: {len(rows)} rows in {time.time()-t0:.0f}s  | total {done}/{len(paths)}"
                  f"  elapsed {time.time()-t_all:.0f}s", flush=True)
    merge(a.out_dir)


if __name__ == "__main__":
    main()
