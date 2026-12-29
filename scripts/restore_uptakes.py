"""
Add the published uptakes of Kou et al. to the stored predictions (arrays 'y|split|uptake'), as the analysis scripts expect them.
Changes only prediction files of results/confirm that do not hold them yet.

Usage, from the project root:   uv run python scripts/restore_uptakes.py [--tables <folder with the CSV files of Kou et al.>]
"""
import argparse, glob, os
import numpy as np, pandas as pd
from mofspec.experiment import load_tables

ap = argparse.ArgumentParser()
ap.add_argument("--tables", default="data/raw/kou2026_figshare29937104/tables")
ap.add_argument("--results", default="results")
a = ap.parse_args()
d = load_tables(a.tables).drop_duplicates("key").set_index("key")
for run in sorted(glob.glob(f"{a.results}/confirm/*")):
    files = sorted(glob.glob(f"{run}/preds_seed*.npz"))
    if not files:
        continue
    row = d.index.get_indexer(pd.read_csv(f"{run}/keys.csv.gz").key)
    assert (row >= 0).all(), f"{run}: structures that are not in the tables"
    for f in files:
        z = dict(np.load(f))
        new = {"y|" + k[4:]: d[k.split("|")[2]].values[row[z[k]]].astype(np.float32) for k in z if k.startswith("idx|") and "y|" + k[4:] not in z}
        if new:
            np.savez_compressed(f + ".tmp.npz", **z, **new)
            os.replace(f + ".tmp.npz", f)
        print(f"{f}: {len(new)} arrays added", flush=True)
