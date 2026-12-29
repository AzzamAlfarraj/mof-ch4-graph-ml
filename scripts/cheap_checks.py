"""
Verification checks for the paper (read-only; prints a report):
 1. moment-index identities on every MOF            5. k-grid (2^3 vs 3^3) and bond tolerance (1.15 vs 1.25), all features
 2. cell independence on real MOFs (supercells)     6. volumetric decomposition corr(log rho, log g) per pressure
 3. bond-assignment margin delta                    7. Ottawa names without a parsed topology
 4. legacy lambda_2 vs cell size                    8. elements that occur only in the 'other' family

Usage , from project root:
  uv run python scripts/cheap_checks.py --workers 4
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"          # one thread per worker process (the workers run in parallel)
import re, glob, argparse, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from ase.neighborlist import neighbor_list, natural_cutoffs
from ase.data import covalent_radii, chemical_symbols
from mofspec.cifio import read_cif
from mofspec.graphs.periodic_spectral import features
from mofspec.splits import family, topology, canonical_name
from mofspec.experiment import load_tables

warnings.filterwarnings("ignore")
RAW = "data/raw/kou2026_figshare29937104"


def intensive(f):
    return {k: v for k, v in f.items() if k != "n_atoms_cell" and not k.startswith(("leg_", "meta_"))}


def group(k):
    for p, g in (("c_", "comb"), ("we_", "bond-length"), ("wd_", "decay"), ("lj_", "LJ")):
        if k.startswith(p):
            return g
    return "degree" if k.startswith(("deg_", "frac_deg")) else "normalized"


def rel(a, b):
    return abs(a - b) / max(1e-12, abs(a) + abs(b)) * 2


def inv_one(path):
    a, _ = read_cif(path)
    if len(a) > 220:
        return None
    s = a.repeat((2, 1, 1))
    f1, f2 = features(a, grid=(4, 4, 4)), features(s, grid=(2, 4, 4))       # folded grids: exact in theory
    p1, p2 = features(a, grid=(2, 2, 2)), features(s, grid=(2, 2, 2))       # production grid on both cells
    i1, i2, j1, j2 = intensive(f1), intensive(f2), intensive(p1), intensive(p2)
    out = {"folded:" + k: rel(i1[k], i2[k]) for k in i1}
    out.update({"production:" + k: rel(j1[k], j2[k]) for k in j1})
    out.update({"legacy:" + k: abs(f1[k] - f2[k]) for k in f1 if k.startswith("leg_")})
    return out


def margin_one(path):
    a, _ = read_cif(path)
    i, j, d = neighbor_list("ijd", a, natural_cutoffs(a, mult=1.5))
    z = a.numbers
    ratio = d / (covalent_radii[z[i]] + covalent_radii[z[j]])
    keep = ~((z[i] == 1) & (z[j] == 1))
    return float(np.min(np.abs(ratio[keep] - 1.15))) if keep.any() else np.nan


def gridtol_one(path):
    a, _ = read_cif(path)
    if len(a) > 400:
        return None
    b = intensive(features(a, grid=(2, 2, 2), mult=1.15))
    g3 = intensive(features(a, grid=(3, 3, 3), mult=1.15))
    t125 = intensive(features(a, grid=(2, 2, 2), mult=1.25))
    out = {"grid:" + k: rel(b[k], g3[k]) for k in b}
    out.update({"tol:" + k: rel(b[k], t125[k]) for k in b})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--spec", default="data/interim/features_v4/features.csv.gz")
    ap.add_argument("--bonds", default="data/interim/features_bonds_v2/features.csv.gz")
    ap.add_argument("--graphs", default="data/processed/graphs_v1/graphs.npz")
    ap.add_argument("--n-inv", type=int, default=30)
    ap.add_argument("--n-margin", type=int, default=5000)
    ap.add_argument("--n-grid", type=int, default=200)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    cifs = sorted(glob.glob(f"{RAW}/cifs/*.cif"))

    print("=== 1. moment-index identities on every MOF ===")
    sp = pd.read_csv(a.spec)
    sp = sp[sp.status == "ok"]
    bo = pd.read_csv(a.bonds, usecols=lambda c: c in ("name", "status", "ti_M1", "ti_randic_m1"))
    m = sp.merge(bo[bo.status == "ok"].drop(columns="status"), on="name")
    for lab, lhs, rhs in (("<lambda>_Sc = mean degree", m.c_moment1, m.deg_mean),
                          ("<lambda^2>_Sc - mean degree = M1/N", m.c_moment2 - m.deg_mean, m.ti_M1),
                          ("<lambda^2>_S = 1 + 2 R_-1/N", m.moment2, 1 + 2 * m.ti_randic_m1)):
        e = np.abs(lhs - rhs)
        print(f"{lab:40s} n={len(e)}  median |diff| {e.median():.2e}  99th {e.quantile(.99):.2e}  "
              f"max {e.max():.2e}  share > 1e-6: {(e > 1e-6).mean():.4f}")

    print("\n=== 2. cell independence on real MOFs (cell vs 2x1x1 supercell) ===")
    sample = list(rng.choice(cifs, 3 * a.n_inv, replace=False))
    with Pool(a.workers) as pool:
        res = [r for r in pool.map(inv_one, sample) if r is not None][: a.n_inv]
    df = pd.DataFrame(res)
    print(f"MOFs tested: {len(df)}")
    for kind in ("folded", "production"):
        cols = [c for c in df if c.startswith(kind + ":")]
        g = pd.Series({c: df[c].max() for c in cols}).groupby(lambda c: group(c.split(":", 1)[1]))
        print(f"{kind:10s} grids: max relative difference by operator group:", g.max().map("{:.1e}".format).to_dict())
    lg = [c for c in df if c.startswith("legacy:")]
    print("legacy Gamma-point features, max absolute change:", df[lg].max().round(3).to_dict())

    print("\n=== 3. bond-assignment margin delta = min |d/(r_i+r_j) - 1.15| ===")
    sample = list(rng.choice(cifs, a.n_margin, replace=False))
    with Pool(a.workers) as pool:
        dl = np.array(pool.map(margin_one, sample, chunksize=20), dtype=float)
    q = np.nanquantile(dl, [0.01, 0.1, 0.5, 0.9])
    print(f"n={np.isfinite(dl).sum()}  quantiles 1/10/50/90%: {np.round(q, 4).tolist()}  "
          f"share delta<0.01: {(dl < 0.01).mean():.3f}  <0.05: {(dl < 0.05).mean():.3f}")

    print("\n=== 4. legacy lambda_2 vs cell size ===")
    x = sp.dropna(subset=["leg_c_2nd_smallest", "meta_n_atoms"])
    rho = spearmanr(x.leg_c_2nd_smallest, x.meta_n_atoms ** (-2 / 3)).correlation
    print(f"Spearman(leg_c_2nd_smallest, n_atoms^(-2/3)) = {rho:.3f}  (n={len(x)})")

    print("\n=== 5. k-grid (2^3 vs 3^3) and bond tolerance (1.15 vs 1.25), all intensive features ===")
    sample = list(rng.choice(cifs, 2 * a.n_grid, replace=False))
    with Pool(a.workers) as pool:
        res = [r for r in pool.map(gridtol_one, sample) if r is not None][: a.n_grid]
    df = pd.DataFrame(res)
    print(f"MOFs tested: {len(df)}")
    for kind in ("grid", "tol"):
        cols = [c for c in df if c.startswith(kind + ":")]
        med = df[cols].median()
        p90 = df[cols].quantile(0.9)
        worst = p90.sort_values(ascending=False).head(6)
        print(f"{kind}: median relative change over features {med.median():.2e}; 90th pct over MOFs, worst features:",
              {k.split(':', 1)[1]: f"{v:.2e}" for k, v in worst.items()})

    print("\n=== 6. volumetric decomposition ===")
    lab = load_tables(f"{RAW}/tables")
    for t in ("g001", "g09", "g44", "g58", "g9", "g65"):
        ok = (lab[t] > 0) & (lab.Density > 0)
        c = np.corrcoef(np.log(lab.Density[ok]), np.log(lab[t][ok]))[0, 1]
        print(f"{t}: corr(log density, log uptake) = {c:+.3f}")

    print("\n=== 7. Ottawa names without a parsed topology ===")
    names = lab.name
    ott = names[names.map(family) == "Ottawa"]
    empty = ott[ott.map(topology) == ""]
    tok = empty.map(lambda n: re.sub(r"\.sym.*$", "", n).split("_")[-1]).value_counts()
    print(f"{len(empty)} of {len(ott)} Ottawa names; last-token counts: {tok.head(12).to_dict()}")

    print("\n=== 8. elements present only in the 'other' family ===")
    st = np.load(a.graphs)
    lab_fam = {canonical_name(n): family(n) for n in names}
    fam = np.array([lab_fam.get(canonical_name(str(n)), "?") for n in st["names"]])
    z, ptr = st["z"], st["node_ptr"]
    elems = [set(np.unique(z[ptr[k]:ptr[k + 1]]).tolist()) for k in range(len(fam))]
    other = set().union(*[e for e, f in zip(elems, fam) if f == "other"])
    rest = set().union(*[e for e, f in zip(elems, fam) if f not in ("other", "?")])
    only = sorted(other - rest)
    n_aff = sum(1 for e, f in zip(elems, fam) if f == "other" and e & set(only))
    print(f"elements only in 'other': {[chemical_symbols[x] for x in only]}; "
          f"'other' MOFs containing them: {n_aff} of {int((fam == 'other').sum())}")


if __name__ == "__main__":
    main()
