"""
Round-2 quick analyses (read-only; minutes):
 1. combined seed + MOF bootstrap of the primary comparison (GI minus permuted GI), per held-out family and topology,
    from the saved predictions; point value = mean over seeds of per-seed dR2 (same estimator as the interval)
 2. production-grid deviations (cell vs 2x1x1 supercell, 2x2x2 grid on both) broken down by summary type (30 MOFs)
 3. RAC coverage per family (rows with any missing RAC value)
 4. trace the moment-identity deviations to self-loops (atom bonded to its own translate) or other causes
 5. fraction of bipartite bond graphs (max eigenvalue of S equal to 2)
 6. long-training learning curve per split (figure; means only up to 100 passes)
Usage , from project root:   uv run python scripts/day_checks.py --workers 4
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import re, glob, argparse, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd
from sklearn.metrics import r2_score
from mofspec.cifio import read_cif
from mofspec.graphs.periodic_spectral import features
from mofspec.splits import family, canonical_name

warnings.filterwarnings("ignore")
RAW = "data/raw/kou2026_figshare29937104"
GI, PERM = "G+C+B+D+ALL+T", "G+C+B+GIperm"


def summary_type(k):
    b = re.sub(r"^(c_|we_|wd_|lj_)", "", k)
    if k.startswith(("deg_", "frac_deg")):
        return "degree"
    if re.match(r"moment\d|std$", b):
        return "moments/std"
    if b.startswith("heat_t"):
        return "heat traces"
    if re.match(r"q\d+$", b):
        return "quantiles"
    if b == "max_eig":
        return "max eigenvalue"
    if b.startswith("frac_low"):
        return "frac below 0.1"
    return "other"


def grid_one(path):
    a, _ = read_cif(path)
    if len(a) > 220:
        return None
    p1, p2 = features(a, grid=(2, 2, 2)), features(a.repeat((2, 1, 1)), grid=(2, 2, 2))
    return {k: abs(p1[k] - p2[k]) / max(1e-12, abs(p1[k]) + abs(p2[k])) * 2 for k in p1
            if k != "n_atoms_cell" and not k.startswith(("leg_", "meta_"))}


def bootstrap(run, B=1000, seed=0):
    files = sorted(glob.glob(f"{run}/preds_seed*.npz"))
    Z = [np.load(f) for f in files]
    rng, rows = np.random.default_rng(seed), []
    keys = sorted({k.split("|", 1)[1] for k in Z[0].files if k.startswith("y|")})
    for key in keys:
        split, tgt = key.split("|")
        if split.startswith("random"):
            continue
        y = Z[0][f"y|{key}"]
        pa = np.stack([z[f"p|{key}|{GI}"] for z in Z])
        pb = np.stack([z[f"p|{key}|{PERM}"] for z in Z])
        point = np.mean([r2_score(y, pa[s]) - r2_score(y, pb[s]) for s in range(len(Z))])
        bs = []
        for _ in range(B):
            i = rng.integers(0, len(y), len(y))
            ss = rng.integers(0, len(Z), len(Z))
            bs.append(np.mean([r2_score(y[i], pa[s, i]) - r2_score(y[i], pb[s, i]) for s in ss]))
        rows.append(dict(target=tgt, split=split, n_test=len(y), n_seeds=len(Z), delta=round(point, 4),
                         ci_low=round(np.quantile(bs, 0.025), 4), ci_high=round(np.quantile(bs, 0.975), 4)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--spec", default="data/interim/features_v4/features.csv.gz")
    ap.add_argument("--bonds", default="data/interim/features_bonds_v2/features.csv.gz")
    ap.add_argument("--graphs", default="data/processed/graphs_v1/graphs.npz")
    ap.add_argument("--out", default="results/paper_v3")
    ap.add_argument("--B", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    print("=== 1. combined seed + MOF bootstrap (HGB, G14; GI minus permuted GI) ===")
    runs = [r for r in sorted(glob.glob("results/confirm/*_hgb_g14_conf")) if glob.glob(f"{r}/preds_seed*.npz")]
    if runs:
        bt = bootstrap(runs[-1], B=a.B)
        bt.to_csv(os.path.join(a.out, "bootstrap_combined.csv"), index=False)
        print(bt.to_string(index=False))
    else:
        print("no saved predictions found")

    print("\n=== 2. production-grid deviations by summary type (cell vs 2x1x1 supercell, 2x2x2 grid) ===")
    cifs = sorted(glob.glob(f"{RAW}/cifs/*.cif"))
    rng = np.random.default_rng(0)
    with Pool(a.workers) as pool:
        res = [r for r in pool.map(grid_one, list(rng.choice(cifs, min(90, len(cifs)), replace=False))) if r is not None][:30]
    df = pd.DataFrame(res)
    long = df.melt(var_name="feature", value_name="rel").assign(type=lambda x: x.feature.map(summary_type))
    tab = long.groupby("type").rel.agg(median="median", p90=lambda v: v.quantile(0.9), max="max")
    tab.to_csv(os.path.join(a.out, "grid_deviation_by_type.csv"))
    print(f"MOFs: {len(df)}"); print(tab.to_string(float_format=lambda v: f"{v:.2e}"))

    print("\n=== 3. RAC coverage per family ===")
    rc = glob.glob(f"{RAW}/tables/*hemical*escriptor*.csv")
    if rc:
        r = pd.read_csv(rc[0], encoding="utf-8-sig")
        r["fam"] = r.iloc[:, 0].map(family)
        miss = r.iloc[:, 1:-1].isna().any(axis=1)
        print(pd.DataFrame({"MOFs": r.groupby("fam").size(), "rows with any missing RAC": miss.groupby(r.fam).sum()}).to_string())

    print("\n=== 4. moment-identity deviations ===")
    sp = pd.read_csv(a.spec)
    sp = sp[sp.status == "ok"]
    bo = pd.read_csv(a.bonds, usecols=lambda c: c in ("name", "status", "ti_M1", "ti_randic_m1"))
    m = sp.merge(bo[bo.status == "ok"].drop(columns="status"), on="name")
    m["dev"] = np.abs(m.c_moment2 - m.deg_mean - m.ti_M1)
    bad = m[m.dev > 1e-6]
    st = np.load(a.graphs)
    idx = {canonical_name(str(n)): k for k, n in enumerate(st["names"])}
    src, dst, ep = st["src"], st["dst"], st["edge_ptr"]
    rows = []
    for _, x in bad.iterrows():
        k = idx.get(canonical_name(x["name"]))
        loops = int((src[ep[k]:ep[k + 1]] == dst[ep[k]:ep[k + 1]]).sum()) if k is not None else -1
        rows.append(dict(name=x["name"], deviation=round(x.dev, 5), self_loop_edges=loops, n_atoms=int(x.meta_n_atoms)))
    print(f"{len(bad)} MOFs with deviation > 1e-6")
    if rows:
        print(pd.DataFrame(rows).sort_values("deviation", ascending=False).to_string(index=False))

    print("\n=== 5. bipartite bond graphs (max eigenvalue of S = 2) ===")
    bip = (sp["max_eig"] > 2 - 1e-9)
    print(f"bipartite: {bip.mean():.3f} of {len(sp)} MOFs")

    print("\n=== 6. long-training learning curve per split ===")
    cf = sorted(glob.glob("results/gnn/*_gnn_clip_long300_s0_v2/learning_curve.csv"))
    if cf:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        C = pd.read_csv(cf[-1])
        fig, axes = plt.subplots(1, 2, figsize=(7, 2.6), sharey=True)
        for ax, tgt in zip(axes, ("g09", "g58")):
            for s, q in C[(C.target == tgt) & (C.split.str.startswith("lofo"))].groupby("split"):
                ax.plot(q.epoch, q.r2, marker=".", lw=1, label=s.replace("lofo_", ""))
            ax.axvline(30, color="0.5", ls="--", lw=0.8)
            ax.set_title(f"{tgt}: held-out families (test R2 per split)")
            ax.set_xlabel("training passes")
            ax.set_ylim(-0.5, 1)
        axes[0].set_ylabel("test R2 (diagnostic only)")
        axes[1].legend(frameon=False, fontsize=6)
        fig.savefig(os.path.join(a.out, "si_learning_curve_per_split.png"), dpi=300, bbox_inches="tight")
        mean100 = C[C.epoch <= 100].groupby(["target", "split_type", "epoch"]).r2.mean().unstack("split_type")
        print(mean100[mean100.index.get_level_values(0).isin(["g09", "g58"])].round(3).to_string())


if __name__ == "__main__":
    main()
