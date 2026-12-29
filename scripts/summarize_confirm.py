"""
Summary of the confirmatory run. Primary hypotheses (docs/decisions.md, 2026-10-12):
  H1/H2: with HGB on held-out families at 0.9 / 5.8 bar, G+C+B+GI beats G+C+B+GIperm (jointly row-permuted GI).
Each comparison is paired per held-out group and averaged over seeds; reported: mean, median, k/n, one-sided exact
sign-test p, Holm-adjusted p for H1/H2, the pass/fail rule at thresholds 0.005/0.01/0.02, seed spread, and
paired-bootstrap 95% intervals per group (test MOFs resampled; predictions averaged over seeds).
Usage :   uv run python scripts/summarize_confirm.py [--results results] [--suffix conf]
"""
import glob, argparse
import numpy as np, pandas as pd
from scipy.stats import binom
from sklearn.metrics import r2_score

REF, GI, PERM = "G+C+B", "G+C+B+D+ALL+T", "G+C+B+GIperm"
SPL = ["random", "leave_family_out", "leave_topology_out"]


def sign_p(k, n):
    return float(binom.sf(k - 1, n, 0.5)) if n else np.nan


def paired(r, a, b):
    w = r.groupby(["target", "split_type", "split", "featureset"]).r2.mean().unstack("featureset")
    if a not in w or b not in w:
        return None
    return (w[a] - w[b]).dropna()


def describe(dl, label):
    rows = []
    for (tgt, st), x in dl.groupby(level=["target", "split_type"]):
        k, n = int((x > 0).sum()), len(x)
        rows.append(dict(comparison=label, target=tgt, split_type=st, mean=round(x.mean(), 4), median=round(x.median(), 4),
                         improved=f"{k}/{n}", sign_p=round(sign_p(k, n), 4),
                         **{f"pass@{t}": bool(x.median() >= t and k >= (n - 1 if n >= 5 else n)) for t in (0.005, 0.01, 0.02)}))
    return rows


def bootstrap(run_dir, tgt, B=500, seed=0):
    files = sorted(glob.glob(f"{run_dir}/preds_seed*.npz"))
    if not files:
        return []
    Z = [np.load(f) for f in files]
    splits = sorted({k.split("|")[1] for k in Z[0].files if k.startswith("y|") and k.endswith(f"|{tgt}")})
    rng, out = np.random.default_rng(seed), []
    for s in splits:
        if not s.startswith("lofo"):
            continue
        y = Z[0][f"y|{s}|{tgt}"]
        pa = np.mean([z[f"p|{s}|{tgt}|{GI}"] for z in Z if f"p|{s}|{tgt}|{GI}" in z], 0)
        pb = np.mean([z[f"p|{s}|{tgt}|{PERM}"] for z in Z if f"p|{s}|{tgt}|{PERM}" in z], 0)
        n, bs = len(y), []
        for _ in range(B):
            i = rng.integers(0, n, n)
            bs.append(r2_score(y[i], pa[i]) - r2_score(y[i], pb[i]))
        out.append(dict(target=tgt, split=s, delta=round(r2_score(y, pa) - r2_score(y, pb), 4),
                        ci_low=round(np.quantile(bs, 0.025), 4), ci_high=round(np.quantile(bs, 0.975), 4)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--suffix", default="conf")
    a = ap.parse_args()
    dirs = sorted(glob.glob(f"{a.results}/confirm/*_{a.suffix}*"))
    if not dirs:
        print("no confirmatory results found"); return
    R = pd.concat([pd.read_csv(f"{d}/results.csv").assign(run=d) for d in dirs if glob.glob(f"{d}/results.csv")])
    sizes = R.groupby("run").size()
    R = R[R.run.isin(sizes[sizes > 10].index)]          # drop partial runs (the failed first launch)
    print("runs:", {d.split("/")[-1]: int((R.run == d).sum()) for d in dirs})
    rows = []
    for (model, gs), r in R.groupby(["model", "geomset"]):
        tag = f"{model}/{gs}"
        for a_, b_, lab in ((GI, PERM, "GI vs permuted GI"), (GI, REF, "GI vs G+C+B"), (PERM, REF, "permuted GI vs G+C+B"),
                            ("G+C+B+D", REF, "D only vs G+C+B"), ("G+C+GI", "G+C", "GI vs G+C (no B)"),
                            ("G+C+B", "G+C", "B vs G+C"), ("G+C+B+GI-noLJ", REF, "GI without LJ vs G+C+B"),
                            ("G+C+B+GIlocal", REF, "local GI vs G+C+B"), ("G+C+B+GInonlocal", REF, "nonlocal GI vs G+C+B"),
                            ("G+R+GI", "G+R", "GI vs RAC baseline (G+R)"), ("G+C+B+R", REF, "RAC vs G+C+B")):
            dl = paired(r, a_, b_)
            if dl is not None and len(dl):
                rows += [dict(model_geom=tag, **x) for x in describe(dl, lab)]
    T = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print("\n=== PRIMARY HYPOTHESES (HGB, G14, family holdout; GI vs permuted GI) ===")
    P = T[(T.model_geom == "hgb/all") & (T.comparison == "GI vs permuted GI") & (T.split_type == "leave_family_out")
          & T.target.isin(["g09", "g58"])].copy()
    if len(P):
        ps = P.sign_p.values
        order = np.argsort(ps)
        holm = np.empty_like(ps)
        for rank, i in enumerate(order):
            holm[i] = min(1.0, max(ps[order[:rank + 1]] * (len(ps) - np.arange(rank + 1))))
        P["holm_p"] = np.round(holm, 4)
        print(P.to_string(index=False))
    print("\n=== all paired comparisons (mean over seeds per group) ===")
    print(T.to_string(index=False))
    print("\n=== 2x2 design: mean R2 (HGB, G14, seed-averaged) ===")
    h = R[(R.model == "hgb") & (R.geomset == "all")]
    print(h[h.featureset.isin(["G+C", "G+C+B", "G+C+GI", GI])].pivot_table(
        index=["target", "split_type"], columns="featureset", values="r2", aggfunc="mean").round(3).to_string())
    print("\n=== seed spread: SD across seeds of the split-type mean R2 ===")
    sp = R.groupby(["model", "geomset", "target", "split_type", "featureset", "seed"]).r2.mean().groupby(
        ["model", "geomset", "target", "split_type", "featureset"]).std().unstack("featureset")
    print(sp[[c for c in (REF, GI, PERM) if c in sp]].round(4).to_string())
    print("\n=== paired bootstrap 95% intervals per held-out family (HGB, G14; GI vs permuted GI) ===")
    hd = [d for d in dirs if "hgb_g14" in d]
    for tgt in ("g09", "g58"):
        for d in hd:
            for x in bootstrap(d, tgt):
                print(x)
    print("\n=== GNN: element classes vs 120 elements (input limits, seeds) ===")
    for pat, lab in (("*_gnn_clip_s*_v2", "elements"), ("*_gnn_eclass_clip_s*_v2", "element classes")):
        fs = sorted(glob.glob(f"{a.results}/gnn/{pat}/results.csv"))
        if fs:
            g = pd.concat([pd.read_csv(f) for f in fs])
            g = g[g.target.isin(["g001", "g09", "g58", "g65"])]
            print(f"-- {lab} ({len(fs)} runs)")
            print(g.groupby(["target", "split_type"]).r2.mean().unstack().round(3).to_string())


if __name__ == "__main__":
    main()
