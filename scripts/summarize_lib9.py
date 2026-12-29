"""
Report of the overnight run on the nine source libraries (read-only for the run folders).
Usage , from project root:   uv run python scripts/summarize_lib9.py [--results results]
"""
import os, glob, argparse
import numpy as np, pandas as pd
from summarize_library import paired, GI, PERM, REF


def last(results, kind, tag):
    f = sorted(glob.glob(f"{results}/{kind}/????-??-??T??-??-??_{tag}/results.csv"))
    return pd.read_csv(f[-1]) if f else None


def variety(r):
    """RMSE per test library: average over repeats, then over the training sets of the same kind"""
    r = r.copy()
    r["single"] = r.sources.where(r.k == 1, "")
    m = r.groupby(["target", "featureset", "test_library", "kind", "k", "n_train", "sources"])[["rmse", "r2"]].mean().reset_index()
    core = m[m.kind == "core"]
    a = core.groupby(["target", "featureset", "n_train", "k", "test_library"]).rmse.mean().unstack("k")
    print("\n== fixed size: RMSE by number of source libraries, as a ratio to the average single library (mean over test libraries)")
    ratio = a.div(a[1], axis=0)
    print(ratio.groupby(["target", "featureset", "n_train"]).mean().round(4).to_string())
    top = max(a.columns)
    for n in sorted(core.n_train.unique()):
        for (t, fs), x in ratio.xs(n, level="n_train")[top].groupby(["target", "featureset"]):
            print(f"D1  N={n} {t} {fs}: {top} libraries better than the average single one in {(x < 1).sum()}/{len(x)}, median ratio {x.median():.3f}")
    one = core[core.k == 1]
    best = one.groupby(["target", "featureset", "n_train", "test_library"]).rmse.min()
    b = (a[top] / best)
    print("\n== six libraries against the BEST single library for each test library (best chosen with hindsight; descriptive)")
    print(pd.DataFrame(dict(mean_ratio=b.groupby(["target", "featureset", "n_train"]).mean(),
                            better=(b < 1).groupby(["target", "featureset", "n_train"]).sum())).round(4).to_string())
    big = m[m.kind == "large"]
    ott = big[(big.sources == "Ottawa")]
    if len(ott):
        nmax = ott.n_train.max()
        o = ott[ott.n_train == nmax].set_index(["target", "featureset", "test_library"]).rmse
        print(f"\n== variety against quantity: six libraries (which never include the test library) against {nmax} Ottawa MOFs")
        for n in sorted(core.n_train.unique()):
            q = core[(core.k == top) & (core.n_train == n)].groupby(["target", "featureset", "test_library"]).rmse.mean()
            z = (q / o).dropna()
            for (t, fs), x in z.groupby(["target", "featureset"]):
                print(f"D2  N={n} mixed vs {nmax} Ottawa, {t} {fs}: better in {(x < 1).sum()}/{len(x)}, median ratio {x.median():.3f}")
                if n == core.n_train.max():
                    print("     ", x.droplevel(["target", "featureset"]).round(3).to_dict())
        print("\n-- large sets, mean RMSE and R2 over the test libraries that all of them share")
        shared = big[~big.test_library.isin(["Ottawa", "NW", "linker"])]
        shared = shared.assign(arm=np.where(shared.k == 1, shared.sources, "six libraries"))
        print(shared.groupby(["target", "featureset", "arm", "n_train", "test_library"])[["rmse", "r2"]].mean()
              .groupby(["target", "featureset", "arm", "n_train"]).mean().round(4).to_string())
    if {GI, REF} <= set(m.featureset):
        w = m.pivot_table(index=["target", "kind", "k", "n_train", "test_library", "sources"], columns="featureset", values="rmse")
        g = (1 - w[GI] / w[REF]).groupby(["target", "kind", "k", "n_train", "test_library"]).mean()
        print("\n== D3  RMSE reduction from GI by number of source libraries (mean over test libraries; libraries improved)")
        print(pd.DataFrame(dict(reduction=g.groupby(["target", "kind", "k", "n_train"]).mean(), improved=(g > 0).groupby(["target", "kind", "k", "n_train"]).sum(),
                                of=g.groupby(["target", "kind", "k", "n_train"]).size())).round(4).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    R = ap.parse_args().results
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 500)
    print("################ more data or more variety (HGB)")
    v = last(R, "variety", "hgb_variety_lib9")
    print("NOT FOUND" if v is None else f"rows {len(v)}, repeats {sorted(v.repeat.unique())}")
    if v is not None:
        variety(v)
    print("\n################ feature ladder on nine libraries (HGB): mean R2 and RMSE")
    l, h = last(R, "confirm", "hgb_ladder_lib9"), last(R, "confirm", "hgb_library")
    if l is not None:
        q = pd.concat([x for x in (l, h) if x is not None])
        q = q[q.target.isin(l.target.unique())]
        for m in ("r2", "rmse"):
            print(m); print(q.groupby(["target", "split", "featureset"])[m].mean().groupby(["target", "featureset"]).mean().unstack().round(4).to_string())
        print(q.groupby(["target", "split", "featureset"]).r2.mean().unstack().round(3).to_string())
    for tag, name in (("hgb_press_lib9", "HGB, other pressures"), ("xgb_lib9", "XGBoost"), ("et_lib9", "ExtraTrees"), ("rf_lib9", "Random Forest"),
                      ("mlp_lib9", "MLP with input limits")):
        print(f"\n################ {name}, nine libraries")
        r = last(R, "confirm", tag)
        if r is None:
            print("NOT FOUND"); continue
        print("seeds", sorted(r.seed.unique()), "rows", len(r))
        for base in (PERM, REF):
            s, per = paired(r, base)
            print(s.round(4).to_string(index=False))
            if base == PERM:
                print(per.pivot_table(index="split", columns="target", values="gain").round(4).to_string())
    print("\n################ GNN variants on nine libraries (R2 per seed, then mean)")
    g = [pd.read_csv(f) for p in ("*_library", "*_lib9") for f in sorted(glob.glob(f"{R}/gnn/{p}/results.csv"))]
    if g:
        g = pd.concat(g)
        g = g[g.target.isin(["g09", "g58", "g65"])].drop_duplicates(["featureset", "seed", "split", "target"], keep="last")
        x = g.groupby(["target", "featureset", "split"]).r2.agg(["mean", "std", "min", "count"])
        print(x["mean"].unstack("featureset").round(3).to_string())
        print("mean over libraries"); print(x["mean"].groupby(["target", "featureset"]).mean().unstack().round(4).to_string())
        print("experimental library, every seed"); print(g[g.split == "lolo_experimental"].pivot_table(index=["target", "featureset"], columns="seed", values="r2").round(3).to_string())


if __name__ == "__main__":
    main()
