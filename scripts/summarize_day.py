"""
Summary of the round-2 analysis run (read-only).
Usage :   uv run python scripts/summarize_day.py [--results results]
"""
import glob, argparse
import numpy as np, pandas as pd
from scipy.stats import binom

REF, GI, PERM = "G+C+B", "G+C+B+D+ALL+T", "G+C+B+GIperm"


def latest(pat):
    f = [x for x in sorted(glob.glob(pat)) if len(pd.read_csv(x)) > 10]
    return pd.read_csv(f[-1]) if f else None


def table(r, sets, base):
    w = r.groupby(["target", "split_type", "split", "featureset"]).r2.mean().unstack("featureset")
    wr = r.groupby(["target", "split_type", "split", "featureset"]).rmse.mean().unstack("featureset")
    rows = []
    for fs in sets:
        if fs not in w or base not in w:
            continue
        for (tgt, st), x in (w[fs] - w[base]).dropna().groupby(level=["target", "split_type"]):
            if st == "random":
                continue
            k, n = int((x > 0).sum()), len(x)
            rc = (wr[fs] / wr[base] - 1).xs((tgt, st), level=["target", "split_type"])
            rows.append(dict(set=fs, vs=base, target=tgt, split=st, mean=round(x.mean(), 4), median=round(x.median(), 4),
                             improved=f"{k}/{n}", sign_p=round(float(binom.sf(k - 1, n, 0.5)), 4),
                             passes=bool(x.median() >= 0.01 and k >= (n - 1 if n >= 5 else n)),
                             rmse_change=f"{rc.mean():+.1%}"))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    R = ap.parse_args().results
    pd.set_option("display.width", 220)
    a = latest(f"{R}/confirm/*_hgb_extra_day/results.csv")
    if a is not None:
        print("=== step-like summaries and nonlocal sub-blocks (HGB, 5 seeds) ===")
        sets = [GI, "G+C+B+GI-nostep", "G+C+B+GInonlocal", "G+C+B+GInonlocal-nostep", "G+C+B+GInonlocal-noheat",
                "G+C+B+GInonlocal-nocs", "G+C+B+GInonlocal-noquant"]
        print(table(a, sets, PERM).to_string(index=False))
        print(table(a, sets, REF).to_string(index=False))
        print("\n=== RACs as provided vs per atom (HGB, 5 seeds; mean R2) ===")
        q = a[a.featureset.isin(["G+R", "G+Rpa", "G+Rpa+GI", REF, GI])]
        print(q.pivot_table(index=["target", "split_type"], columns="featureset", values="r2", aggfunc="mean").round(3).to_string())
        print(table(a, ["G+Rpa+GI"], "G+Rpa").to_string(index=False))
    b = latest(f"{R}/confirm/*_hgb_ladder_day/results.csv")
    if b is not None:
        print("\n=== geometry vs chemistry ladder on the confirmatory pipeline (HGB, 5 seeds; mean R2 +- SD over seeds) ===")
        per = b.groupby(["target", "split_type", "featureset", "seed"]).r2.mean()
        agg = per.groupby(["target", "split_type", "featureset"]).agg(["mean", "std"])
        cell = (agg["mean"].round(3).astype(str) + " ± " + agg["std"].round(3).astype(str)).unstack("featureset")
        print(cell[[c for c in ("G", "G+C", "G+C+B", "C+B+D+ALL+T", GI) if c in cell]].to_string())
        print("\n-- same ladder, RMSE (mmol/g), mean over seeds")
        print(b.groupby(["target", "split_type", "featureset"]).rmse.mean().unstack("featureset")[
            [c for c in ("G", "G+C", "G+C+B", "C+B+D+ALL+T", GI)]].round(3).to_string())
    c = latest(f"{R}/confirm/*_mlp_perm_day/results.csv")
    if c is not None:
        print("\n=== MLP with input limits: permuted control (3 seeds) ===")
        print(table(c, [GI], PERM).to_string(index=False))
        print(table(c, [PERM], REF).to_string(index=False))


if __name__ == "__main__":
    main()
