"""
Combined model chosen without the test library (exploratory; design fixed in docs/decisions.md, 2026-12-27).

For each of the nine libraries the combination with the highest mean R2 on the OTHER eight libraries (average of 0.9 and 5.8 bar, one
choice for both) is taken and scored on the library left out. Members as in ensemble_test.py: equal weights, seeds 0 and 1 of every model.
Pools: with the GNN (all combinations of the six table models, each alone and with the GNN, and the GNN alone) and without the GNN.
Both pools are used once with real and once with shuffled graph descriptors. Trains nothing.

Usage , from project root:   uv run python scripts/ensemble_nested.py
Writes results/diagnostics/nested_<timestamp>/: REPORT_nested.txt, nested.csv, combinations_by_library.csv
"""
import os, sys, glob, argparse, datetime
from itertools import combinations
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ensemble_test import find, MODELS, REAL, SHUF, T, SEEDS, BAR
from mofspec.experiment import metrics

PRE = "lolo_"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results"); ap.add_argument("--out", default="results/diagnostics")
    a = ap.parse_args()
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 60)
    out = f"{a.out}/nested_{datetime.datetime.now():%Y-%m-%dT%H-%M-%S}"; os.makedirs(out)
    rep = open(f"{out}/REPORT_nested.txt", "w")

    def say(s):
        print(s, flush=True); rep.write(str(s) + "\n"); rep.flush()

    say(f"NESTED CHOICE REPORT  {datetime.datetime.now():%F %T}")
    runs = {m: find(a.results, m, PRE, 9) for m in MODELS}
    assert all(runs.values()), f"missing runs: {runs}"
    keys, idx, Y, P = None, {}, {}, {}
    for m, f in runs.items():
        k = pd.read_csv(f + "/keys.csv.gz").key.values.astype(str)
        keys = k if keys is None else keys
        assert np.array_equal(k, keys)
        for s in SEEDS:
            z = np.load(f"{f}/preds_seed{s}.npz")
            for g in sorted({x.split("|")[1] for x in z.files if x.startswith("p|" + PRE)}):
                for t in T:
                    i = z[f"idx|{g}|{t}"]
                    assert (g, t) not in idx or np.array_equal(i, idx[g, t])
                    idx[g, t], Y[g, t] = i, z[f"y|{g}|{t}"].astype(float)
                    for c, lab in ((REAL, "real"), (SHUF, "shuffled")):
                        P[m, lab, g, t] = P.get((m, lab, g, t), 0) + z[f"p|{g}|{t}|{c}"].astype(float) / len(SEEDS)
    row = pd.Series(np.arange(len(keys)), index=keys)
    for s in range(5):
        f = sorted(glob.glob(f"{a.results}/gnn/????-??-??T??-??-??_gnn3_s{s}"))[-1]
        z = np.load(f + "/preds.npz"); names = [str(x) for x in z["targets"]]
        k = row.reindex(pd.read_csv(f + "/keys.csv.gz").key.astype(str)).values
        assert np.isfinite(k).all()
        for g, t in idx:
            assert np.array_equal(k[z["idx|" + g]].astype(int), idx[g, t])
            p = z["p|" + g][:, names.index(t)].astype(float)
            P["gnn5", g, t] = P.get(("gnn5", g, t), 0) + p / 5
            if s in SEEDS:
                P["gnn2", g, t] = P.get(("gnn2", g, t), 0) + p / len(SEEDS)
    ms, groups = list(runs), sorted({g for g, _ in idx})
    var = {k: v.var() for k, v in Y.items()}
    C = {}
    for lab in ("real", "shuffled"):
        for g, t in idx:
            E = np.stack([P[m, lab, g, t] - Y[g, t] for m in ms] + [P["gnn2", g, t] - Y[g, t]]); C[lab, g, t] = E @ E.T / E.shape[1]
    n = len(ms)
    combos = {}
    for k in range(1, n + 1):
        for sub in combinations(range(n), k):
            nm = "+".join(MODELS[ms[i]] for i in sub)
            combos[nm] = list(sub); combos[nm + "+GNN"] = list(sub) + [n]
    combos["GNN"] = [n]
    rows = [dict(descriptors=lab, model=c, library=g[len(PRE):], target=t, r2=1 - C[lab, g, t][np.ix_(j, j)].mean() / var[g, t])
            for lab in ("real", "shuffled") for c, j in combos.items() for g, t in idx]
    R = pd.DataFrame(rows); R.to_csv(f"{out}/combinations_by_library.csv", index=False)
    say(f"{len(combos)} candidates; {len(groups)} libraries")

    res, picks = [], []
    for pool in ("with GNN", "without GNN"):
        ok = [c for c in combos if pool == "with GNN" or n not in combos[c]]
        for lab in ("real", "shuffled"):
            W = R[(R.descriptors == lab) & R.model.isin(ok)].pivot_table(index="model", columns="library", values="r2")   # mean of both pressures
            for g in groups:
                l = g[len(PRE):]
                c = W.drop(columns=l).mean(axis=1).sort_values(ascending=False, kind="stable").index[0]
                picks.append(dict(pool=pool, descriptors=lab, library=l, chosen=c))
                for t in T:
                    p = np.mean([P["gnn2", g, t] if i == n else P[ms[i], lab, g, t] for i in combos[c]], axis=0)
                    res.append(dict(model=f"chosen, {pool}, {lab}", library=l, target=t, **metrics(Y[g, t], p)))
    for g, t in idx:
        for nm, k in (("GNN, 2 seeds", "gnn2"), ("GNN, 5 seeds", "gnn5")):
            res.append(dict(model=nm, library=g[len(PRE):], target=t, **metrics(Y[g, t], P[k, g, t])))
    r = pd.DataFrame(res); r.to_csv(f"{out}/nested.csv", index=False)
    say("\n== combination chosen for each library, from the other eight")
    say(pd.DataFrame(picks).pivot(index="library", columns=["pool", "descriptors"], values="chosen").to_string())
    for t in T:
        q = r[r.target == t]
        say(f"\n== {BAR[t]}: mean over the nine libraries, each scored with a choice made without it")
        say(q.groupby("model")[["r2", "rmse", "top5_overlap"]].mean().sort_values("r2", ascending=False).round(4).to_string())
        w, e = q.pivot(index="library", columns="model", values="r2"), q.pivot(index="library", columns="model", values="rmse")
        say(w.round(3).to_string())
        for x, y in (("chosen, with GNN, real", "GNN, 5 seeds"), ("chosen, with GNN, real", "GNN, 2 seeds"), ("chosen, with GNN, real", "chosen, with GNN, shuffled"),
                     ("chosen, without GNN, real", "GNN, 5 seeds"), ("chosen, without GNN, real", "chosen, without GNN, shuffled")):
            d = w[x] - w[y]
            say(f"{x}  minus  {y}: mean {d.mean():+.4f}, median {d.median():+.4f}, higher in {(d > 0).sum()}/{len(d)}, RMSE {100 * (e[x] / e[y] - 1).mean():+.1f} %")
    d = [(lambda w: (w["chosen, with GNN, real"] - w["GNN, 5 seeds"]).mean())(r[r.target == t].pivot(index="library", columns="model", values="r2")) for t in T]
    say(f"\nFixed reading: 'more accurate on average than the GNN alone' needs a mean difference to the five-seed GNN >= 0.01 at both pressures: {'MET' if min(d) >= 0.01 else 'not met'}")
    rep.close(); print("results:", out)


if __name__ == "__main__":
    main()
