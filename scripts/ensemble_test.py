"""
Do the graph descriptors still help when models are combined? (exploratory; design fixed in docs/decisions.md, 2026-12-27)

Trains nothing; reads saved predictions. An ensemble is the equal-weight mean of the predictions of its models; each model enters as the
mean of seeds 0 and 1. The same ensemble is formed twice: all table models with real descriptors, and all with shuffled descriptors.
1  Main test: all six table models; and all six plus the GNN (0.9, 5.8, 65 bar version).
2  All 63 combinations of the six table models, each without and with the GNN: only the spread of the gain is read, no best one is chosen.
Exact and fast: with errors e_m of the models, the squared error of a mean with weights w is w' C w, C = matrix of mean products e_m e_n.

Usage , from project root:   uv run python scripts/ensemble_test.py
Writes results/diagnostics/ensemble_<timestamp>/: REPORT_ensemble.txt, *.csv
"""
import os, glob, json, argparse, datetime
from itertools import combinations
import numpy as np, pandas as pd
from mofspec.experiment import metrics

REAL, SHUF = "G+C+B+D+ALL+T", "G+C+B+GIperm"
MODELS = {"hgb": "HGB", "lgbm": "LightGBM", "xgb": "XGBoost", "mlp": "MLP", "rf": "RF", "et": "ExtraTrees"}
T, SEEDS = ("g09", "g58"), (0, 1)
BAR = {"g09": "0.9 bar", "g58": "5.8 bar"}


def find(root, model, pre, n_groups):
    """newest complete run of a model with the paper's settings that saved real and shuffled predictions for all held-out groups"""
    for f in sorted(glob.glob(f"{root}/confirm/????-??-??T??-??-??_*"), key=os.path.basename, reverse=True):
        try:
            a = json.load(open(f + "/config.json")); a = a.get("args", a)
        except (OSError, ValueError):
            continue
        if a.get("model") != model or a.get("geomset", "all") != "all" or a.get("quick") or a.get("no_clip") or a.get("drop_key_prefix") \
                or a.get("mlp_epochs", 60) != 60 or not os.path.exists(f + "/keys.csv.gz"):
            continue
        ok = True
        for s in SEEDS:
            p = f"{f}/preds_seed{s}.npz"
            if not os.path.exists(p):
                ok = False; break
            n = set(np.load(p).files)
            g = {x.split("|")[1] for x in n if x.startswith("p|" + pre)}
            if len(g) != n_groups or not all(f"p|{x}|{t}|{c}" in n for x in g for t in T for c in (REAL, SHUF)):
                ok = False; break
        if ok:
            return f
    return None


def run(root, pre, n_groups, need, out, say, gnn):
    kind = "nine unseen libraries" if pre == "lolo_" else "six unseen families"
    say(f"\n\n######## {kind}")
    runs = {m: find(root, m, pre, n_groups) for m in MODELS}
    for m, f in runs.items():
        say(f"  {MODELS[m]:11s} {os.path.basename(f) if f else 'NO SAVED RUN: left out'}")
    runs = {m: f for m, f in runs.items() if f}
    if len(runs) < 2:
        say("fewer than two models: no ensemble"); return
    keys, idx, Y, P = None, {}, {}, {}
    for m, f in runs.items():
        k = pd.read_csv(f + "/keys.csv.gz").key.values.astype(str)
        keys = k if keys is None else keys
        assert np.array_equal(k, keys), f"{f}: other row order"
        for s in SEEDS:
            z = np.load(f"{f}/preds_seed{s}.npz")
            for g in sorted({x.split("|")[1] for x in z.files if x.startswith("p|" + pre)}):
                for t in T:
                    i = z[f"idx|{g}|{t}"]
                    if (g, t) in idx:
                        assert np.array_equal(i, idx[g, t]), f"{f}: other rows in {g}"
                    idx[g, t], Y[g, t] = i, z[f"y|{g}|{t}"].astype(float)
                    for c, lab in ((REAL, "real"), (SHUF, "shuffled")):
                        P[m, lab, g, t] = P.get((m, lab, g, t), 0) + z[f"p|{g}|{t}|{c}"].astype(float) / len(SEEDS)
    if gnn:
        row = pd.Series(np.arange(len(keys)), index=keys)
        for s in range(5):
            f = sorted(glob.glob(f"{root}/gnn/????-??-??T??-??-??_gnn3_s{s}"))[-1]
            z = np.load(f + "/preds.npz"); names = [str(x) for x in z["targets"]]
            k = row.reindex(pd.read_csv(f + "/keys.csv.gz").key.astype(str)).values
            assert np.isfinite(k).all()
            for g, t in idx:
                i = k[z["idx|" + g]].astype(int)
                assert np.array_equal(i, idx[g, t]), f"{f}: other rows in {g}"
                p = z["p|" + g][:, names.index(t)].astype(float)
                if s in SEEDS:
                    P["gnn", "real", g, t] = P["gnn", "shuffled", g, t] = P.get(("gnn", "real", g, t), 0) + p / len(SEEDS)
                P["gnn5", "real", g, t] = P.get(("gnn5", "real", g, t), 0) + p / 5
    ms = list(runs)
    groups = sorted({g for g, _ in idx})
    short = lambda g: g[len(pre):]

    # ---- 1 main test
    rows = []
    sets = {"all table models": ms} | ({"all table models + GNN": ms + ["gnn"]} if gnn else {})
    for t in T:
        for g in groups:
            y = Y[g, t]
            for n, q in sets.items():
                for lab in ("real", "shuffled"):
                    rows.append(dict(target=t, group=short(g), model=n, descriptors=lab, **metrics(y, np.mean([P[m, lab, g, t] for m in q], axis=0))))
            for m in ms:
                for lab in ("real", "shuffled"):
                    rows.append(dict(target=t, group=short(g), model=MODELS[m], descriptors=lab, **metrics(y, P[m, lab, g, t])))
            if gnn:
                rows.append(dict(target=t, group=short(g), model="GNN (2 seeds)", descriptors="-", **metrics(y, P["gnn", "real", g, t])))
                rows.append(dict(target=t, group=short(g), model="GNN (5 seeds)", descriptors="-", **metrics(y, P["gnn5", "real", g, t])))
    r = pd.DataFrame(rows); r.to_csv(f"{out}/main_{pre}.csv", index=False)
    say(f"\n== 1. Main test (needed: median gain >= 0.01 and a gain in {need}/{n_groups} groups, both pressures)")
    for t in T:
        q = r[r.target == t]
        say(f"\n-- {BAR[t]}: mean over the groups (every row: mean of seeds 0 and 1 unless stated)")
        say(q.groupby(["model", "descriptors"])[["r2", "rmse", "top5_overlap"]].mean().sort_values("r2", ascending=False).round(4).to_string())
        for n in sets:
            w = q[q.model == n].pivot(index="group", columns="descriptors", values="r2"); w["gain"] = w.real - w.shuffled
            e = q[q.model == n].pivot(index="group", columns="descriptors", values="rmse")
            ok = w.gain.median() >= 0.01 and (w.gain > 0).sum() >= need
            say(f"\n{n}: mean gain {w.gain.mean():+.4f}, median {w.gain.median():+.4f}, positive in {(w.gain > 0).sum()}/{len(w)}, "
                f"RMSE {100 * (e.real / e.shuffled - 1).mean():+.1f} %  ->  {'RULE MET' if ok else 'rule not met'}")
            say(w.round(3).to_string())

    # ---- 2 all combinations
    def gram(lab, g, t):
        E = np.stack([P[m, lab, g, t] - Y[g, t] for m in ms + (["gnn"] if gnn else [])])
        return E @ E.T / E.shape[1]
    C = {(lab, g, t): gram(lab, g, t) for lab in ("real", "shuffled") for g, t in idx}
    var = {k: v.var() for k, v in Y.items()}
    rows = []
    for k in range(1, len(ms) + 1):
        for sub in combinations(range(len(ms)), k):
            for wg in ((False, True) if gnn else (False,)):
                j = list(sub) + ([len(ms)] if wg else [])
                for t in T:
                    v = np.array([[1 - C[lab, g, t][np.ix_(j, j)].mean() / var[g, t] for lab in ("real", "shuffled")] for g in groups])
                    d = v[:, 0] - v[:, 1]
                    rows.append(dict(models="+".join(MODELS[ms[i]] for i in sub), n_table=k, gnn=wg, target=t, r2_real=v[:, 0].mean(),
                                     r2_shuffled=v[:, 1].mean(), gain=d.mean(), median_gain=np.median(d), n_positive=int((d > 0).sum())))
    c = pd.DataFrame(rows); c.to_csv(f"{out}/combinations_{pre}.csv", index=False)
    m = r[(r.model == "all table models") & (r.descriptors == "real")].groupby("target").r2.mean()
    full = c[(c.n_table == len(ms)) & ~c.gnn].set_index("target").r2_real
    assert np.allclose(m.values, full.reindex(m.index).values, atol=1e-6), "the two ways of scoring disagree"
    say(f"\n== 2. All {2 ** len(ms) - 1} combinations of the table models (descriptive; the best one is not chosen)")
    for (g, t), q in c.groupby(["gnn", "target"]):
        say(f"\n-- {BAR[t]}, {'with' if g else 'without'} the GNN: mean gain positive in {(q.gain > 0).sum()}/{len(q)} combinations; "
            f"gain {q.gain.min():+.4f} to {q.gain.max():+.4f}; >= {need} groups positive in {(q.n_positive >= need).sum()}/{len(q)}")
        say(q.groupby("n_table").agg(combinations=("gain", "size"), gain_min=("gain", "min"), gain_mean=("gain", "mean"), gain_max=("gain", "max"),
                                     r2_real_min=("r2_real", "min"), r2_real_mean=("r2_real", "mean"), r2_real_max=("r2_real", "max"),
                                     r2_shuffled_mean=("r2_shuffled", "mean")).round(4).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results"); ap.add_argument("--out", default="results/diagnostics")
    ap.add_argument("--families", type=int, default=6); ap.add_argument("--libraries", type=int, default=9)
    a = ap.parse_args()
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
    out = f"{a.out}/ensemble_{datetime.datetime.now():%Y-%m-%dT%H-%M-%S}"; os.makedirs(out)
    rep = open(f"{out}/REPORT_ensemble.txt", "w")

    def say(s):
        print(s, flush=True); rep.write(str(s) + "\n"); rep.flush()

    say(f"ENSEMBLE REPORT  {datetime.datetime.now():%F %T}")
    run(a.results, "lolo_", a.libraries, 8, out, say, gnn=True)
    run(a.results, "lofo_", a.families, 5, out, say, gnn=False)
    rep.close(); print("results:", out)


if __name__ == "__main__":
    main()
