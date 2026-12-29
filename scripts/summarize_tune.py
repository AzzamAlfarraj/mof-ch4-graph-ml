"""
Report of the tuning run (read-only for run folders): chosen settings, scores with the paper's and with the chosen settings, and
averages with an EQUAL number of fitted models on both sides (one LightGBM + one MLP against two GNN seeds).
Usage , from project root:   uv run python scripts/summarize_tune.py --run results/tune/<name> --tables <tables>
"""
import glob, argparse, os
import numpy as np, pandas as pd
from mofspec.experiment import load_tables, metrics

GI, PERM, T = "G+C+B+D+ALL+T", "G+C+B+GIperm", ("g09", "g58")
SEEDS = (0, 1, 2)


def newest(pat):
    f = sorted(glob.glob(pat)); assert f, f"not found: {pat}"; return f[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--tables", required=True); ap.add_argument("--results", default="results")
    a = ap.parse_args()
    pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
    lab = load_tables(a.tables).set_index("key"); V = {t: lab[t].to_numpy(float) for t in T}

    def rows_of(f):                                             # structures as row numbers of the tables (comparing names is far too slow)
        i = lab.index.get_indexer(pd.Index(pd.read_csv(f).key.astype(lab.index.dtype))); assert (i >= 0).all(), f; return i
    libs = sorted({os.path.basename(f)[len("preds_gnn_gc_s0_"):-4] for f in glob.glob(f"{a.run}/preds_gnn_gc_s0_*.npz")})
    P, Y = {}, {}

    def put(setting, model, s, l, t, key, p):
        o = np.argsort(key); k = key[o]
        if (l, t) in Y:                                         # same structures as the first model (all of the library in a real run)
            o = o[np.isin(k, Y[l, t][0])]; k = key[o]
        y = V[t][k]; assert np.isfinite(y).all()
        if (l, t) in Y:
            assert np.array_equal(Y[l, t][0], k), f"rows differ: {setting} {model} {l}"
        Y[l, t] = (k, y); P[setting, model, s, l, t] = p[o].astype(float)

    for m, name in (("lgbm", "LightGBM"), ("mlp", "MLP"), ("gnn", "GNN")):
        key = rows_of(f"{a.run}/keys_{m}.csv.gz")
        for tag, x in ((("real", " real"), ("shuffled", " shuffled")) if m != "gnn" else (("gc", ""),)):
            for s in SEEDS:
                for l in libs:
                    z = np.load(f"{a.run}/preds_{m}_{tag}_s{s}_{l}.npz")
                    for t in T:
                        put("chosen", name + x, s, l, t, key[z["idx"]], z[t])
    for name, tag in (("LightGBM", "lgbm_library"), ("MLP", "mlp_lib9")):
        run = newest(f"{a.results}/confirm/*_{tag}"); key = rows_of(f"{run}/keys.csv.gz")
        for s in SEEDS:
            z = np.load(f"{run}/preds_seed{s}.npz")
            for l in libs:
                for t in T:
                    for fs, x in ((GI, " real"), (PERM, " shuffled")):
                        put("paper", name + x, s, l, t, key[z[f"idx|lolo_{l}|{t}"]], z[f"p|lolo_{l}|{t}|{fs}"])
    for s in SEEDS:
        run = newest(f"{a.results}/gnn/*_gnn3_s{s}"); key = rows_of(f"{run}/keys.csv.gz")
        z = np.load(f"{run}/preds.npz"); names = [str(n) for n in z["targets"]]
        for l in libs:
            for t in T:
                put("paper", "GNN", s, l, t, key[z[f"idx|lolo_{l}"]], z[f"p|lolo_{l}"][:, names.index(t)])
    two = ((0, 1), (0, 2), (1, 2))
    rows = []
    for st in ("paper", "chosen"):
        g = lambda m, s, l, t: P[st, m, s, l, t]
        for (l, t), (_, y) in Y.items():
            sets = {m: [g(m, s, l, t) for s in SEEDS] for m in ("GNN", "LightGBM real", "LightGBM shuffled", "MLP real", "MLP shuffled")}
            sets["average of 2: GNN + GNN"] = [(g("GNN", i, l, t) + g("GNN", j, l, t)) / 2 for i, j in two]
            for x in ("real", "shuffled"):
                sets[f"average of 2: LightGBM + MLP {x}"] = [(g(f"LightGBM {x}", s, l, t) + g(f"MLP {x}", s, l, t)) / 2 for s in SEEDS]
                sets[f"average of 2: GNN + LightGBM {x}"] = [(g("GNN", s, l, t) + g(f"LightGBM {x}", s, l, t)) / 2 for s in SEEDS]
            sets["average of 3: GNN + LightGBM + MLP real"] = [(g("GNN", s, l, t) + g("LightGBM real", s, l, t) + g("MLP real", s, l, t)) / 3 for s in SEEDS]
            for n, ps in sets.items():
                rows += [dict(settings=st, model=n, library=l, target=t, rep=k, **metrics(y, p)) for k, p in enumerate(ps)]
    r = pd.DataFrame(rows); r.to_csv(f"{a.run}/scores_all.csv", index=False)
    print("== settings chosen for each test library (chosen without its scores)")
    for m in ("lgbm", "mlp", "gnn"):
        c = pd.read_csv(f"{a.run}/choice_{m}.csv"); print(m, f"({c.n_settings.iloc[0]} settings compared)"); print(c.pivot(index="library", columns="target", values="config").to_string())
    per = r.groupby(["target", "settings", "model", "library"])[["r2", "rmse", "top5_overlap"]].mean()
    print("\n== mean over the nine libraries (three repeats each)")
    print(per.groupby(["target", "model", "settings"]).mean().unstack("settings").round(4).to_string())
    print("\n== paired differences in R2 over libraries")
    for st in ("paper", "chosen"):
        for t in T:
            w = per.loc[(t, st)].r2.unstack("model")
            for x, y in (("LightGBM real", "GNN"), ("MLP real", "GNN"), ("average of 2: LightGBM + MLP real", "average of 2: GNN + GNN"),
                         ("LightGBM real", "LightGBM shuffled"), ("MLP real", "MLP shuffled"),
                         ("average of 2: GNN + LightGBM real", "average of 2: GNN + LightGBM shuffled")):
                q = w[x] - w[y]; print(f"{st:7s} {t}  {x}  minus  {y}: mean {q.mean():+.4f}, median {q.median():+.4f}, higher in {(q > 0).sum()}/{len(q)}")
    print("\n== R2 per library with the chosen settings")
    for t in T:
        print(t); print(per.loc[(t, "chosen")].r2.unstack("model").round(3).to_string())


if __name__ == "__main__":
    main()
