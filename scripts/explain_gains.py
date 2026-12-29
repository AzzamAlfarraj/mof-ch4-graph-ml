"""
Why do the graph descriptors and the mixed training sets help? (exploratory; design fixed in docs/decisions.md, 2026-12-26)

Trains nothing. Reads the saved predictions of finished runs and writes only to a new folder.
A  Where the graph descriptors help: share of the squared error removed by real against shuffled descriptors, in the lowest and the
   highest third of five properties inside each held-out group, and by metal.
B  Why mixed training sets help: distance from every test structure to its nearest training structure in descriptor space, for all
   training sets of 4,000; and the part of the error that is a constant offset.
C  Averages of saved predictions (three seeds, then equal weights over models). Nothing is chosen or fitted.

Usage , from project root:
  uv run python scripts/explain_gains.py --tables <tables> --graph <spectral> --bonds <bonds> --graphs <graphs.npz>
Writes results/diagnostics/why_<timestamp>/: REPORT_why.txt, *.csv, config.json
"""
import os, glob, json, time, argparse, datetime, subprocess
import numpy as np, pandas as pd
from mofspec.experiment import load, confirm_sets, metrics
from mofspec.splits import canonical_name

GI, PERM, REF = "G+C+B+D+ALL+T", "G+C+B+GIperm", "G+C+B"
TARGETS = ("g09", "g58")
BAR = {"g09": "0.9 bar", "g58": "5.8 bar"}
NONMETAL = (1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 33, 34, 35, 36, 52, 53, 54)   # = periodic_spectral.METAL_FREE
N_TRAIN = 4000


def shares(n, k):
    return [n // k + (1 if i < n % k else 0) for i in range(k)]


def folder(root, kind, tag, need):
    """newest run folder with this tag that holds the needed files"""
    for f in sorted(glob.glob(f"{root}/{kind}/????-??-??T??-??-??_{tag}"), reverse=True):
        if all(os.path.exists(f"{f}/{n}") for n in need):
            return f
    raise SystemExit(f"NOT FOUND: results/{kind}/*_{tag} with {need}")


def third(x):
    """0 = lowest third, 1 = middle, 2 = highest third; equal values stay together"""
    r = pd.Series(x).rank(pct=True).values
    return np.where(r <= 1 / 3, 0, np.where(r > 2 / 3, 2, 1))


def structure_properties(d, graphs):
    g = np.load(graphs)
    pos = d.key.map({canonical_name(str(n)): k for k, n in enumerate(g["names"])})
    ok = pos.notna().values
    z, src, npt, ept = g["z"], g["src"], g["node_ptr"], g["edge_ptr"]
    deg = np.bincount(np.repeat(npt[:-1], np.diff(ept)) + src, minlength=len(z)).astype(float)
    metal = ~np.isin(z, NONMETAL)
    cs = lambda v: np.concatenate([[0.0], np.cumsum(v, dtype=float)])
    c_m, c_d = cs(metal), cs(deg * metal)
    nm, dm = c_m[npt[1:]] - c_m[npt[:-1]], c_d[npt[1:]] - c_d[npt[:-1]]
    first = np.full(len(npt) - 1, "none", dtype=object)          # most frequent metal of each structure
    from ase.data import chemical_symbols as sym
    owner = np.repeat(np.arange(len(npt) - 1), np.diff(npt))[metal]
    t = pd.DataFrame(dict(o=owner, z=z[metal])).value_counts(["o", "z"]).reset_index().drop_duplicates("o")
    first[t.o.values] = [sym[int(v)] for v in t.z]
    p = np.where(ok, pos.fillna(0), 0).astype(int)
    with np.errstate(invalid="ignore", divide="ignore"):
        cn = np.where(nm > 0, dm / nm, np.nan)
    out = pd.DataFrame({"largest pore diameter": d.LCD.values, "void fraction": d.Vf.values, "share of metal atoms": d.comp_metal.values,
                        "bonds per metal atom": np.where(ok, cn[p], np.nan), "bonds per atom": d.deg_mean.values})
    return out, np.where(ok, first[p], "none"), int((~ok).sum())


def part_a(d, props, metal, root, out, say):
    say("\n== A. Where the graph descriptors help (HGB, saved predictions, five seeds)")
    say("Number = share of squared error removed by the real descriptors: 1 - MSE(real) / MSE(shuffled).")
    say("Fixed reading: a property matters if the same third gains more in >= 8/9 libraries at BOTH pressures.")
    seeds = [f"preds_seed{s}.npz" for s in range(5)]
    for tag, pre, need in (("hgb_library", "lolo_", "8/9"), ("hgb_g14_conf", "lofo_", "5/6")):
        run = folder(root, "confirm", tag, seeds + ["keys.csv.gz"])
        key = pd.read_csv(f"{run}/keys.csv.gz").key.values
        assert np.array_equal(key, d.key.values), "row order differs from the run"
        se = {}
        for s in seeds:
            z = np.load(f"{run}/{s}")
            for n in [n for n in z.files if n.startswith("idx|" + pre)]:
                _, sp, t = n.split("|")
                if t not in TARGETS:
                    continue
                y = z[f"y|{sp}|{t}"].astype(float)
                e = [(y - z[f"p|{sp}|{t}|{f}"]) ** 2 for f in (GI, PERM)]
                a = se.setdefault((sp, t), [z[n], np.zeros(len(y)), np.zeros(len(y))])
                a[1] += e[0]; a[2] += e[1]
        rows, met = [], []
        for (sp, t), (i, er, ep) in se.items():
            for c in props:
                x = props[c].values[i]; f = np.isfinite(x); b = np.full(len(x), -1); b[f] = third(x[f])
                n = [(b == q).sum() for q in (0, 1, 2)]
                if min(n[0], n[2]) < 50:
                    continue
                g = [1 - er[b == q].sum() / ep[b == q].sum() if n[q] else np.nan for q in (0, 1, 2)]
                rows.append(dict(split=sp, target=t, property=c, n_low=n[0], n_high=n[2], low=g[0], middle=g[1], high=g[2], high_minus_low=g[2] - g[0]))
            met.append(pd.DataFrame(dict(split=sp, target=t, metal=metal[i], real=er, shuffled=ep)))
        r = pd.DataFrame(rows); r.to_csv(f"{out}/A_thirds_{tag}.csv", index=False)
        q = r.groupby(["property", "target"], sort=False).agg(groups=("low", "size"), low=("low", "mean"), high=("high", "mean"),
                                                             high_gains_more=("high_minus_low", lambda v: int((v > 0).sum())))
        say(f"\n-- {os.path.basename(run)} (needed: {need})"); say(q.round(3).to_string())
        m = pd.concat(met).groupby(["target", "metal"]).agg(n=("real", "size"), groups=("split", "nunique"), real=("real", "sum"), shuffled=("shuffled", "sum"))
        m["removed"] = 1 - m.real / m.shuffled
        m = m[m.n >= 300].drop(columns=["real", "shuffled"]); m.to_csv(f"{out}/A_metals_{tag}.csv")
        say("by most frequent metal (all groups together, at least 300 structures; descriptive)")
        say(m.unstack("target").round(3).to_string())


def nearest(Xt, order, lib, prefixes):
    """distance of every structure to the nearest of the first m structures of one library, for each m in prefixes"""
    ref = Xt[order[:max(prefixes)]]
    rn, cuts = (ref ** 2).sum(1), np.array([0] + sorted(prefixes)[:-1])
    out = np.empty((len(Xt), len(prefixes)), np.float32)
    for k in range(0, len(Xt), 8192):
        x = Xt[k:k + 8192]
        d2 = (x ** 2).sum(1)[:, None] + rn[None] - 2 * x @ ref.T
        out[k:k + 8192] = np.minimum.accumulate(np.minimum.reduceat(d2, cuts, axis=1), axis=1)
    return np.sqrt(np.maximum(out, 0))


def part_b(d, root, out, say):
    say("\n\n== B. Why mixed training sets help (HGB, 4,000 training structures)")
    run = folder(root, "variety", "hgb_variety_lib9", ["results.csv", "order.npz", "keys.csv.gz", "preds"])
    assert np.array_equal(pd.read_csv(f"{run}/keys.csv.gz").key.values, d.key.values), "row order differs from the run"
    res = pd.read_csv(f"{run}/results.csv")
    res = res[(res.kind == "core") & (res.n_train == N_TRAIN) & res.target.isin(TARGETS)]
    od, lib = np.load(f"{run}/order.npz"), d.library.values
    pool, reps = sorted({n.split("|")[1] for n in od.files}), sorted(res.repeat.unique())
    prefixes = sorted({m for k in res.k.unique() for m in shares(N_TRAIN, k)})
    g = d.attrs["groups"]
    from mofspec.experiment import GEOM_ALL
    allsets = confirm_sets(d, "all")
    blocks = {REF: [GEOM_ALL, g["C"], g["B"]]}
    blocks[GI] = blocks[REF] + [[c for c in allsets[GI] if c not in set(allsets[REF])]]
    sets = res[["sources", "k"]].drop_duplicates().values
    rows, t0 = [], time.time()
    for fs, bl in blocks.items():
        parts = []
        for cols in bl:                                     # label-free scaling; every block gets the same total weight
            x = d[cols].values.astype(float)
            sd = np.nanstd(x, 0); sd[~np.isfinite(sd) | (sd < 1e-12)] = 1
            parts.append(np.clip(np.nan_to_num((x - np.nanmean(x, 0)) / sd), -5, 5) / np.sqrt(len(cols)))
        X = np.hstack(parts).astype(np.float32)
        for r in reps:
            near = {l: nearest(X, od[f"{r}|{l}"], l, prefixes) for l in pool}
            for name, k in sets:
                s = name.split("+")
                m = np.minimum.reduce([near[l][:, prefixes.index(q)] for l, q in zip(s, shares(N_TRAIN, len(s)))])
                a = pd.Series(m).groupby(lib).mean()
                rows += [dict(space=fs, repeat=r, sources=name, k=k, test_library=l, distance=v) for l, v in a.items() if l not in s]
            print(f"   distances: {fs}, draw {r} done ({time.time() - t0:.0f}s)", flush=True)
    dist = pd.DataFrame(rows); dist.to_csv(f"{out}/B_distances.csv", index=False)
    say("Distance = mean distance from a test structure to its nearest training structure (all blocks equally weighted, no uptakes used).")
    say("Fixed reading: distance accounts for much of the benefit if (1) larger distance goes with larger error in >= 8/9 libraries and")
    say("(2) the error reduction predicted from distance, using single-library sets only, is at least half the observed one, both pressures.")
    key = ["sources", "k", "test_library"]
    for fs in (GI, REF):
        D = dist[dist.space == fs].groupby(key).distance.mean()
        for t in TARGETS:
            e = res[(res.target == t) & (res.featureset == fs)].groupby(key).rmse.mean()
            x = pd.concat([D, e], axis=1, join="inner").reset_index()
            rho = x.groupby("test_library")[["distance", "rmse"]].apply(lambda v: v.distance.corr(v.rmse, method="spearman"))
            one, six = x[x.k == 1].copy(), x[x.k == x.k.max()].set_index("test_library")
            ld, le = np.log(one.distance), np.log(one.rmse)
            cd, ce = ld - ld.groupby(one.test_library).transform("mean"), le - le.groupby(one.test_library).transform("mean")
            b = float((cd * ce).sum() / (cd ** 2).sum())
            pred = six.distance.groupby(level=0).mean() ** b / (one.distance ** b).groupby(one.test_library).mean()
            obs = six.rmse.groupby(level=0).mean() / one.groupby("test_library").rmse.mean()
            dd = six.distance.groupby(level=0).mean() / one.groupby("test_library").distance.mean()
            tab = pd.DataFrame({"distance six/one": dd, "error six/one": obs, "predicted from distance": pred, "rank corr. distance-error": rho})
            tab.to_csv(f"{out}/B_distance_{t}_{'withGD' if fs == GI else 'withoutGD'}.csv")
            say(f"\n-- {BAR[t]}, {'with' if fs == GI else 'without'} graph descriptors: slope {b:.3f}; positive rank correlation in {(rho > 0).sum()}/{len(rho)}"
                f" (median {rho.median():.2f}); mean reduction observed {100 * (1 - obs.mean()):.1f} %, predicted {100 * (1 - pred.mean()):.1f} %")
            say(tab.round(3).to_string())
    rows = []
    for t in TARGETS:
        y = d[t].values.astype(float)
        for name, k in [(n, k) for n, k in sets if k in (1, max(res.k))]:
            f = f"{run}/preds/{name}_{N_TRAIN}_{t}_{GI}.npy"
            i = np.load(f"{run}/preds/rows_{name}.npy"); er = np.load(f).astype(float) - y[i]
            rows += [dict(target=t, k=k, sources=name, test_library=l, mse=(v ** 2).mean(), offset2=v.mean() ** 2) for l, v in pd.Series(er).groupby(lib[i])]
    o = pd.DataFrame(rows); o.to_csv(f"{out}/B_offset.csv", index=False)
    say("\n-- constant offset (mean prediction too high or too low for a whole library); first draw, with graph descriptors")
    m = o.groupby(["target", "test_library", "k"])[["mse", "offset2"]].mean().unstack("k")
    K = max(res.k)
    tab = pd.DataFrame({"offset share, one": m["offset2"][1] / m["mse"][1], "offset share, six": m["offset2"][K] / m["mse"][K],
                        "part of MSE reduction from offset": (m["offset2"][1] - m["offset2"][K]) / (m["mse"][1] - m["mse"][K])})
    say(tab.round(3).to_string())


def part_c(d, root, out, say):
    say("\n\n== C. Averages of saved predictions, nine unseen libraries (three seeds each, equal weights, nothing chosen)")
    seeds, P, S, keys = (0, 1, 2), {}, {}, d.key.values
    idx = {l: np.flatnonzero(d.library.values == l) for l in sorted(set(d.library))}
    def add(name, s, l, t, i, p):
        assert np.array_equal(i, idx[l]), f"{name}: rows of {l} differ"
        S[name, s, l, t] = p.astype(float); P[name, l, t] = P.get((name, l, t), 0) + p.astype(float) / len(seeds)
    for name, tag in (("HGB", "hgb_library"), ("LightGBM", "lgbm_library"), ("XGBoost", "xgb_lib9"), ("MLP", "mlp_lib9")):
        run = folder(root, "confirm", tag, [f"preds_seed{s}.npz" for s in seeds] + ["keys.csv.gz"])
        assert np.array_equal(pd.read_csv(f"{run}/keys.csv.gz").key.values, keys)
        for s in seeds:
            z = np.load(f"{run}/preds_seed{s}.npz")
            for l in idx:
                for t in TARGETS:
                    for fs, lab in ((GI, "real"), (PERM, "shuffled")):
                        add(f"{name} {lab}", s, l, t, z[f"idx|lolo_{l}|{t}"], z[f"p|lolo_{l}|{t}|{fs}"])
    row = pd.Series(np.arange(len(d)), index=keys)
    for s in seeds:
        run = folder(root, "gnn", f"gnn3_s{s}", ["preds.npz", "keys.csv.gz"])
        z = np.load(f"{run}/preds.npz"); T = [str(t) for t in z["targets"]]; k = row.reindex(pd.read_csv(f"{run}/keys.csv.gz").key).values
        assert np.isfinite(k).all()
        for l in idx:
            for t in TARGETS:
                add("GNN", s, l, t, k[z[f"idx|lolo_{l}"]].astype(int), z[f"p|lolo_{l}"][:, T.index(t)])
    combos = {n: [n] for n in dict.fromkeys(k[0] for k in P)}
    combos |= {"LightGBM + MLP real": ["LightGBM real", "MLP real"], "LightGBM + MLP shuffled": ["LightGBM shuffled", "MLP shuffled"],
               "GNN + LightGBM real": ["GNN", "LightGBM real"], "GNN + LightGBM shuffled": ["GNN", "LightGBM shuffled"],
               "GNN + MLP real": ["GNN", "MLP real"], "GNN + LightGBM + MLP real": ["GNN", "LightGBM real", "MLP real"]}
    rows = []
    for t in TARGETS:
        y = d[t].values.astype(float)
        for l, i in idx.items():
            for n, parts in combos.items():
                rows.append(dict(target=t, library=l, model=n, kind="average", **metrics(y[i], np.mean([P[q, l, t] for q in parts], axis=0))))
                if len(parts) == 1:
                    one = pd.DataFrame([metrics(y[i], S[n, s, l, t]) for s in seeds]).mean()
                    rows.append(dict(target=t, library=l, model=n, kind="single seeds", **one))
    r = pd.DataFrame(rows); r.to_csv(f"{out}/C_averages.csv", index=False)
    for t in TARGETS:
        q = r[r.target == t]
        m = q.groupby(["kind", "model"])[["r2", "rmse", "top5_overlap"]].mean()
        say(f"\n-- {BAR[t]}: mean over nine libraries"); say(m.sort_values(["kind", "r2"], ascending=[True, False]).round(4).to_string())
        w = q[q.kind == "average"].pivot(index="library", columns="model", values="r2")
        say("R2 per library (averages)"); say(w[["GNN", "LightGBM real", "MLP real", "LightGBM + MLP real", "GNN + LightGBM real", "GNN + LightGBM + MLP real"]].round(3).to_string())


def main():
    global N_TRAIN
    ap = argparse.ArgumentParser()
    for n in ("tables", "graph", "bonds", "graphs"):
        ap.add_argument("--" + n, required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/diagnostics")
    ap.add_argument("--n-train", type=int, default=N_TRAIN, help="for tests only")
    a = ap.parse_args()
    N_TRAIN = a.n_train
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
    out = f"{a.out}/why_{datetime.datetime.now():%Y-%m-%dT%H-%M-%S}"; os.makedirs(out)
    rep = open(f"{out}/REPORT_why.txt", "w")

    def say(s):
        print(s, flush=True); rep.write(str(s) + "\n"); rep.flush()

    print("[1/4] reading the data (about 1-2 minutes)", flush=True)
    d = load(a.tables, a.graph, a.bonds)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or "unknown"
    json.dump(dict(args=vars(a), n_rows=len(d), git_commit=commit), open(f"{out}/config.json", "w"), indent=2)
    say(f"WHY REPORT  {datetime.datetime.now():%F %T}  commit {commit[:7]}  structures {len(d)}")
    props, metal, miss = structure_properties(d, a.graphs)
    say(f"structures without a stored graph: {miss}")
    print("[2/4] part A", flush=True); part_a(d, props, metal, a.results, out, say)
    print("[3/4] part B (distances: the slowest part)", flush=True); part_b(d, a.results, out, say)
    print("[4/4] part C", flush=True); part_c(d, a.results, out, say)
    rep.close(); print("results:", out)


if __name__ == "__main__":
    main()
