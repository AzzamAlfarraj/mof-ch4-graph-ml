"""
Report of the library run (read-only for the run folders): held-out source libraries, delivered methane, no-m29 check.

Per held-out group: seeds are averaged first, then groups are compared. Shortlists are made inside each held-out group,
with k = max(1, int(fraction * n)) and np.argsort order, the same convention as mofspec.experiment.metrics.

Usage , from project root:
  uv run python scripts/summarize_library.py --tables data/raw/kou2026_figshare29937104/tables [--results results]
Prints the report; writes results/diagnostics/library_shortlists.csv (every run, seed, group, set, unit, fraction)
"""
import os, glob, argparse
import numpy as np, pandas as pd
from scipy.stats import binom
from mofspec.experiment import load_tables, STP

REF, GI, PERM = "G+C+B", "G+C+B+D+ALL+T", "G+C+B+GIperm"
RUNS = [("hgb_library", "HGB, 9 libraries"), ("hgb_wc1_family_library", "HGB, original 6 families, delivered methane"),
        ("hgb_nom29_library", "HGB, 9 libraries, without m29"), ("lgbm_library", "LightGBM, 9 libraries")]
FRACS = (0.01, 0.02, 0.05, 0.10)


def latest(results, tag):
    """newest run folder with this exact tag that holds every seed asked for (unfinished runs are reported)"""
    f = sorted(glob.glob(f"{results}/confirm/????-??-??T??-??-??_{tag}/results.csv"))
    return os.path.dirname(f[-1]) if f else None


def paired(r, base):
    rows, per = [], []
    for tgt, q in r.groupby("target"):
        w = {m: q.pivot_table(index=["split", "seed"], columns="featureset", values=m) for m in ("r2", "rmse", "rmse_v")}
        if GI not in w["r2"] or base not in w["r2"]:
            continue
        x = (w["r2"][GI] - w["r2"][base]).dropna().groupby("split").mean()
        c = {m: (w[m][GI] / w[m][base] - 1).dropna().groupby("split").mean() for m in ("rmse", "rmse_v")}
        k, n, m = int((x > 0).sum()), len(x), w["r2"].groupby("split").mean()
        rows.append(dict(target=tgt, vs=base, r2_ref=m[base].mean(), r2_GI=m[GI].mean(), mean_gain=x.mean(),
                         median_gain=x.median(), positive=f"{k}/{n}", sign_p=float(binom.sf(k - 1, n, 0.5)),
                         rmse_change=c["rmse"].mean(), rmse_lower=f"{int((c['rmse'] < 0).sum())}/{n}",
                         rmse_v_change=c["rmse_v"].mean()))
        per.append(pd.DataFrame(dict(target=tgt, vs=base, n_test=q.groupby("split").n_test.first(), r2_ref=m[base],
                                     r2_GI=m[GI], gain=x, rmse_change=c["rmse"])).reset_index())
    return pd.DataFrame(rows), (pd.concat(per) if per else pd.DataFrame())


def shortlist(y, p, frac):
    k = max(1, int(frac * len(y)))
    best, pick = np.argsort(-y)[:k], np.argsort(-p)[:k]
    ideal, got = float(y[best].mean()), float(y[pick].mean())
    return dict(k=k, hits=len(set(best) & set(pick)), mean_picked=got, mean_ideal=ideal,
                shortfall=(ideal - got) / ideal if ideal > 0 else np.nan)


def shortlists(folder, label, dens):
    key = pd.read_csv(os.path.join(folder, "keys.csv.gz")).key
    f = key.map(dens).values * STP
    out = []
    for pf in sorted(glob.glob(os.path.join(folder, "preds_seed*.npz"))):
        seed = int(os.path.basename(pf)[10:-4])
        z = np.load(pf)
        for name in [n for n in z.files if n.startswith("p|")]:
            _, sp, tgt, fs = name.split("|")
            i, y, p = z[f"idx|{sp}|{tgt}"], z[f"y|{sp}|{tgt}"].astype(float), z[name].astype(float)
            for unit, w in (("per gram", 1.0), ("per volume", f[i])):
                for fr in FRACS:
                    out.append(dict(run=label, seed=seed, split=sp, target=tgt, featureset=fs, unit=unit, fraction=fr,
                                    **shortlist(y * w, p * w, fr)))
    return out


def gnn_shortlists(folder, tables, dens):
    """the GNN saves one matrix of predictions per split; labels are matched by key"""
    key = pd.read_csv(os.path.join(folder, "keys.csv.gz")).key
    lab = tables.set_index("key")
    seed = int(pd.read_csv(os.path.join(folder, "results.csv")).seed.iloc[0])
    z = np.load(os.path.join(folder, "preds.npz"))
    names, out = [str(t) for t in z["targets"]], []
    for n in [n for n in z.files if n.startswith("p|")]:
        sp = n[2:]
        i, P = z[f"idx|{sp}"], z[n].astype(float)
        k = key.values[i]
        pred = {t: P[:, names.index(t)] for t in ("g09", "g58")}
        pred["wc1"] = P[:, names.index("g65")] - P[:, names.index("g58")]
        for tgt, p in pred.items():
            y = lab[tgt].reindex(k).values.astype(float)
            ok = np.isfinite(y)
            for unit, w in (("per gram", np.ones(len(k))), ("per volume", dens.reindex(k).values * STP)):
                for fr in FRACS:
                    out.append(dict(run="GNN+G+C, 9 libraries", seed=seed, split=sp, target=tgt, featureset="GNN+G+C",
                                    unit=unit, fraction=fr, **shortlist((y * w)[ok], (p * w)[ok], fr)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", required=True)
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    pd.set_option("display.width", 230)
    pd.set_option("display.max_columns", 30)
    t = load_tables(a.tables).drop_duplicates("key")
    dens = t.set_index("key").Density
    sl = []
    for tag, label in RUNS:
        fo = latest(a.results, tag)
        print(f"\n################ {label}\n{fo}")
        if fo is None:
            print("NOT FOUND")
            continue
        r = pd.read_csv(os.path.join(fo, "results.csv"))
        print("rows per seed and target:", r.groupby(["seed", "target"]).size().unstack().to_dict("index"))
        for base in (PERM, REF):
            s, per = paired(r, base)
            print(f"\n-- all GI vs {base}")
            print(s.round(4).to_string(index=False))
            if base == PERM:
                print(per.round(4).to_string(index=False))
        s = paired(r, PERM)[0]
        s = s[s.target.isin(["g09", "g58"])].sort_values("sign_p")
        if len(s) == 2:
            p1 = min(1, 2 * s.sign_p.iloc[0])
            print("Holm over 0.9 and 5.8 bar:", {s.target.iloc[0]: round(p1, 4),
                                                  s.target.iloc[1]: round(max(p1, s.sign_p.iloc[1]), 4)})
        sl += shortlists(fo, label, dens)
    print("\n################ GNN+G+C with input limits, 9 libraries (mean over the seeds found)")
    g = [f for f in sorted(glob.glob(f"{a.results}/gnn/*_gnn_s?_library")) if os.path.exists(f"{f}/results.csv")]
    if g:
        r = pd.concat([pd.read_csv(f"{f}/results.csv") for f in g])
        print("runs:", g)
        r = r[r.target.isin(["g09", "g58", "g65", "wc1"])]
        print(r.pivot_table(index="split", columns="target", values="r2").round(4).to_string())
        print("mean over libraries:", r.groupby(["target", "split"]).r2.mean().groupby("target").mean().round(4).to_dict())
        for f in g:
            if os.path.exists(f"{f}/preds.npz"):
                sl += gnn_shortlists(f, t, dens)
    if sl:
        s = pd.DataFrame(sl)
        os.makedirs(f"{a.results}/diagnostics", exist_ok=True)
        s.to_csv(f"{a.results}/diagnostics/library_shortlists.csv", index=False)
        q = s[s.fraction == 0.05].copy()
        q["recovery"] = q.hits / q.k
        tot = q.groupby(["run", "target", "unit", "featureset", "seed"]).agg(places=("k", "sum"), hits=("hits", "sum"),
                                                                           recovery=("recovery", "mean"), shortfall=("shortfall", "mean"))
        print("\n################ top-5% shortlists: hits summed over groups; recovery and shortfall averaged over groups; mean over seeds")
        print(tot.groupby(["run", "target", "unit", "featureset"]).mean().round(4).to_string())
        noo = q[~q.split.str.contains("Ottawa")].groupby(["run", "target", "unit", "featureset", "seed"])[["k", "hits"]].sum()
        print("\n-- the same without Ottawa")
        print(noo.groupby(["run", "target", "unit", "featureset"]).mean().round(1).to_string())


if __name__ == "__main__":
    main()
