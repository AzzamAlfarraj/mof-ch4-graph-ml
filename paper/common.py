"""Shared settings and data loading for make_figures.py and make_tables.py. Everything is read from results/."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "paper" / "output"

# names of the feature sets in the code: conventional descriptors, with graph descriptors (GD), with shuffled GD
REF, GD, SHUFFLED = "G+C+B", "G+C+B+D+ALL+T", "G+C+B+GIperm"
PRESSURE = {"g58": "5.8 bar", "g09": "0.9 bar"}
FAMILIES = ["Ottawa", "other", "NW", "irmof", "ddmof", "tobacco_like"]
LIBRARIES = ["Ottawa", "NW", "linker", "cuf", "experimental", "syn", "ddmof", "node_edge", "pmof"]
LABEL = {"node_edge": "node–edge", "tobacco_like": "ToBaCCo-like"}
TRIO, DUO = "LightGBM+MLP+GNN", "LightGBM+MLP"


def label(name):
    return LABEL.get(name, name)


def newest(pattern):
    """Newest file that matches the pattern and holds more than a few rows (a first launch was stopped and left a stub)."""
    files = [f for f in sorted(RESULTS.glob(pattern)) if f.stat().st_size > 2000]
    if not files:
        raise SystemExit(f"NOT FOUND: results/{pattern}")
    return files[-1]


def read(pattern):
    return pd.read_csv(newest(pattern))


def run(tag):
    """Scores of one run of the tabular models: one row per seed, split, uptake and feature set."""
    return read(f"confirm/*_{tag}/results.csv")


def library_runs():
    return {"LightGBM": run("lgbm_library"), "MLP": run("mlp_lib9"), "XGBoost": run("xgb_lib9"), "HGB": run("hgb_library"),
            "Random forest": run("rf_lib9"), "Extra trees": run("et_lib9")}


def gnn_run():
    files = sorted(RESULTS.glob("gnn/*_gnn3_s?/results.csv"))
    assert len(files) == 5, f"expected 5 GNN runs, found {len(files)}"
    return pd.concat([pd.read_csv(f) for f in files])


def sources():
    """Experiment on the number of training sources: all rows, and the part at 4,000 structures."""
    v = read("variety/*_hgb_variety_lib9/results.csv")
    v = v[v.target.isin(list(PRESSURE))]
    return v, v[(v.kind == "core") & (v.n_train == 4000)]


def relative_to_one(core):
    """RMSE of every training set at 4,000 structures, and its distance to the test library, in percent of the average single library."""
    e = core[core.featureset == GD].groupby(["target", "test_library", "k", "sources"]).rmse.mean().reset_index()
    d = read("diagnostics/why_*/B_distances.csv")
    d = d[d.space == GD].groupby(["test_library", "k", "sources"]).distance.mean().reset_index()
    x = e.merge(d, on=["test_library", "k", "sources"])
    one = x[x.k == 1].groupby(["target", "test_library"])[["rmse", "distance"]].mean()
    x = x.join(one, on=["target", "test_library"], rsuffix="_one")
    return x.assign(error=100 * x.rmse / x.rmse_one, dist=100 * x.distance / x.distance_one)


def ci95(x):
    """half width of the 95 % t interval of the mean"""
    return student_t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / len(x) ** 0.5


def gain(runs, a, b, prefix, targets=tuple(PRESSURE)):
    """Gain in R2 of feature set a over b in the test groups whose split name starts with prefix. Seeds are averaged first."""
    q = runs[runs.split.str.startswith(prefix) & runs.target.isin(targets)]
    r2 = q.groupby(["target", "split", "featureset"]).r2.mean().unstack()
    e = q.pivot_table(index=["target", "split", "seed"], columns="featureset", values="rmse")
    change = (100 * (e[a] / e[b] - 1)).groupby("target").mean()
    out = {}
    for t in targets:
        d = r2.loc[t][a] - r2.loc[t][b]
        out[t] = dict(r2_b=r2.loc[t][b].mean(), r2_a=r2.loc[t][a].mean(), mean=d.mean(), median=d.median(),
                      improved=f"{int((d > 0).sum())}/{len(d)}", rmse_change=change[t])
    return out
