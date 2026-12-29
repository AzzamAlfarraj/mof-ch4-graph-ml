"""Shared experiment machinery: label/feature loading, feature groups, splits, metrics, feature-set ladder.
Used by scripts/run_nested_models.py and scripts/robustness_models.py."""
import os, re, glob
import re
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from mofspec.splits import family, library, topology, canonical_name

GEOM_ALL = ["UC_V", "Density", "ASA", "SAv", "SAg", "AVA", "Vf", "Vg", "POAVA", "POVf", "POVg", "LCD", "PLD", "DFSP"]
GEOM_INT = ["Density", "SAv", "SAg", "Vf", "Vg", "POVf", "POVg", "LCD", "PLD", "DFSP"]
DEG = ["deg_mean", "deg_std", "frac_deg1", "frac_deg2", "frac_deg3", "frac_deg4", "frac_deg5p"]
TOPOS = ["pcu", "fsc", "nbo", "pts", "sra"]
SPEC_PREFIX = {"S": "", "Sc": "c_", "We": "we_", "Wd": "wd_", "LJ": "lj_"}
PMAP = {"0.01": "g001", "0.9": "g09", "4.4": "g44", "5.8": "g58", "9": "g9", "65": "g65"}


def norm(path):
    return re.sub(r"[\s_]+", "_", os.path.basename(path)[:-4].strip()).lower()


def spectral_cols(cols, prefix=""):
    pat = re.compile(r"^" + re.escape(prefix) + r"(moment\d|std|heat_t[\d.]+|q\d+|max_eig|frac_low_[\d.]+)$")
    return [c for c in cols if pat.match(c)]


def load_tables(tables):
    files = sorted(glob.glob(os.path.join(tables, "*.csv")))
    geom = pd.read_csv([f for f in files if "geometric" in norm(f)][0])
    geom = geom.rename(columns={geom.columns[0]: "name"})
    lab = None
    for f in files:
        if norm(f).endswith("_g"):
            df = pd.read_csv(f)
            df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]
            ren = {c: PMAP[str(c).strip()] for c in df.columns[1:] if str(c).strip() in PMAP}
            df = df.rename(columns={df.columns[0]: "name", **ren})[["name"] + list(ren.values())]
            lab = df if lab is None else lab.merge(df, on="name")
    lab["key"] = lab.name.map(canonical_name)
    geom["key"] = geom.name.map(canonical_name)
    d = lab.merge(geom.drop(columns="name"), on="key")
    if "g65" in d and "g58" in d:
        d["wc1"] = d.g65 - d.g58
        d = d[(d.wc1 >= 0) & (d.g65 >= 0.01)]
    if "g9" in d and "g09" in d:
        d["wc2"] = d.g9 - d.g09
    return d


def load(tables, graph, bonds=None, quick=0, rac=None):
    d = load_tables(tables)
    g = pd.read_csv(graph)
    g = g[g.status == "ok"].copy()
    g["key"] = g.name.map(canonical_name)
    g = g.drop(columns="name").drop_duplicates("key")
    groups = {k: spectral_cols(g.columns, p) for k, p in SPEC_PREFIX.items()}
    groups["C"] = [c for c in g.columns if c.startswith("comp_")]
    groups["L"] = [c for c in g.columns if c.startswith("leg_")]
    groups["Nc"] = ["meta_n_atoms"] if "meta_n_atoms" in g else []
    keep = sum(groups.values(), []) + DEG
    n0 = len(d)
    d = d.merge(g[["key"] + keep], on="key")
    groups["B"], groups["T"] = [], []
    if bonds:
        b = pd.read_csv(bonds)
        b = b[b.status == "ok"].copy()
        b["key"] = b.name.map(canonical_name)
        b = b.drop(columns="name").drop_duplicates("key")
        bt = [c for c in b.columns if c.startswith("bt_")]
        ti = [c for c in b.columns if c.startswith("ti_")]
        d = d.merge(b[["key"] + bt + ti], on="key", how="left")
        groups["B"], groups["T"] = bt, ti
    groups["R"] = []
    if rac:
        rc = pd.read_csv(rac, encoding="utf-8-sig")
        rc = rc.rename(columns={rc.columns[0]: "name", **{c: f"rac:{c}" for c in rc.columns[1:]}})
        rc["key"] = rc.name.map(canonical_name)
        rcols = [c for c in rc.columns if c.startswith("rac:")]
        d = d.merge(rc[["key"] + rcols].drop_duplicates("key"), on="key", how="left")
        groups["R"] = rcols
    print(f"graph rows ok: {len(g)}; unmatched graph rows: {len(set(g.key) - set(d.key))}")
    print(f"labels+geometry: {n0}; with ok graph features: {len(d)}; group sizes: "
          + ", ".join(f"{k}={len(v)}" for k, v in groups.items()), flush=True)
    const = [c for v in groups.values() for c in v if d[c].notna().any() and d[c].std() < 1e-10]
    if const:
        print("dropping near-constant columns:", const)
    groups = {k: [c for c in v if c not in const] for k, v in groups.items()}
    rng = np.random.default_rng(0)
    allcols = [c for k in ("S", "Sc", "We", "Wd", "LJ") for c in groups[k]]
    nn = max(len(groups["S"]), len(allcols), 16)               # null-feature controls
    d = pd.concat([d, pd.DataFrame(rng.normal(size=(len(d), nn)), columns=[f"null{i}" for i in range(nn)],
                                   index=d.index)], axis=1).copy()
    d["family"] = d.name.map(family)
    d["topo"] = d.name.map(topology)
    d["library"] = d.key.map(library)
    if quick:
        d = d.sample(min(quick, len(d)), random_state=0)
    d = d.reset_index(drop=True)
    d.attrs["groups"] = groups
    return d


def drop_key_prefix(d, prefix):
    """Remove every structure whose canonical name starts with prefix (e.g. 'm29_'), from training and test alike."""
    out = d[~d.key.str.startswith(prefix)].reset_index(drop=True)
    out.attrs = d.attrs
    print(f"dropped {len(d) - len(out)} structures whose name starts with {prefix}", flush=True)
    return out


def splits(d, seeds, libraries=False):
    """libraries=True adds the leave-one-library-out splits (lolo_*) after the usual ones, which stay unchanged."""
    idx = np.arange(len(d))
    for s in range(seeds):
        tr, te = train_test_split(idx, test_size=0.2, random_state=s)
        yield f"random_s{s}", "random", tr, te
    for f in sorted(d.family.unique()):
        te = idx[(d.family == f).values]
        if len(te) >= 200:
            yield f"lofo_{f}", "leave_family_out", idx[(d.family != f).values], te
    for t in TOPOS:
        m = ((d.family == "Ottawa") & (d.topo == t)).values
        if m.sum() >= 200:
            yield f"lotopo_{t}", "leave_topology_out", idx[~m], idx[m]
    if libraries:
        for f in sorted(d.library.unique()):
            te = idx[(d.library == f).values]
            if len(te) >= 200:
                yield f"lolo_{f}", "leave_library_out", idx[(d.library != f).values], te


def metrics(y, p):
    k = max(1, int(0.05 * len(y)))
    top_true = set(np.argsort(-y)[:k])
    top_pred = set(np.argsort(-p)[:k])
    return dict(r2=r2_score(y, p), rmse=mean_squared_error(y, p) ** 0.5, mae=mean_absolute_error(y, p),
                top5_overlap=len(top_true & top_pred) / k)


STP = 22.414  # cm3(STP) per mmol; audit showed v = g * Density * 22.414 exactly for every label file


def metrics_v(y, p, density):
    """Volumetric metrics (cm3 STP / cm3) derived from gravimetric labels/predictions with the known density."""
    f = density * STP
    return {f"{k}_v": v for k, v in metrics(y * f, p * f).items()}


def feature_sets(d, geomset):
    g = d.attrs["groups"]
    G = GEOM_INT if geomset == "intensive" else GEOM_ALL
    C, B = g["C"], g["B"]
    nulls = [c for c in d.columns if c.startswith("null")]
    allw = [c for k in ("S", "Sc", "We", "Wd", "LJ") for c in g[k]]
    nS, nA = max(len(g["S"]), 16), max(len(allw), 16)
    base = G + C + B
    tag = "G+C+B" if B else "G+C"
    sets = {"G": G, "G+N": G + nulls[:nS], "G+C": G + C, "G+C+D": G + C + DEG}
    if g["Nc"]:
        sets["G+C+Nc"] = G + C + g["Nc"]
    if B:
        sets.update({"G+C+B": base, "G+C+B+D": base + DEG})
    for k in ("S", "Sc", "We", "Wd", "LJ", "L"):
        if g[k]:
            sets[f"{tag}+{k}"] = base + g[k]
    core = [c for k in ("S", "Sc") for c in g[k]]
    sets[f"{tag}+D+S+Sc"] = base + DEG + core
    sets[f"{tag}+D+ALL"] = base + DEG + allw
    if g["L"]:
        sets[f"{tag}+D+ALL+L"] = base + DEG + allw + g["L"]
    sets[f"{tag}+D+N(ALL)"] = base + DEG + nulls[:nA]
    if B:
        sets["G+C+D+ALL"] = G + C + DEG + allw
    # geometry-free sets: can chemistry + graph descriptors replace Zeo++ geometry?
    graph = DEG + allw + g["T"]
    sets.update({"C": C, "D+ALL+T": graph})
    if B:
        sets.update({"C+B": C + B, "C+B+D+ALL": C + B + DEG + allw, "B+D+ALL+T": B + graph})
        if g["T"]:
            sets.update({"C+B+T": C + B + g["T"], "C+B+D+ALL+T": C + B + graph})
    if g["T"]:
        sets["G+C+T"] = G + C + g["T"]
        if B:
            sets["G+C+B+T"] = base + g["T"]
        sets[f"{tag}+D+ALL+T"] = base + DEG + allw + g["T"]
    return sets




# ---------------------------------------------------------------- confirmatory design ----------------------------
LOCAL_HEAT = {"": ("0.5", "1.0"), "c_": ("0.05", "0.1"), "we_": ("0.05", "0.1"), "wd_": ("0.1", "0.25"), "lj_": ("0.05", "0.1")}
TI_LOCAL = ["ti_M1", "ti_F", "ti_M2", "ti_M2_per_bond", "ti_randic", "ti_randic_m1", "ti_harmonic", "ti_sum_conn",
            "ti_abc", "ti_ga"]


def gi_columns(g, no_lj=False):
    ops = ("S", "Sc", "We", "Wd") if no_lj else ("S", "Sc", "We", "Wd", "LJ")
    return DEG + [c for k in ops for c in g[k]] + g["T"]


def gi_local_columns(g):
    """Walk-local part of GI: degree statistics, moments/std and the two smallest-t heat traces of each operator, and
    the degree-based topological indices (Prop. 4: moments up to order 4 count closed walks of length <= 4)."""
    loc = set(DEG) | set(TI_LOCAL)
    for p, ts in LOCAL_HEAT.items():
        loc |= {f"{p}moment{i}" for i in (1, 2, 3, 4)} | {f"{p}std"} | {f"{p}heat_t{t}" for t in ts}
    return [c for c in gi_columns(g) if c in loc]


def add_permuted_gi(d, seed):
    """Null control: the whole GI block with its rows permuted jointly (marginals and within-block correlations kept,
    link to each MOF removed). One fixed permutation per seed."""
    cols = gi_columns(d.attrs["groups"])
    perm = np.random.default_rng(10_000 + seed).permutation(len(d))
    pv = pd.DataFrame(d[cols].values[perm], columns=[f"perm:{c}" for c in cols], index=d.index)
    keep = [c for c in d.columns if not c.startswith("perm:")]
    out = pd.concat([d[keep], pv], axis=1)
    out.attrs = d.attrs
    return out


def is_step(c):
    """step-like spectral summaries: quantiles and the fraction of eigenvalues below 0.1 (P3c: no convergence rate)"""
    return bool(re.search(r"(^|_)q\d+$", c)) or c.endswith("frac_low_0.1")


def add_rac_per_atom(d):
    """RACs of Kou et al. are unit-cell sums; per-atom variant = RAC / atoms per cell (sensitivity analysis)."""
    g = d.attrs["groups"]
    if not g.get("R"):
        return d
    n = d["meta_n_atoms"].astype(float).values[:, None]
    pa = pd.DataFrame(d[g["R"]].values / n, columns=[c.replace("rac:", "racpa:") for c in g["R"]], index=d.index)
    out = pd.concat([d[[c for c in d.columns if not c.startswith("racpa:")]], pa], axis=1)
    out.attrs = d.attrs
    out.attrs["groups"] = dict(g, Rpa=list(pa.columns))
    return out


def confirm_sets(d, geomset):
    g = d.attrs["groups"]
    G = GEOM_INT if geomset == "intensive" else GEOM_ALL
    C, B, R = g["C"], g["B"], g["R"]
    GI, loc = gi_columns(g), gi_local_columns(g)
    nonloc = [c for c in GI if c not in set(loc)]
    perm = [c for c in d.columns if c.startswith("perm:")]
    sets = {"G": G, "G+C": G + C, "G+C+B": G + C + B, "G+C+GI": G + C + GI, "G+C+B+D+ALL+T": G + C + B + GI,
            "G+C+B+GIperm": G + C + B + perm, "G+C+B+D": G + C + B + DEG,
            "G+C+B+GI-noLJ": G + C + B + gi_columns(g, no_lj=True),
            "G+C+B+GIlocal": G + C + B + loc, "G+C+B+GInonlocal": G + C + B + nonloc}
    if R:
        sets.update({"G+R": G + R, "G+R+GI": G + R + GI, "G+C+B+R": G + C + B + R})
    if g.get("Rpa"):
        sets.update({"G+Rpa": G + g["Rpa"], "G+Rpa+GI": G + g["Rpa"] + GI})
    nostep = [c for c in GI if not is_step(c)]
    nl_nostep = [c for c in nonloc if not is_step(c)]
    sets.update({
        "C+B+D+ALL+T": C + B + GI,
        "G+C+B+GI-nostep": G + C + B + nostep,
        "G+C+B+GInonlocal-nostep": G + C + B + nl_nostep,
        "G+C+B+GInonlocal-noheat": G + C + B + [c for c in nonloc if "heat_t" not in c],
        "G+C+B+GInonlocal-nocs": G + C + B + [c for c in nonloc if not c.startswith(("ti_cs", "ti_td"))],
        "G+C+B+GInonlocal-noquant": G + C + B + [c for c in nonloc if not re.search(r"(^|_)q\d+$", c)],
    })
    return sets
