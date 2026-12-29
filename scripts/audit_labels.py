"""
Audit the Kou et al. label tables (six files: landfill / purification / storage, each g and v;
file names may use spaces or underscores).
Read-only. Checks: headers, NaNs, negatives, name overlap with the geometry table, physical sanity
(uptake increases with pressure at fixed T; lower at 338 K than at 298 K for comparable P), and the
volumetric-vs-gravimetric unit relation  v = g * density * 22.414  (g in mmol/g, v in cm3(STP)/cm3).

Usage , from project root:
  uv run python scripts/audit_labels.py data/raw/kou2026_figshare29937104/tables
"""
import os, re, sys, glob
import numpy as np, pandas as pd

STP = 22.414  # cm3(STP) per mmol


def norm(path):
    """Normalized stem: spaces/underscores collapsed to '_', lowercase (raw filenames are never renamed)."""
    return re.sub(r"[\s_]+", "_", os.path.basename(path)[:-4].strip()).lower()


def main(tables):
    files = sorted(glob.glob(os.path.join(tables, "*.csv")))
    print("csv files found:")
    for f in files:
        print("  ", os.path.basename(f))
    gfiles = [f for f in files if "geometric" in norm(f)]
    if not gfiles:
        raise SystemExit("no file with 'geometric' in its name found in " + tables)
    geom = pd.read_csv(gfiles[0])
    print("geometry file:", os.path.basename(gfiles[0]))
    gnames = set(geom.iloc[:, 0])
    wide = None
    print(f"geometry table: {len(geom)} rows")
    for p in files:
        base = norm(p)
        m = re.search(r"_(g|v)$", base)
        if not m:
            print(f"- skipping {os.path.basename(p)} (name does not end in g or v)")
            continue
        df = pd.read_csv(p)
        name = df.columns[0]
        vals = df.columns[1:]
        print(f"\n== {os.path.basename(p)}: {len(df)} rows; id column '{name}'; value columns {list(vals)}")
        print("   unique ids:", df[name].nunique(), "| overlap with geometry:", len(set(df[name]) & gnames),
              "| NaN cells:", int(df[vals].isna().sum().sum()), "| negative cells:", int((df[vals] < 0).sum().sum()))
        print("   min/median/max per column:", {c: (round(df[c].min(), 4), round(df[c].median(), 4), round(df[c].max(), 4)) for c in vals})
        d2 = df.rename(columns={name: "name", **{c: f"{m.group(1)}@{c}" for c in vals}})
        wide = d2 if wide is None else wide.merge(d2, on="name", how="outer")
    if wide is None:
        print("no label files found")
        return
    print("\nmerged label table:", wide.shape, "| rows with any NaN:", int(wide.isna().any(axis=1).sum()))

    g = {c: c.split("@")[1] for c in wide.columns if c.startswith("g@")}
    print("\n-- physical sanity (gravimetric) --")
    P298 = [p for p in ("0.9", "5.8", "9", "65") if f"g@{p}" in wide]
    for lo, hi in zip(P298, P298[1:]):
        bad = (wide[f"g@{lo}"] > wide[f"g@{hi}"] + 1e-9)
        print(f"298 K: uptake({lo} bar) <= uptake({hi} bar) violated in {int(bad.sum())} rows")
    if "g@0.01" in wide and "g@4.4" in wide:
        print(f"338 K: uptake(0.01) <= uptake(4.4) violated in {int((wide['g@0.01'] > wide['g@4.4'] + 1e-9).sum())} rows")
    if "g@4.4" in wide and "g@5.8" in wide:
        print(f"uptake(4.4 bar, 338 K) <= uptake(5.8 bar, 298 K) violated in {int((wide['g@4.4'] > wide['g@5.8'] + 1e-9).sum())} rows")

    print("\n-- volumetric vs gravimetric (expect ratio ~1 if v = g*density*22.414) --")
    dens = geom.set_index(geom.columns[0])["Density"]
    w = wide.set_index("name")
    for c in [c for c in wide.columns if c.startswith("v@")]:
        gc = "g@" + c.split("@")[1]
        if gc not in w:
            continue
        ratio = (w[c] / (w[gc] * dens.reindex(w.index) * STP)).replace([np.inf, -np.inf], np.nan).dropna()
        ratio = ratio[w[gc].reindex(ratio.index) > 1e-3]
        print(f"{c}: ratio quantiles 1%/50%/99% = {ratio.quantile(.01):.3f} / {ratio.median():.3f} / {ratio.quantile(.99):.3f}  (n={len(ratio)})")

    print("\n-- working capacities (gravimetric, mmol/g) --")
    for hi, lo, tag in (("65", "5.8", "PSA1 65->5.8 bar"), ("9", "0.9", "PSA2 9->0.9 bar")):
        if f"g@{hi}" in w and f"g@{lo}" in w:
            wc = w[f"g@{hi}"] - w[f"g@{lo}"]
            print(f"{tag}: min {wc.min():.3f}  median {wc.median():.3f}  max {wc.max():.3f}  negative: {int((wc < 0).sum())}")


if __name__ == "__main__":
    main(sys.argv[1])
