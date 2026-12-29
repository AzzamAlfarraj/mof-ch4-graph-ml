"""Read-only check of the published uptakes. Trains nothing. Section C gives Table S5, bottom.
A  raw files: headers, rows, names, joins.   B  uptake at 5.8 bar against 9 bar.
C  gain of real over shuffled GI, from SAVED predictions, on structures with and without the inversion.
Usage, from the project root: uv run python scripts/label_check.py . results/label_check"""
import glob, hashlib, json, os, re, sys, tarfile
import numpy as np, pandas as pd
proj, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(proj, "src"))
from mofspec.experiment import load_tables, norm, PMAP
from mofspec.splits import canonical_name, family, library
os.makedirs(out, exist_ok=True)
rep = open(os.path.join(out, "label_check.txt"), "w")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); rep.write(s + "\n")
T = os.path.join(proj, "data/raw/kou2026_figshare29937104/tables")
files = sorted(glob.glob(os.path.join(T, "*.csv")))

say("== A. raw files")
raw = {}
for f in files:
    b = norm(f); h = hashlib.sha256(open(f, "rb").read()).hexdigest()[:16]
    if re.search(r"_(g|v)$", b):
        d = pd.read_csv(f); n = d.columns[0]; raw[b] = d
        say(os.path.basename(f), "| sha256", h, "| rows", len(d), "| header", list(d.columns))
        say("   first row", d.iloc[0].tolist(), "| unique names", d[n].nunique(),
            "| unique after normalising", d[n].map(canonical_name).nunique(), "| NaN", int(d.iloc[:, 1:].isna().sum().sum()))
        say("   medians", {c: round(float(d[c].median()), 4) for c in d.columns[1:] if pd.api.types.is_numeric_dtype(d[c])})
    else:
        say(os.path.basename(f), "| sha256", h, "| columns", len(pd.read_csv(f, nrows=2, encoding="utf-8-sig").columns))
w = None; order = []
for b, d in raw.items():
    if b.endswith("_g"):
        order.append(d.iloc[:, 0].astype(str).values)
        ren = {c: PMAP[str(c).strip()] for c in d.columns[1:] if str(c).strip() in PMAP}
        x = d.rename(columns={d.columns[0]: "name", **ren})[["name"] + list(ren.values())]
        say("  ", b, "columns used as", ren)
        w = x if w is None else w.merge(x, on="name", validate="one_to_one")
say("joined by exact raw name:", len(w), "| same row order in all three files:",
    all(len(o) == len(order[0]) and (o == order[0]).all() for o in order))
p = load_tables(T); m = p[["name", "g09", "g58", "g9", "g65", "Density", "PLD", "LCD", "Vf"]].merge(w, on="name", suffixes=("", "_raw"))
say("labels used by the pipeline:", len(p), "| identical to the raw values:",
    all(bool(np.array_equal(m[c].values, m[c + "_raw"].values)) for c in ("g09", "g58", "g9", "g65")))

say("\n== B. 5.8 bar against 9 bar (both 298 K)")
w["library"] = w.name.map(canonical_name).map(library); w["key"] = w.name.map(canonical_name)
w["inv"] = w.g58 > w.g9 + 1e-9
say("uptake(5.8) > uptake(9):", int(w.inv.sum()), "of", len(w))
r = w.g58 / w.g9.clip(lower=1e-9)
say("ratio 5.8/9, quantiles 1,10,25,50,75,90,99%:", r.quantile([.01, .1, .25, .5, .75, .9, .99]).round(3).tolist(),
    "  (a normal isotherm lies between 0.644 and 1)")
for c in (.02, .05, .1, .25, .5): say(f"   5.8 exceeds 9 by more than {c:.0%}:", int((r > 1 + c).sum()))
for lo, hi in (("g09", "g9"), ("g09", "g58"), ("g58", "g65"), ("g9", "g65"), ("g001", "g44"), ("g44", "g58"), ("g44", "g9"), ("g09", "g44")):
    if lo in w and hi in w: say(f"   {lo} > {hi}:", int((w[lo] > w[hi] + 1e-9).sum()))
t = w.assign(r=r).groupby("library").agg(n=("inv", "size"), share_inverted=("inv", "mean"), median_ratio=("r", "median")); say(t.round(3).to_string())
z = w.merge(p[["name", "PLD", "LCD", "Vf", "Density", "SAg"]], on="name").assign(r=lambda d: d.g58 / d.g9.clip(lower=1e-9))
for c, bins in (("PLD", [0, 2, 3, 3.72, 5, 7, 10, 1e9]), ("LCD", [0, 4, 5, 6, 8, 12, 1e9]), ("Vf", [-1, 0, .1, .3, .5, .7, 2])):
    say(z.groupby(pd.cut(z[c], bins, include_lowest=True), observed=True).agg(n=("inv", "size"), share_inverted=("inv", "mean"), median_ratio=("r", "median")).round(3).to_string())
cols = [c for c in ("g001", "g09", "g58", "g44", "g9", "g65") if c in w]
say("rank correlations between conditions"); say(w[cols].corr("spearman").round(2).to_string())
say("medians (mmol/g):", w[cols].median().round(3).to_dict())
say("20 largest inversions"); say(z[z.inv].assign(diff=z.g58 - z.g9).nlargest(20, "diff")[["name", "g001", "g09", "g44", "g58", "g9", "g65", "PLD", "LCD", "Density"]].round(3).to_string())

say("\n== C. saved predictions: real against shuffled GI, scored on two parts of each test group")
inv = w.set_index("key").inv; GI, PE = "G+C+B+D+ALL+T", "G+C+B+GIperm"
for tag, pre in (("hgb_g14_conf", "lofo_"), ("hgb_library", "lolo_")):
    runs = [d for d in sorted(glob.glob(os.path.join(proj, "results/confirm", "*_" + tag))) if len(glob.glob(d + "/preds_seed*.npz")) >= 5]
    if not runs: say(tag, ": no finished run with saved predictions found"); continue
    run = runs[-1]; key = pd.read_csv(run + "/keys.csv.gz").key.values; iv = inv.reindex(key).values
    say("run", os.path.basename(run), "| structures", len(key), "| not matched", int(pd.isna(iv).sum())); iv = iv.astype(bool); rows = []
    for f in sorted(glob.glob(run + "/preds_seed*.npz")):
        N = np.load(f)
        for k in [k for k in N.files if k.startswith("idx|" + pre)]:
            _, s, tg = k.split("|")
            if tg not in ("g09", "g58") or f"p|{s}|{tg}|{PE}" not in N.files: continue
            y = N[f"y|{s}|{tg}"].astype(float); a = iv[N[k]]
            for part, q in (("all", np.ones(len(y), bool)), ("normal", ~a), ("inverted", a)):
                if q.sum() < 50: continue
                e = {v: np.mean((y[q] - N[f"p|{s}|{tg}|{v}"][q]) ** 2) for v in (GI, PE)}; sv = y[q].var()
                rows.append(dict(split=s, target=tg, part=part, n=int(q.sum()), dr2=(e[PE] - e[GI]) / sv, r2_perm=1 - e[PE] / sv,
                                 r2_gi=1 - e[GI] / sv, drmse=100 * (np.sqrt(e[GI] / e[PE]) - 1)))
    x = pd.DataFrame(rows).groupby(["target", "part", "split"]).mean(); x.to_csv(os.path.join(out, f"gain_by_part_{tag}.csv"))
    say(x.groupby(["target", "part"]).agg(groups=("n", "size"), wins=("dr2", lambda v: int((v > 0).sum())), mean_dr2=("dr2", "mean"), median_dr2=("dr2", "median"),
        r2_perm=("r2_perm", "mean"), r2_gi=("r2_gi", "mean"), rmse_change_pct=("drmse", "mean")).round(3).to_string())
rep.close()
