"""
More training data, or more variety? (exploratory; design fixed in docs/decisions.md, 2026-12-25, before launch)

Training sets are drawn from seven source libraries (mofspec.splits.library). At a fixed total size N they hold MOFs of
k = 1, 2, 3 or 6 libraries in equal shares (all subsets of that size). Every model is then tested on every library it did
not see, always the complete library; pmof and node_edge are never used for training. "Large" sets with one library
(up to all of Ottawa) or six show what sheer quantity does. Per repeat, each library has one random order and all sets
use its first MOFs, so smaller sets are contained in larger ones and all sets share the same MOFs. The model seed is fixed.
Test MOFs are never used for any choice (HGB stops early on 10% of its own training MOFs).

Usage , from project root:
  OMP_NUM_THREADS=18 uv run python scripts/variety_models.py --tables <tables> --graph <spectral> --bonds <bonds> \
      [--targets g09,g58] [--sizes 1000,2000,4000] [--ks 1,2,3,6] [--large Ottawa:16000,...] [--repeats 0,1,2,3,4] [--tag ...]
Writes results/variety/<timestamp>_<tag>/: results.csv (one row per training set, target, feature set and test library),
config.json, keys.csv.gz, order.npz (the random orders) and, for the first repeat, preds/*.npy (float32; rows in rows_*.npy)
"""
import os, json, time, argparse, datetime, subprocess
from itertools import combinations
import numpy as np, pandas as pd
from mofspec.experiment import load, metrics, metrics_v, confirm_sets
from mofspec.models import fit_predict

POOL = ["Ottawa", "NW", "linker", "cuf", "experimental", "syn", "ddmof"]
LARGE = "Ottawa:16000,Ottawa:64000,Ottawa:all,NW:16000,linker:16000,mix6:24000"


def shares(n, k):
    """n split into k nearly equal whole numbers"""
    return [n // k + (1 if i < n % k else 0) for i in range(k)]


def training_sets(sizes, ks, large, avail):
    out = [(s, n, "core") for n in sizes for k in ks for s in combinations(POOL, k)]
    for item in [x for x in large.split(",") if x]:
        name, n = item.split(":")
        if name == "mix6":
            out += [(s, int(n), "large") for s in combinations(POOL, 6)]
        else:
            out.append(((name,), avail[name] if n == "all" else int(n), "large"))
    for s, n, _ in out:
        for lib, m in zip(s, shares(n, len(s))):
            assert m <= avail[lib], f"{lib} has {avail[lib]} MOFs, {m} wanted"
    return out


def usable(x, least=20):
    """Columns with a value for at least 20 training MOFs. Some bond types never occur in a small training set, so their
    bond-length columns are empty there and scikit-learn stops with an error. HGB needs 20 MOFs in every leaf, so a column
    filled for fewer than 20 can never be used in a split: leaving it out does not change the model."""
    return np.flatnonzero(np.isfinite(x).sum(0) >= least)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", required=True)
    ap.add_argument("--graph", required=True)
    ap.add_argument("--bonds", required=True)
    ap.add_argument("--targets", default="g09,g58")
    ap.add_argument("--sets", default="G+C+B,G+C+B+D+ALL+T")
    ap.add_argument("--sizes", default="1000,2000,4000")
    ap.add_argument("--ks", default="1,2,3,6")
    ap.add_argument("--large", default=LARGE)
    ap.add_argument("--repeats", default="0,1,2,3,4")
    ap.add_argument("--out", default="results/variety")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    d = load(a.tables, a.graph, a.bonds)
    allsets = confirm_sets(d, "all")
    sets = {s: allsets[s] for s in a.sets.split(",")}
    X = {s: d[c].values.astype(float) for s, c in sets.items()}
    lib = d.library.values
    rows_of = {l: np.flatnonzero(lib == l) for l in sorted(set(lib))}
    avail = {l: len(r) for l, r in rows_of.items()}
    targets, repeats = a.targets.split(","), [int(r) for r in a.repeats.split(",")]
    for t in targets:
        assert np.isfinite(d[t].values.astype(float)).all(), f"{t} has missing labels"
    todo = training_sets([int(n) for n in a.sizes.split(",")], [int(k) for k in a.ks.split(",")], a.large, avail)
    run = os.path.join(a.out, datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S") + (f"_{a.tag}" if a.tag else ""))
    os.makedirs(os.path.join(run, "preds"))
    d[["key", "library"]].to_csv(os.path.join(run, "keys.csv.gz"), index=False)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        commit = "unknown"
    n_fits = len(todo) * len(targets) * len(sets) * len(repeats)
    json.dump(dict(args=vars(a), n_rows=len(d), libraries=avail, sets={k: len(v) for k, v in sets.items()},
                   n_training_sets=len(todo), n_fits=n_fits, git_commit=commit),
              open(os.path.join(run, "config.json"), "w"), indent=2)
    print(f"libraries {avail}\n{len(todo)} training sets per repeat, {n_fits} fits in all", flush=True)
    order = {r: {l: np.random.default_rng([r, i]).permutation(rows_of[l]) for i, l in enumerate(POOL)} for r in repeats}
    np.savez_compressed(os.path.join(run, "order.npz"), **{f"{r}|{l}": o.astype(np.int32) for r in repeats for l, o in order[r].items()})
    dens, out, first, done, t_all = d.Density.values, os.path.join(run, "results.csv"), True, 0, time.time()
    for r in repeats:
        for s, n, kind in todo:
            tr = np.concatenate([order[r][l][:m] for l, m in zip(s, shares(n, len(s)))])
            te = np.flatnonzero(~np.isin(lib, s))
            tests = [(l, np.flatnonzero(lib[te] == l)) for l in rows_of if l not in s]
            name = "+".join(s)
            if r == repeats[0]:
                np.save(os.path.join(run, "preds", f"rows_{name}.npy"), te.astype(np.int32))
            block = []
            for t in targets:
                y = d[t].values.astype(float)
                for fs in sets:
                    t0 = time.time()
                    c = usable(X[fs][tr])
                    p, n_iter = fit_predict("hgb", X[fs][:, c], y, tr, te, seed=0)
                    sec = round(time.time() - t0, 2)
                    if r == repeats[0]:
                        np.save(os.path.join(run, "preds", f"{name}_{n}_{t}_{fs}.npy"), p.astype(np.float32))
                    for l, i in tests:
                        row = dict(repeat=r, kind=kind, sources=name, k=len(s), n_train=len(tr), target=t, featureset=fs,
                                   test_library=l, n_test=len(i), n_columns=len(c), n_iter=n_iter, seconds=sec)
                        row.update(metrics(y[te][i], p[i]))
                        row.update(metrics_v(y[te][i], p[i], dens[te][i]))
                        block.append(row)
                    done += 1
            pd.DataFrame(block).to_csv(out, mode="a", header=first, index=False)
            first = False
            if done % 100 < len(targets) * len(sets):
                el = time.time() - t_all
                print(f"[{el:.0f}s] {done}/{n_fits} fits, about {el / done * (n_fits - done) / 3600:.1f} h left", flush=True)
    print("results:", out)


if __name__ == "__main__":
    main()
