"""
Equal, small search over settings for LightGBM, the MLP and the GNN (exploratory; fixed in docs/decisions.md, 2026-12-26).

Rule: the settings used for a test library are chosen without any score on that library. For every pair of libraries (a, b) a model is
trained on the other seven and scored on both. The settings for test library a are those with the lowest error on b, relative to
the paper's settings and averaged over the eight libraries b. Then the model is refitted on the eight libraries and tested on a.
LightGBM and MLP: inputs G+C+B+GI, settings chosen per uptake. GNN: G+C, one choice for 0.9 and 5.8 bar together (it learns both).
In the final fits LightGBM and the MLP are also fitted with shuffled GI, with the same settings as for real GI.

Usage , from project root (restarting continues where it stopped):
  uv run python scripts/tune_models.py --model lgbm|mlp|gnn --run results/tune/<name> --tables <t> --graph <s> --bonds <b> --graphs <g>
Writes in <run>: search_<model>.csv, choice_<model>.csv, final_<model>.csv, preds_<model>_*.npz
"""
import os, sys, gc, json, time, argparse, subprocess
from itertools import combinations
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from mofspec.experiment import load, metrics, confirm_sets, add_permuted_gi, GEOM_ALL
from mofspec.splits import canonical_name

GI, PERM = "G+C+B+D+ALL+T", "G+C+B+GIperm"
T2 = ["g09", "g58"]
T3 = ["g09", "g58", "g65"]
BASE = {"lgbm": "leaves63@3000", "mlp": "paper", "gnn": "paper"}      # the settings used so far
TREES = (300, 1000, 3000, 6000)
LGBM = {"leaves63": {}, "leaves15": dict(num_leaves=15), "leaves255": dict(num_leaves=255),
        "big_leaf": dict(min_child_samples=300, reg_lambda=10.0), "few_columns": dict(colsample_bytree=0.3)}
MLP = {"paper": {}, "longer": dict(epochs=200, patience=15), "dropout": dict(drop=0.3), "decay": dict(wd=1e-1),
       "wide": dict(widths=(1024, 512, 256))}
GNN = {"paper": {}, "short": dict(epochs=10), "regular": dict(dropout=0.2, weight_decay=1e-2), "wide": dict(hidden=256)}


def lgbm_fit(X, y, tr, te, cfg, stages, seed, threads):
    """same split of the training data as in mofspec.models (10 % left out), fixed numbers of trees instead of early stopping"""
    import lightgbm as lgb
    a, _ = train_test_split(tr, test_size=0.1, random_state=seed)
    k = dict(n_estimators=max(stages), learning_rate=0.05, num_leaves=63, min_child_samples=20, subsample=0.8, subsample_freq=1,
             colsample_bytree=0.8, reg_lambda=1.0, n_jobs=threads, random_state=seed, verbose=-1)
    m = lgb.LGBMRegressor(**{**k, **cfg}).fit(X[a], y[a])
    return {s: m.predict(X[te], num_iteration=s) for s in stages}


def mlp_fit(X, y, tr, te, cfg, seed):
    """mofspec.models.mlp with its settings made free; with cfg = {} the result is the same"""
    import torch
    import torch.nn as nn
    c = {**dict(widths=(512, 256, 128), drop=0.1, wd=1e-4, epochs=60, patience=8, lr=1e-3, batch=1024), **cfg}
    a, v = train_test_split(tr, test_size=0.1, random_state=seed)
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X = np.clip(X, np.nanmin(X[a], 0), np.nanmax(X[a], 0))
    mu, sd = np.nanmean(X[a], 0), np.nanstd(X[a], 0)
    sd[~np.isfinite(sd) | (sd < 1e-12)] = 1.0
    mu[~np.isfinite(mu)] = 0.0
    Z = np.nan_to_num((X - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    ym, ys = y[a].mean(), y[a].std() + 1e-12
    T = lambda i: (torch.tensor(Z[i], device=dev), torch.tensor(((y[i] - ym) / ys).astype(np.float32), device=dev))
    (xa, ya), (xv, yv) = T(a), T(v)
    xt = torch.tensor(Z[te], device=dev)
    w1, w2, w3 = c["widths"]
    net = nn.Sequential(nn.Linear(Z.shape[1], w1), nn.SiLU(), nn.Dropout(c["drop"]), nn.Linear(w1, w2), nn.SiLU(), nn.Dropout(c["drop"]),
                        nn.Linear(w2, w3), nn.SiLU(), nn.Linear(w3, 1)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=c["lr"], weight_decay=c["wd"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    best, state, bad = np.inf, None, 0
    for _ in range(c["epochs"]):
        net.train()
        perm = torch.randperm(len(xa), device=dev)
        for k in range(0, len(xa), c["batch"]):
            i = perm[k:k + c["batch"]]
            loss = nn.functional.mse_loss(net(xa[i]).squeeze(1), ya[i])
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(nn.functional.mse_loss(net(xv).squeeze(1), yv))
        sched.step(vl)
        if vl < best - 1e-5:
            best, bad, state = vl, 0, {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= c["patience"]:
                break
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        p = torch.cat([net(xt[k:k + 65536]).squeeze(1) for k in range(0, len(xt), 65536)]).cpu().numpy()
    return p * ys + ym


class Store:
    """append rows to a csv; a finished key is never computed twice"""
    def __init__(self, path, key):
        self.path, self.key = path, key
        self.done = set(map(tuple, pd.read_csv(path)[key].astype(str).values)) if os.path.exists(path) else set()

    def has(self, *k):
        return tuple(map(str, k)) in self.done

    def add(self, rows):
        pd.DataFrame(rows).to_csv(self.path, mode="a", header=not os.path.exists(self.path), index=False)
        self.done |= {tuple(str(r[k]) for k in self.key) for r in rows}

    def read(self):
        return pd.read_csv(self.path)


def choose(s, libs, model, joint):
    """for each test library a: lowest mean relative error on the other libraries b, from models that saw neither a nor b"""
    base = s[s.config == BASE[model]].set_index(["pair", "scored", "target"]).rmse
    s = s.assign(rel=s.rmse.values / base.reindex(pd.MultiIndex.from_frame(s[["pair", "scored", "target"]])).values)
    n = s.groupby("config").size()
    s = s[s.config.isin(n[n == n.max()].index)]                     # only settings scored on every pair
    out = []
    for a in libs:
        q = s[s.pair.map(lambda p: a in p.split("|")) & (s.scored != a)]
        assert q.scored.nunique() == len(libs) - 1
        for t, g in ([("both", q)] if joint else list(q.groupby("target"))):
            m = g.groupby("config").rel.mean().sort_values(kind="stable")
            pick = m.index[0] if m.iloc[0] < m[BASE[model]] else BASE[model]
            out.append(dict(library=a, target=t, config=pick, rel_error=m[pick], n_settings=len(m), n_libraries=g.scored.nunique()))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["lgbm", "mlp", "gnn"])
    for n in ("run", "tables", "graph", "bonds", "graphs"):
        ap.add_argument("--" + n, required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--threads", type=int, default=18)
    ap.add_argument("--search-hours", type=float, default=8.0, help="no new setting starts after this; unfinished settings are not used")
    ap.add_argument("--test", type=int, default=0, help="tests only: divide all training lengths by this and keep few structures")
    a = ap.parse_args()
    os.makedirs(a.run, exist_ok=True)
    M, t0, div = a.model, time.time(), max(1, a.test)
    d = load(a.tables, a.graph, a.bonds)
    if a.test:
        at, d = d.attrs, d.groupby("library", group_keys=False).head(250).reset_index(drop=True)
        d.attrs = at
    trees = tuple(max(1, s // div) for s in TREES)
    lib, libs = d.library.values, sorted(set(d.library))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or "unknown"
    json.dump(dict(args=vars(a), n_rows=len(d), git_commit=commit, lgbm=LGBM, trees=trees, mlp=MLP, gnn=GNN, base=BASE),
              open(f"{a.run}/config_{M}.json", "w"), indent=2)
    d[["key"]].to_csv(f"{a.run}/keys_{M}.csv.gz", index=False)
    seeds = [int(s) for s in a.seeds.split(",")]
    targets = T3 if M == "gnn" else T2
    Y = d[targets].values.astype(float)
    assert np.isfinite(Y).all()
    if M == "gnn":
        import torch
        from argparse import Namespace
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import gnn_train as gt
        torch.set_num_threads(min(4, os.cpu_count() or 1)); torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        store = np.load(a.graphs)
        gid = d.key.map({canonical_name(str(n)): k for k, n in enumerate(store["names"])})
        assert gid.notna().all(), "structures without graph"
        gid, st = gid.astype(np.int64).values, gt.to_dev(store, dev)
        G = d[GEOM_ALL + d.attrs["groups"]["C"]].values.astype(float)

        def fit(cfg, tr, te, seed, fs, t):
            c = dict(lr=1e-3, batch=256, epochs=30, patience=6, clip=True, track_test=0, seed=seed, hidden=128, dropout=0.0, weight_decay=1e-5)
            c.update(GNN[cfg]); c["pred_batch"] = 256; c["epochs"] = max(1, c["epochs"] // div)
            gc.collect()
            if dev == "cuda":
                torch.cuda.empty_cache()                        # give back what the previous fit kept
            return gt.run_split(st, gid, Y, G, tr, te, Namespace(**c), dev, lambda m: None, names=targets)[0]
    sets = {}

    def X(fs, seed):
        k = (fs, seed if fs == PERM else 0)
        if k not in sets:
            sets.clear()
            e = add_permuted_gi(d, seed) if fs == PERM else d
            sets[k] = e[confirm_sets(e, "all")[fs]].values.astype(float)
        return sets[k]

    def say(m):
        print(f"[{(time.time() - t0) / 3600:.2f}h] {M}: {m}", flush=True)

    # ------------------------------------------------------------ search
    pairs = list(combinations(libs, 2))
    S = Store(f"{a.run}/search_{M}.csv", ["config", "pair", "target"])
    names = {"lgbm": list(LGBM), "mlp": list(MLP), "gnn": list(GNN)}[M]
    for ci, cfg in enumerate(names):
        full = [f"{cfg}@{s}" for s in TREES] if M == "lgbm" else [cfg]
        if (time.time() - t0) / 3600 > a.search_hours:
            say(f"search time over; setting {cfg} is not started"); break
        stopped = False
        for pi, (p, q) in enumerate(pairs):
            if (time.time() - t0) / 3600 > a.search_hours + 0.5:
                say(f"search time over; setting {cfg} is incomplete and will not be used"); stopped = True; break
            name, tr, te = f"{p}|{q}", np.flatnonzero((lib != p) & (lib != q)), np.flatnonzero((lib == p) | (lib == q))
            todo = [None] if M == "gnn" else T2
            for t in todo:
                chk = T2[0] if t is None else t
                if all(S.has(f, name, chk) for f in full):
                    continue
                if M == "lgbm":
                    r = lgbm_fit(X(GI, 0), Y[:, targets.index(t)], tr, te, LGBM[cfg], trees, 0, a.threads)
                    P = {(f"{cfg}@{s}", t): r[u] for s, u in zip(TREES, trees)}
                elif M == "mlp":
                    c = dict(MLP[cfg]); c["epochs"] = max(1, c.get("epochs", 60) // div)
                    P = {(cfg, t): mlp_fit(X(GI, 0), Y[:, targets.index(t)], tr, te, c, 0)}
                else:
                    r = fit(cfg, tr, te, 0, None, None)
                    P = {(cfg, u): r[:, targets.index(u)] for u in T2}
                rows = []
                for (f, u), z in P.items():
                    for b in (p, q):
                        i = lib[te] == b
                        rows.append(dict(config=f, pair=name, target=u, scored=b, n_train=len(tr), **metrics(Y[te[i], targets.index(u)], z[i])))
                S.add(rows)
            say(f"search {ci + 1}/{len(names)} {cfg}: pair {pi + 1}/{len(pairs)}")
        if stopped:
            break
    ch = choose(S.read(), libs, M, joint=M == "gnn")
    ch.to_csv(f"{a.run}/choice_{M}.csv", index=False)
    print(ch.to_string(index=False), flush=True)

    # ------------------------------------------------------------ final fits
    F = Store(f"{a.run}/final_{M}.csv", ["library", "featureset", "seed", "target"])
    jobs = [(s, fs, l) for s in seeds for fs in ((GI, PERM) if M != "gnn" else ("GNN+G+C",)) for l in libs]
    pick = ch.set_index(["library", "target"]).config
    for j, (s, fs, l) in enumerate(jobs):
        if all(F.has(l, fs, s, t) for t in T2):
            continue
        tr, te = np.flatnonzero(lib != l), np.flatnonzero(lib == l)
        out, used = {}, {}
        if M == "gnn":
            used = {t: pick[l, "both"] for t in targets}
            r = fit(pick[l, "both"], tr, te, s, None, None)
            out = {t: r[:, k] for k, t in enumerate(targets)}
        else:
            for t in T2:
                used[t] = pick[l, t]; y = Y[:, targets.index(t)]
                if M == "lgbm":
                    c, n = used[t].split("@"); n = max(1, int(n) // div)
                    out[t] = lgbm_fit(X(fs, s), y, tr, te, LGBM[c], (n,), s, a.threads)[n]
                else:
                    c = dict(MLP[used[t]]); c["epochs"] = max(1, c.get("epochs", 60) // div)
                    out[t] = mlp_fit(X(fs, s), y, tr, te, c, s)
        tag = {GI: "real", PERM: "shuffled"}.get(fs, "gc")
        np.savez_compressed(f"{a.run}/preds_{M}_{tag}_s{s}_{l}.npz", idx=te.astype(np.int32), **{t: p.astype(np.float32) for t, p in out.items()})
        F.add([dict(library=l, featureset=fs, seed=s, target=t, config=used[t], n_test=len(te), **metrics(Y[te, targets.index(t)], out[t])) for t in out])
        say(f"final {j + 1}/{len(jobs)}")
    r = F.read()
    print(r.groupby(["target", "featureset", "library"]).r2.mean().groupby(["target", "featureset"]).mean().round(4).to_string())
    say("ALL DONE")


if __name__ == "__main__":
    main()
