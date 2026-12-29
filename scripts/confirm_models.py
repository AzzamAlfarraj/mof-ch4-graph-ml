"""
Confirmatory runs for the headline claim (decided in docs/decisions.md before launch).

For each seed: the GI block is permuted jointly over rows (null control), every model is refit with that seed, and the
test predictions of every (split, target, feature set) are saved, so bootstrap intervals and per-group statistics can
be computed afterwards without refitting.

Usage , from project root:
  uv run python scripts/confirm_models.py --model hgb --seeds 0,1,2,3,4 --tables <tables> --graph <spectral> \
      --bonds <bonds> --rac <Chemical_descriptors.csv> --targets g09,g58 [--sets ...] [--geomset all|intensive] \
      [--split-types random,leave_family_out,leave_topology_out,leave_library_out] [--drop-key-prefix m29_] [--threads 20] [--deadline <unix>] [--tag ...]
Writes results/confirm/<timestamp>_<tag>/: results.csv, config.json, keys.csv.gz, preds_seed<k>.npz
"""
import os, json, time, argparse, datetime, subprocess
import numpy as np, pandas as pd
from mofspec.experiment import load, splits, metrics, metrics_v, add_permuted_gi, confirm_sets, add_rac_per_atom, drop_key_prefix
from mofspec.models import fit_predict

CORE = "G+C,G+C+B,G+C+GI,G+C+B+D+ALL+T,G+C+B+GIperm,G+C+B+D"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["hgb", "lgbm", "xgb", "et", "rf", "mlp"])
    ap.add_argument("--tables", required=True)
    ap.add_argument("--graph", required=True)
    ap.add_argument("--bonds", required=True)
    ap.add_argument("--rac", default=None)
    ap.add_argument("--geomset", default="all", choices=["all", "intensive"])
    ap.add_argument("--targets", default="g09,g58")
    ap.add_argument("--sets", default=CORE)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--split-types", default="random,leave_family_out,leave_topology_out")
    ap.add_argument("--drop-key-prefix", default="", help="leave out structures whose canonical name starts with this")
    ap.add_argument("--threads", type=int, default=20)
    ap.add_argument("--mlp-epochs", type=int, default=60)
    ap.add_argument("--no-clip", action="store_true", help="MLP without input limits (default: limits on)")
    ap.add_argument("--deadline", type=float, default=0)
    ap.add_argument("--quick", type=int, default=0)
    ap.add_argument("--out", default="results/confirm")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    d0 = add_rac_per_atom(load(a.tables, a.graph, a.bonds, a.quick, rac=a.rac))
    if a.drop_key_prefix:
        d0 = drop_key_prefix(d0, a.drop_key_prefix)
    targets = [t for t in a.targets.split(",") if t in d0.columns]
    wanted = set(a.split_types.split(","))
    valid = {t: (d0[t].notna() & ((d0[t] >= 0) if t.startswith("wc") else True)).values for t in targets}
    run = os.path.join(a.out, datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S") + (f"_{a.tag}" if a.tag else ""))
    os.makedirs(run)
    d0[["key", "family", "topo"]].to_csv(os.path.join(run, "keys.csv.gz"), index=False)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        commit = "unknown"
    out = os.path.join(run, "results.csv")
    first, t_all, stop = True, time.time(), False
    for seed in [int(s) for s in a.seeds.split(",")]:
        d = add_permuted_gi(d0, seed)
        allsets = confirm_sets(d, a.geomset)
        sets = {s: allsets[s] for s in a.sets.split(",") if s in allsets}
        if first:
            json.dump(dict(args=vars(a), n_rows=len(d), targets=targets, sets={k: len(v) for k, v in sets.items()},
                           missing_sets=[s for s in a.sets.split(",") if s not in allsets], git_commit=commit),
                      open(os.path.join(run, "config.json"), "w"), indent=2)
            print(f"model {a.model} | rows {len(d)} | targets {targets} | sets {list(sets)}", flush=True)
        preds = {}
        pf = os.path.join(run, f"preds_seed{seed}.npz")
        for sname, stype, tr, te in splits(d, 1, libraries="leave_library_out" in wanted):
            if stype not in wanted:
                continue
            if a.deadline and time.time() > a.deadline:
                print(f"deadline reached before seed {seed} split {sname}", flush=True)
                stop = True
                break
            for tgt in targets:
                trv, tev = tr[valid[tgt][tr]], te[valid[tgt][te]]
                y = d[tgt].values.astype(float)
                preds[f"idx|{sname}|{tgt}"] = tev.astype(np.int32)
                preds[f"y|{sname}|{tgt}"] = y[tev].astype(np.float32)
                for fs, cols in sets.items():
                    X = d[cols].values.astype(float)
                    t0 = time.time()
                    p, n_iter = fit_predict(a.model, X, y, trv, tev, seed=seed, threads=a.threads,
                                            mlp_epochs=a.mlp_epochs, clip=not a.no_clip)
                    preds[f"p|{sname}|{tgt}|{fs}"] = p.astype(np.float32)
                    row = dict(model=a.model, seed=seed, geomset=a.geomset, split=sname, split_type=stype, target=tgt,
                               featureset=fs, n_train=len(trv), n_test=len(tev), n_iter=n_iter,
                               seconds=round(time.time() - t0, 1))
                    row.update(metrics(y[tev], p))
                    row.update(metrics_v(y[tev], p, d.Density.values[tev]))
                    pd.DataFrame([row]).to_csv(out, mode="a", header=first, index=False)
                    first = False
            np.savez_compressed(pf, **preds)
            print(f"[{time.time()-t_all:.0f}s] seed {seed} finished split {sname}", flush=True)
        if stop:
            break
    if os.path.exists(out):
        r = pd.read_csv(out)
        print(r.pivot_table(index=["target", "split_type"], columns="featureset", values="r2").round(3).to_string())
    print("results:", out)


if __name__ == "__main__":
    main()
