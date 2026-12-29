"""
Graph neural network on the SAME periodic bond graph used for the analytic descriptors (fair comparison:
learned representation vs. spectral/topological invariants of one and the same graph). Pure PyTorch (no PyG).

Model: atom-type embedding + Gaussian expansion of bond lengths -> 4 crystal-graph convolutions (CGCNN-style gated
messages, LayerNorm, residual) -> mean pooling -> MLP head -> 6 outputs (gravimetric uptake at 0.01, 0.9, 4.4, 5.8,
9, 65 bar; multitask). Working capacities are derived from the predicted uptakes.
Variants:  GNN            graph only
           GNN+G+C        graph + Zeo++ geometry (14) + composition, concatenated at the readout
           GNN+G+C+B+GI   as GNN+G+C plus bond types and the analytic graph invariants (degree statistics, five
                          spectral operator blocks, topological indices) concatenated at the readout
Splits are identical to run_nested_models.py (random seed 0, leave-one-family-out, leave-one-topology-out).
Early stopping on a random 10% of the TRAINING structures; the test fold is never used for any choice.

Usage , from project root:
  uv run python scripts/gnn_train.py --tables <tables> --graph <spectral features> --bonds <bond features> \
      --graphs data/processed/graphs_v1/graphs.npz --variant GNN+G+C [--split-types random,leave_family_out,...] \
      [--epochs 30] [--deadline <unix time>] [--tag gnn_hybrid_v2] [--smoke]
Writes results/gnn/<timestamp>_<tag>/results.csv (same columns as run_nested_models.py; featureset = variant).
"""
import os, json, time, argparse, datetime, subprocess
import numpy as np, pandas as pd
import torch
import torch.nn as nn
from mofspec.experiment import load, splits, metrics, metrics_v, GEOM_ALL, DEG
from mofspec.splits import canonical_name
from mofspec.graphs.graph_store import gather_batch

T6 = ["g001", "g09", "g44", "g58", "g9", "g65"]


class RBF(nn.Module):
    def __init__(self, lo=0.5, hi=3.5, n=32, gamma=10.0):
        super().__init__()
        self.register_buffer("c", torch.linspace(lo, hi, n))
        self.gamma = gamma

    def forward(self, d):
        return torch.exp(-self.gamma * (d[:, None] - self.c[None, :]) ** 2)


class CGConv(nn.Module):
    def __init__(self, h, ef):
        super().__init__()
        self.lin = nn.Linear(2 * h + ef, 2 * h)
        self.norm = nn.LayerNorm(h)

    def forward(self, x, src, dst, e):
        f, s = self.lin(torch.cat([x[src], x[dst], e], dim=1)).chunk(2, dim=1)
        m = torch.sigmoid(f) * nn.functional.softplus(s)
        agg = torch.zeros_like(x).index_add_(0, src, m)       # messages from neighbours dst to centre src
        return self.norm(x + agg)


class Net(nn.Module):
    def __init__(self, h=128, layers=4, n_glob=0, n_out=6, drop=0.0):
        super().__init__()
        self.emb = nn.Embedding(120, h)
        self.rbf = RBF()
        self.convs = nn.ModuleList([CGConv(h, 32) for _ in range(layers)])
        dr = [nn.Dropout(drop)] if drop > 0 else []             # no layer at all when drop = 0 (the paper's network)
        self.head = nn.Sequential(nn.Linear(h + n_glob, 256), nn.SiLU(), *dr, nn.Linear(256, 128), nn.SiLU(), *dr,
                                  nn.Linear(128, n_out))

    def forward(self, z, src, dst, elen, batch, B, glob=None):
        x = self.emb(z)
        e = self.rbf(elen)
        for c in self.convs:
            x = c(x, src, dst, e)
        cnt = torch.zeros(B, device=x.device).index_add_(0, batch, torch.ones(len(batch), device=x.device))
        pooled = torch.zeros(B, x.shape[1], device=x.device).index_add_(0, batch, x) / cnt.clamp(min=1)[:, None]
        if glob is not None:
            pooled = torch.cat([pooled, glob], dim=1)
        return self.head(pooled)


def to_dev(store, dev):
    out = {k: torch.as_tensor(store[k]).to(dev) for k in ("node_ptr", "edge_ptr")}
    out["z"] = torch.as_tensor(store["z"].astype(np.int64)).to(dev)
    out["src"] = torch.as_tensor(store["src"].astype(np.int64)).to(dev)
    out["dst"] = torch.as_tensor(store["dst"].astype(np.int64)).to(dev)
    out["elen"] = torch.as_tensor(store["elen"].astype(np.float32)).to(dev)
    return out


def run_split(st, gid, Y, G, tr, te, a, dev, log, names=None, curve=None, sname=None):
    """Train on rows tr, return predictions (original units) for rows te and the number of epochs run."""
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    tr = rng.permutation(tr)
    nv = max(1, int(0.1 * len(tr)))
    va, trn = tr[:nv], tr[nv:]
    ym = np.nanmean(Y[trn], 0)
    ys = np.nanstd(Y[trn], 0) + 1e-9
    Yz = torch.tensor(np.nan_to_num((Y - ym) / ys), dtype=torch.float32, device=dev)
    Ym = torch.tensor(~np.isnan(Y), dtype=torch.float32, device=dev)
    Gt = None
    if G is not None:
        if a.clip:   # limit every readout descriptor to the range seen in the training rows (NaN stays NaN)
            G = np.clip(G, np.nanmin(G[trn], 0), np.nanmax(G[trn], 0))
        gm, gs = np.nanmean(G[trn], 0), np.nanstd(G[trn], 0)
        gs[~np.isfinite(gs) | (gs < 1e-12)] = 1.0
        Gt = torch.tensor(np.nan_to_num((G - gm) / gs), dtype=torch.float32, device=dev)
    gid_t = torch.as_tensor(gid, device=dev)
    net = Net(h=a.hidden, n_glob=0 if G is None else G.shape[1], n_out=Y.shape[1], drop=a.dropout).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    steps = max(1, int(np.ceil(len(trn) / a.batch)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps, pct_start=0.1)

    def forward(rows):
        r = torch.as_tensor(rows, device=dev)
        z, s, d, el, b, B = gather_batch(torch, st, gid_t[r])
        return net(z, s, d, el, b, B, None if Gt is None else Gt[r]), r

    def predict(rows):
        net.eval()
        outs, pb = [], getattr(a, "pred_batch", 1024)          # structures per step; changes memory use only
        with torch.no_grad():
            for k in range(0, len(rows), pb):
                outs.append(forward(rows[k:k + pb])[0])
        net.train()
        return torch.cat(outs)

    best, best_state, bad, ep = np.inf, None, 0, 0
    for ep in range(a.epochs):
        t0 = time.time()
        perm = rng.permutation(trn)
        tot = 0.0
        for k in range(0, len(perm), a.batch):
            p, r = forward(perm[k:k + a.batch])
            loss = (((p - Yz[r]) ** 2) * Ym[r]).sum() / Ym[r].sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += float(loss) * len(r)
        pv = predict(va)
        rv = torch.as_tensor(va, device=dev)
        vl = float((((pv - Yz[rv]) ** 2) * Ym[rv]).sum() / Ym[rv].sum().clamp(min=1))
        log(f"    epoch {ep + 1}: train {tot / len(perm):.4f}  val {vl:.4f}  ({time.time() - t0:.0f}s)")
        if a.track_test and curve is not None and (ep + 1) % a.track_test == 0:
            # diagnostic learning curve only: NEVER used for stopping or model choice
            pt = predict(te).cpu().numpy() * ys + ym
            msg = []
            for k, t in enumerate(names):
                ok = np.isfinite(Y[te, k])
                r2 = metrics(Y[te, k][ok], pt[ok, k])["r2"]
                curve.append(dict(split=sname, epoch=ep + 1, target=t, r2=r2))
                msg.append(f"{t} {r2:.3f}")
            log(f"    [learning curve] pass {ep + 1}: test R2 " + ", ".join(msg))
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    net.load_state_dict(best_state)
    if dev == "cuda":
        torch.cuda.empty_cache()
    pt = predict(te).cpu().numpy()
    return pt * ys + ym, ep + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", required=True)
    ap.add_argument("--graph", required=True)
    ap.add_argument("--bonds", required=True)
    ap.add_argument("--graphs", required=True)
    ap.add_argument("--variant", default="GNN+G+C", choices=["GNN", "GNN+G+C", "GNN+G+C+B+GI"])
    ap.add_argument("--clip", action="store_true", help="limit the readout descriptors to their training range")
    ap.add_argument("--seed", type=int, default=0, help="random start (weights, shuffling, validation subset)")
    ap.add_argument("--element-classes", action="store_true",
                    help="embed 6 element classes (H, C, N, O, metal, other) instead of 120 elements")
    ap.add_argument("--save-preds", action="store_true", help="save test predictions of every split (npz)")
    ap.add_argument("--targets", default=",".join(T6),
                    help="comma list of uptakes learned together (default: all six); a shorter list is named in featureset")
    ap.add_argument("--track-test", type=int, default=0,
                    help="every N passes, log test R2 for a learning curve (diagnostic only; not used for stopping)")
    ap.add_argument("--split-names", default="", help="comma list of split names to run (default: all)")
    ap.add_argument("--split-types", default="random,leave_family_out,leave_topology_out")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.0, help="dropout in the readout layers")
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--deadline", type=float, default=0, help="unix time; no new split starts after it")
    ap.add_argument("--smoke", action="store_true", help="3000 structures, 2 epochs, one split: checks the code")
    ap.add_argument("--quick", type=int, default=0)
    ap.add_argument("--out", default="results/gnn")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    smoke_n = (a.quick or 3000) if a.smoke else 0
    if a.smoke:
        a.epochs = 2
    d = load(a.tables, a.graph, a.bonds, 0 if a.smoke else a.quick)
    groups = d.attrs["groups"]
    store = np.load(a.graphs)
    key2gid = {canonical_name(str(n)): k for k, n in enumerate(store["names"])}
    gid = d.key.map(key2gid)
    keep = gid.notna().values
    d = d[keep].reset_index(drop=True)
    gid = gid[keep].astype(np.int64).values
    if smoke_n and len(d) > smoke_n:                       # smoke test: random subset of structures that have graphs
        pick = np.sort(np.random.default_rng(0).choice(len(d), smoke_n, replace=False))
        d, gid = d.iloc[pick].reset_index(drop=True), gid[pick]
    wanted_t = a.targets.split(",")
    assert set(wanted_t) <= set(T6), f"unknown target in {wanted_t}"
    targets = [t for t in T6 if t in d.columns and t in wanted_t]
    short = "" if len(wanted_t) == len(T6) else f" [{len(targets)} targets]"
    Y = d[targets].values.astype(float)
    gcols = []
    if a.variant in ("GNN+G+C", "GNN+G+C+B+GI"):
        gcols = GEOM_ALL + groups["C"]
    if a.variant == "GNN+G+C+B+GI":
        gcols += groups["B"] + DEG + [c for k in ("S", "Sc", "We", "Wd", "LJ") for c in groups[k]] + groups["T"]
    G = d[gcols].values.astype(float) if gcols else None
    st = to_dev(store, dev)
    if a.element_classes:   # same classes as the bond-type baseline: H, C, N, O, metal, other
        from mofspec.graphs.periodic_spectral import METAL_FREE
        lut = np.full(120, 5, dtype=np.int64)
        for zz in range(120):
            if zz not in METAL_FREE:
                lut[zz] = 4
        lut[1], lut[6], lut[7], lut[8] = 0, 1, 2, 3
        st["z"] = torch.as_tensor(lut, device=st["z"].device)[st["z"]]
    run = os.path.join(a.out, datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S") + (f"_{a.tag}" if a.tag else ""))
    os.makedirs(run)
    logf = open(os.path.join(run, "train.log"), "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        commit = "unknown"
    json.dump(dict(args=vars(a), n_readout_descriptors=len(gcols), device=dev, gpu=torch.cuda.get_device_name(0) if dev == "cuda" else None,
                   n_rows=len(d), n_without_graph=int((~keep).sum()), targets=targets, git_commit=commit),
              open(os.path.join(run, "config.json"), "w"), indent=2)
    log(f"device {dev} | rows {len(d)} (dropped without graph: {int((~keep).sum())}) | variant {a.variant} | targets {targets}")
    out = os.path.join(run, "results.csv")
    first = True
    wanted = set(a.split_types.split(","))
    only = set(a.split_names.split(",")) if a.split_names else None
    t_all = time.time()
    curve = []
    saved = {}
    if a.save_preds:
        d[["key", "family", "topo"]].to_csv(os.path.join(run, "keys.csv.gz"), index=False)
    for sname, stype, tr, te in splits(d, 1, libraries="leave_library_out" in wanted):
        if stype not in wanted or (only and sname not in only):
            continue
        if a.deadline and time.time() > a.deadline:
            log(f"deadline reached; stopping before split {sname}")
            break
        log(f"split {sname} ({stype}): train {len(tr)}, test {len(te)}")
        t0 = time.time()
        P, n_ep = run_split(st, gid, Y, G, tr, te, a, dev, log, names=targets, curve=curve, sname=sname)
        if curve:
            pd.DataFrame(curve).assign(split_type=lambda x: x.split.map(
                lambda n: "random" if n.startswith("random") else ("leave_family_out" if n.startswith("lofo") else "leave_topology_out"))
            ).to_csv(os.path.join(run, "learning_curve.csv"), index=False)
        pred = {t: P[:, k] for k, t in enumerate(targets)}
        truth = {t: Y[te, k] for k, t in enumerate(targets)}
        if "g65" in pred and "g58" in pred:
            pred["wc1"], truth["wc1"] = pred["g65"] - pred["g58"], truth["g65"] - truth["g58"]
        if "g9" in pred and "g09" in pred:
            pred["wc2"], truth["wc2"] = pred["g9"] - pred["g09"], truth["g9"] - truth["g09"]
        dens = d.Density.values[te]
        for t in pred:
            ok = np.isfinite(truth[t]) & ((truth[t] >= 0) if t.startswith("wc") else True)
            row = dict(split=sname, split_type=stype, target=t,
                       featureset=a.variant + (" [limits]" if a.clip else "") + (" [element classes]" if a.element_classes else "") + short,
                       model="gnn", seed=a.seed, max_epochs=a.epochs, clip=int(a.clip), n_train=len(tr),
                       n_test=int(ok.sum()), n_iter=n_ep, seconds=round(time.time() - t0, 1))
            row.update(metrics(truth[t][ok], pred[t][ok]))
            row.update(metrics_v(truth[t][ok], pred[t][ok], dens[ok]))
            pd.DataFrame([row]).to_csv(out, mode="a", header=first, index=False)
            first = False
        if a.save_preds:
            saved[f"idx|{sname}"] = np.asarray(te, dtype=np.int32)
            saved[f"p|{sname}"] = P.astype(np.float32)
            np.savez_compressed(os.path.join(run, "preds.npz"), targets=np.array(targets), **saved)
        log(f"[{time.time() - t_all:.0f}s] finished split {sname}")
        if a.smoke:
            break
    if os.path.exists(out):
        r = pd.read_csv(out)
        log(r.pivot_table(index=["target", "split_type"], columns="featureset", values="r2").round(3).to_string())
    log("results: " + out)


if __name__ == "__main__":
    main()
