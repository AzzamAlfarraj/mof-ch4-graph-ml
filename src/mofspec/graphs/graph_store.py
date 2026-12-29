"""Compact storage and batching of periodic bond graphs for GNN training.

A store holds, for all structures, concatenated arrays:
  z        (n_nodes,)  atomic numbers
  src, dst (n_edges,)  LOCAL node indices (within each structure), directed edges (both directions, as in build_edges)
  elen     (n_edges,)  bond lengths (Angstrom)
  node_ptr, edge_ptr   (n_graphs+1,) CSR offsets; names (n_graphs,)
Graphs are built with exactly the same bond rule as the descriptors (periodic_spectral.build_edges)."""
import numpy as np
from mofspec.graphs.periodic_spectral import build_edges


def graph_arrays(atoms, mult=1.15):
    i, j, S, d = build_edges(atoms, mult)
    return atoms.numbers.astype(np.int16), i.astype(np.int32), j.astype(np.int32), d.astype(np.float32)


def merge(parts):
    """parts: list of (name, z, src, dst, elen) -> dict of concatenated arrays with CSR pointers."""
    nn = np.array([len(p[1]) for p in parts], dtype=np.int64)
    ne = np.array([len(p[2]) for p in parts], dtype=np.int64)
    return dict(names=np.array([p[0] for p in parts]), z=np.concatenate([p[1] for p in parts]),
                src=np.concatenate([p[2] for p in parts]), dst=np.concatenate([p[3] for p in parts]),
                elen=np.concatenate([p[4] for p in parts]),
                node_ptr=np.concatenate([[0], np.cumsum(nn)]), edge_ptr=np.concatenate([[0], np.cumsum(ne)]))


def _repeat(xp, x, counts):
    return np.repeat(x, counts) if xp is np else xp.repeat_interleave(x, counts)


def _ranges(xp, starts, counts):
    """Concatenation of arange(starts[k], starts[k]+counts[k]) for all k (vectorized)."""
    total = int(counts.sum())
    excl = xp.cumsum(counts, 0) - counts
    ar = xp.arange(total) if xp is np else xp.arange(total, device=counts.device)
    return _repeat(xp, starts, counts) + (ar - _repeat(xp, excl, counts))


def gather_batch(xp, store, ids):
    """Build one batch from graph ids. store: dict of arrays (numpy or torch, same backend as xp).
    Returns z, src, dst (batch-global indices), elen, batch vector (graph index per node), n_graphs."""
    s_n, e_n = store["node_ptr"][ids], store["node_ptr"][ids + 1]
    s_e, e_e = store["edge_ptr"][ids], store["edge_ptr"][ids + 1]
    cn, ce = e_n - s_n, e_e - s_e
    node_idx = _ranges(xp, s_n, cn)
    edge_idx = _ranges(xp, s_e, ce)
    off = xp.cumsum(cn, 0) - cn                        # new offset of each graph inside the batch
    eoff = _repeat(xp, off, ce)
    ar = xp.arange(len(ids)) if xp is np else xp.arange(len(ids), device=cn.device)
    batch = _repeat(xp, ar, cn)
    return (store["z"][node_idx], store["src"][edge_idx] + eoff, store["dst"][edge_idx] + eoff,
            store["elen"][edge_idx], batch, len(ids))
