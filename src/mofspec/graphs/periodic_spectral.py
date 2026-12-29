"""
Periodic (quotient) graph spectral descriptors for crystalline frameworks (MOFs).

Idea: build the bonded graph of the infinite periodic framework (nodes = atoms in the cell, edges carry
integer lattice shifts) and compute INTENSIVE spectral quantities from Bloch operators H(k) over a k-grid.
Intensive = independent of which cell (primitive / conventional / supercell) the CIF happens to use.

Operators (feature prefix):
  norm ('')    I - D^-1/2 A(k) D^-1/2                      unweighted, spectrum in [0, 2]
  comb ('c_')  D - A(k)                                    combinatorial Laplacian (keeps degree information)
  euc  ('we_') D_w - A_w(k), w = bond length d (Angstrom)  weights encode bond type through bond length
  dec  ('wd_') D_w - A_w(k), w = 1/(1+d)                   decay weights
  lj   ('lj_') D - A(k) + diag(V_i), V_i = sqrt(eps_i/100 K)  discrete Schroedinger operator; eps_i = UFF
               well depth of atom i; Lorentz-Berthelot gives eps(CH4,i) ~ sqrt(eps_i), matching the LJ-only GCMC labels.
Legacy block ('leg_c_', 'leg_we_', 'leg_wd_'): second-largest, second-smallest, mean, median and variance of the
GAMMA-POINT spectrum (= spectrum of the cell's own torus graph). NOT cell-independent.

Usage:
    uv run python -m mofspec.graphs.periodic_spectral test         # invariance tests
    uv run python -m mofspec.graphs.periodic_spectral file.cif ... # features for CIF files
"""
import sys
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from ase.io import read
from ase.neighborlist import neighbor_list, natural_cutoffs

HEAT_T = (0.5, 1.0, 2.0, 4.0, 8.0)        # normalized Laplacian (spectrum in [0, 2])
HEAT_TC = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)  # combinatorial / bond-length weighted / LJ operators
HEAT_TD = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)   # decay-weighted operator (weights ~0.3-0.5)
QUANTILES = (10, 25, 50, 75, 90)
OPS = {"norm": ("", HEAT_T), "comb": ("c_", HEAT_TC), "euc": ("we_", HEAT_TC),
       "dec": ("wd_", HEAT_TD), "lj": ("lj_", HEAT_TC)}
LEGACY_OPS = {"comb": "leg_c_", "euc": "leg_we_", "dec": "leg_wd_"}
METAL_FREE = {1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 33, 34, 35, 36, 52, 53, 54}

# UFF Lennard-Jones well depths eps_i in kelvin.
# All 76 values were checked (2026-10-12) against Open Babel's UFF.prm (D_i in kcal/mol x 503.22): agreement within 2%.
# UFF_VERIFIED_K also appear in RASPA2 2.0.4 force-field files; UFF_OTHER_K are confirmed by UFF.prm only.
UFF_VERIFIED_K = {1: 22.14, 3: 12.58, 4: 42.7736, 5: 90.576, 6: 52.83, 7: 34.72, 8: 30.19, 9: 25.16, 11: 15.096,
                  12: 55.8574, 14: 202.3, 15: 153.476, 17: 114.23, 21: 9.56117, 22: 8.55473, 23: 8.05, 24: 7.548,
                  25: 6.54185, 26: 6.542, 27: 7.045, 28: 7.548, 29: 2.516, 30: 62.40, 31: 208.836, 32: 190.7,
                  33: 155.5, 35: 126.30, 37: 20.128, 38: 118.252, 40: 34.72, 47: 18.1159, 48: 114.734, 51: 225.946,
                  52: 200.281, 55: 22.644, 74: 33.714, 49: 301.428}
UFF_OTHER_K = {13: 254.1, 16: 137.9, 19: 17.6, 20: 119.8, 34: 146.4, 39: 36.2, 41: 29.7, 42: 28.2, 43: 24.2, 44: 28.2,
                45: 26.7, 46: 24.2, 50: 285.3, 53: 170.6, 56: 183.2, 57: 8.55, 58: 6.54, 59: 5.03, 60: 5.03, 62: 4.03,
                63: 4.03, 64: 4.53, 65: 3.52, 66: 3.52, 67: 3.52, 68: 3.52, 69: 3.02, 70: 114.7, 71: 20.6, 72: 36.2,
                73: 40.8, 75: 33.2, 76: 18.6, 77: 36.7, 78: 40.3, 79: 19.6, 80: 193.7, 82: 333.6, 83: 260.7}
EPS_DEFAULT_K = 50.3   # 0.1 kcal/mol, used (and counted) for elements missing from both tables


def lj_onsite(atoms):
    """On-site potential V_i = sqrt(eps_i / 100 K) and the fraction of atoms whose eps is not RASPA-verified."""
    z = atoms.numbers
    eps = np.array([UFF_VERIFIED_K.get(int(x), UFF_OTHER_K.get(int(x), EPS_DEFAULT_K)) for x in z])
    unver = np.array([int(x) not in UFF_VERIFIED_K for x in z])
    return np.sqrt(eps / 100.0), float(unver.mean())


def build_edges(atoms, mult=1.15):
    """Bond if d < mult*(r_cov_i + r_cov_j). Returns i, j, integer shifts S, distances d (both directions)."""
    cut = natural_cutoffs(atoms, mult=mult)
    i, j, S, d = neighbor_list("ijSd", atoms, cut)
    z = atoms.numbers
    keep = ~((z[i] == 1) & (z[j] == 1))                # drop H-H "bonds"
    return i[keep], j[keep], S[keep], d[keep]


def graph_stats(atoms, mult=1.15):
    """Bonding sanity statistics of the periodic quotient graph."""
    i, j, S, d = build_edges(atoms, mult)
    N = len(atoms)
    deg = np.bincount(i, minlength=N)
    A = coo_matrix((np.ones(len(i)), (i, j)), shape=(N, N))
    ncomp, _ = connected_components(A, directed=False)
    return dict(n_edges_per_atom=len(i) / 2 / N, n_components_quotient=int(ncomp),
                n_isolated=int((deg == 0).sum()), deg_mean=float(deg.mean()),
                deg_max=int(deg.max()), frac_deg_ge8=float((deg >= 8).mean()))


def kgrid(atoms, spacing=0.12):
    """Gamma-centred grid with fixed reciprocal spacing (1/Angstrom)."""
    rec = np.linalg.norm(atoms.cell.reciprocal(), axis=1)
    return np.maximum(1, np.ceil(rec / spacing).astype(int))


def spectra(atoms, grid=None, mult=1.15, spacing=0.12, operators=tuple(OPS)):
    """Eigenvalues of the requested Bloch operators over the k-grid.
    Returns (pooled dict, gamma dict, unweighted degrees, grid)."""
    N = len(atoms)
    i, j, S, d = build_edges(atoms, mult)
    deg = np.bincount(i, minlength=N).astype(float)
    n = kgrid(atoms, spacing) if grid is None else np.array(grid)
    ks = np.stack(np.meshgrid(*[np.arange(m) / m for m in n], indexing="ij"), -1).reshape(-1, 3)   # ks[0] = Gamma
    dinv = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    w_euc, w_dec = d, 1.0 / (1.0 + d)
    deg_euc = np.bincount(i, weights=w_euc, minlength=N)
    deg_dec = np.bincount(i, weights=w_dec, minlength=N)
    V = lj_onsite(atoms)[0] if "lj" in operators else None
    ops = set(operators)
    pooled = {op: [] for op in ops}
    gamma = {}

    def bloch(w, phase):
        A = np.zeros((N, N), dtype=complex)
        np.add.at(A, (i, j), phase if w is None else w * phase)
        return A

    for ik, k in enumerate(ks):
        phase = np.exp(2j * np.pi * (S @ k))
        A = bloch(None, phase) if ops & {"norm", "comb", "lj"} else None
        mats = {}
        if "norm" in ops:
            mats["norm"] = np.eye(N) - (dinv[:, None] * A * dinv[None, :])
        if "comb" in ops:
            mats["comb"] = np.diag(deg) - A
        if "lj" in ops:
            mats["lj"] = np.diag(deg + V) - A
        if "euc" in ops:
            mats["euc"] = np.diag(deg_euc) - bloch(w_euc, phase)
        if "dec" in ops:
            mats["dec"] = np.diag(deg_dec) - bloch(w_dec, phase)
        for op, M in mats.items():
            ev = np.linalg.eigvalsh(M)
            pooled[op].append(ev)
            if ik == 0:
                gamma[op] = ev
    return {op: np.concatenate(v) for op, v in pooled.items()}, gamma, deg, n


def spectrum(atoms, grid=None, mult=1.15, spacing=0.12):
    """Normalized-Laplacian eigenvalues (kept for the invariance tests)."""
    sp, _, deg, n = spectra(atoms, grid=grid, mult=mult, spacing=spacing, operators=("norm",))
    return sp["norm"], deg, n


# ---------------- bond-type baseline (chemistry-aware, graph-LOCAL, no global spectral information) -------------
_CLASSES = ["C", "H", "M", "N", "O", "X"]            # M = metal, X = everything else
_PAIRS = [f"{a}-{b}" for ia, a in enumerate(_CLASSES) for b in _CLASSES[ia:]]
_LEN_PAIRS = ["C-H", "C-C", "C-O", "M-O", "M-N", "H-O", "C-N"]


def _cls(z):
    return {1: "H", 6: "C", 7: "N", 8: "O"}.get(int(z), "X" if int(z) in METAL_FREE else "M")


def bond_type_features(atoms, mult=1.15):
    """Fractions of bonds by element-class pair, bond-length statistics (absolute and relative to covalent radii),
    mean degree per element class, and carbon/oxygen coordination patterns. Prefix 'bt_'."""
    from ase.data import covalent_radii
    i, j, S, d = build_edges(atoms, mult)
    z = atoms.numbers
    cls = np.array([_cls(x) for x in z])
    deg = np.bincount(i, minlength=len(z))
    ci, cj = cls[i], cls[j]
    lo = np.where(ci <= cj, ci, cj)
    hi = np.where(ci <= cj, cj, ci)
    key = np.char.add(np.char.add(lo, "-"), hi)
    nb = max(len(i), 1)
    f = {f"bt_frac_{p}": float(np.sum(key == p)) / nb for p in _PAIRS}
    for p in _LEN_PAIRS:
        m = key == p
        f[f"bt_len_{p}"] = float(d[m].mean()) if m.any() else np.nan
    f["bt_len_mean"], f["bt_len_std"] = (float(d.mean()), float(d.std())) if len(d) else (np.nan, np.nan)
    f["bt_len_min"], f["bt_len_max"] = (float(d.min()), float(d.max())) if len(d) else (np.nan, np.nan)
    rel = d / (covalent_radii[z[i]] + covalent_radii[z[j]]) if len(d) else np.array([])
    f["bt_rel_mean"], f["bt_rel_std"] = (float(rel.mean()), float(rel.std())) if len(d) else (np.nan, np.nan)
    for c in ("C", "N", "O", "M"):
        m = cls == c
        f[f"bt_deg_{c}"] = float(deg[m].mean()) if m.any() else np.nan
    mC, mO = cls == "C", cls == "O"
    for k in (2, 3, 4):
        f[f"bt_C_deg{k}"] = float(np.mean(deg[mC] == k)) if mC.any() else np.nan
    f["bt_O_deg1"] = float(np.mean(deg[mO] == 1)) if mO.any() else np.nan
    return f


# ---------------- classical topological indices, made intensive for periodic graphs (prefix 'ti_') ----------------
CS_RADIUS = 8


def coordination_sequences(atoms, R=CS_RADIUS, mult=1.15):
    """n_r(i) = number of atoms at shortest-path distance r from atom i in the INFINITE periodic graph (r = 1..R).
    BFS over nodes (atom, lattice shift), so the result does not depend on the chosen cell."""
    i, j, S, _ = build_edges(atoms, mult)
    N = len(atoms)
    nbr = [[] for _ in range(N)]
    for a, b, s in zip(i, j, S):
        nbr[a].append((int(b), int(s[0]), int(s[1]), int(s[2])))
    cs = np.zeros((N, R))
    for src in range(N):
        seen = {(src, 0, 0, 0)}
        frontier = [(src, 0, 0, 0)]
        for r in range(R):
            nxt = []
            for (a, x, y, zz) in frontier:
                for (b, sx, sy, sz) in nbr[a]:
                    node = (b, x + sx, y + sy, zz + sz)
                    if node not in seen:
                        seen.add(node)
                        nxt.append(node)
            cs[src, r] = len(nxt)
            frontier = nxt
            if not frontier:
                break
    return cs


def topological_indices(atoms, mult=1.15, R=CS_RADIUS):
    """Per-atom (intensive) versions of classical chemical-graph indices: Zagreb M1, M2, forgotten F, Randic
    (alpha = -1/2 and -1), harmonic, sum-connectivity, ABC, GA; plus distance-based periodic analogues of
    Wiener/Harary via coordination sequences (topological density, mean distance within radius R)."""
    i, j, S, _ = build_edges(atoms, mult)
    N = len(atoms)
    dg = np.bincount(i, minlength=N).astype(float)
    du, dv = dg[i], dg[j]                      # directed edge list: every bond appears twice
    half = 0.5
    f = {"ti_M1": float(np.sum(dg ** 2) / N), "ti_F": float(np.sum(dg ** 3) / N),
         "ti_M2": float(half * np.sum(du * dv) / N),
         "ti_M2_per_bond": float(np.mean(du * dv)) if len(i) else np.nan,
         "ti_randic": float(half * np.sum(1 / np.sqrt(du * dv)) / N),
         "ti_randic_m1": float(half * np.sum(1 / (du * dv)) / N),
         "ti_harmonic": float(half * np.sum(2 / (du + dv)) / N),
         "ti_sum_conn": float(half * np.sum(1 / np.sqrt(du + dv)) / N),
         "ti_abc": float(half * np.sum(np.sqrt(np.maximum(du + dv - 2, 0) / (du * dv))) / N),
         "ti_ga": float(half * np.sum(2 * np.sqrt(du * dv) / (du + dv)) / N)}
    cs = coordination_sequences(atoms, R, mult)
    for r in range(R):
        f[f"ti_cs{r + 1}"] = float(cs[:, r].mean())
    ball = cs.sum(1)
    rr = np.arange(1, R + 1)
    f["ti_td"] = float(ball.mean())                                     # topological density TD_R
    f["ti_td_std"] = float(ball.std())                                  # heterogeneity across atoms
    with np.errstate(invalid="ignore", divide="ignore"):
        f["ti_wiener_local"] = float(np.nanmean((cs * rr).sum(1) / ball))  # mean distance within radius R
    f["ti_harary_local"] = float(np.mean((cs / rr).sum(1)))             # sum of 1/distance within radius R
    return f


def _summ(lam, prefix, heat_ts):
    f = {}
    for p in (1, 2, 3, 4):
        f[f"{prefix}moment{p}"] = float(np.mean(lam ** p))
    f[f"{prefix}std"] = float(np.std(lam))
    for t in heat_ts:
        f[f"{prefix}heat_t{t}"] = float(np.mean(np.exp(-t * lam)))
    for q in QUANTILES:
        f[f"{prefix}q{q}"] = float(np.percentile(lam, q))
    f[f"{prefix}max_eig"] = float(lam.max())
    f[f"{prefix}frac_low_0.1"] = float(np.mean(lam < 0.1))
    return f


def _legacy(ev, prefix):
    s = np.sort(ev)
    return {f"{prefix}2nd_largest": float(s[-2] if len(s) > 1 else s[-1]),
            f"{prefix}2nd_smallest": float(s[1] if len(s) > 1 else s[0]),
            f"{prefix}mean": float(s.mean()), f"{prefix}median": float(np.median(s)),
            f"{prefix}variance": float(s.var())}


def composition_features(atoms):
    """Chemistry baseline that uses no graph information: atom fractions by element class + mean atomic mass."""
    z = atoms.numbers
    f = {"comp_H": np.mean(z == 1), "comp_C": np.mean(z == 6), "comp_N": np.mean(z == 7), "comp_O": np.mean(z == 8),
         "comp_S": np.mean(z == 16), "comp_halogen": np.mean(np.isin(z, (9, 17, 35, 53))),
         "comp_metal": np.mean(~np.isin(z, list(METAL_FREE)))}
    f["comp_other"] = 1.0 - sum(f.values())
    f["comp_mean_mass"] = float(atoms.get_masses().mean())
    return {k: float(v) for k, v in f.items()}


def features(atoms, **kw):
    sp, gam, deg, n = spectra(atoms, **kw)
    f = {}
    for op, (prefix, heat) in OPS.items():
        if op in sp:
            f.update(_summ(sp[op], prefix, heat))
    for op, prefix in LEGACY_OPS.items():
        if op in gam:
            f.update(_legacy(gam[op], prefix))
    f["deg_mean"] = float(deg.mean())
    f["deg_std"] = float(deg.std())
    for dd in (1, 2, 3, 4):
        f[f"frac_deg{dd}"] = float(np.mean(deg == dd))
    f["frac_deg5p"] = float(np.mean(deg >= 5))
    f["meta_lj_unverified_frac"] = lj_onsite(atoms)[1]
    f["n_atoms_cell"] = len(atoms)       # NOT intensive; kept only to verify it is not used as a feature
    return f


# ------------------------- tests -------------------------
def _intensive_keys(f):
    return [k for k in f if k != "n_atoms_cell" and not k.startswith(("leg_", "meta_"))]


def _compare(fa, fb, label):
    keys = _intensive_keys(fa)
    err = max(abs(fa[k] - fb[k]) / (1 + abs(fa[k])) for k in keys)
    leg = max(abs(fa[k] - fb[k]) for k in fa if k.startswith("leg_"))
    print(f"{label}: max relative |delta| over {len(keys)} intensive features = {err:.2e}"
          f" | legacy (Gamma-point) features differ by up to {leg:.2e}")
    return err


def test():
    from ase.build import bulk
    for name, a in [("Si diamond", bulk("Si", "diamond", a=5.43, cubic=True)),
                    ("NaCl", bulk("NaCl", "rocksalt", a=5.64, cubic=True))]:
        fa = features(a, grid=(4, 4, 4))
        fb = features(a.repeat((2, 2, 2)), grid=(2, 2, 2))
        _compare(fa, fb, f"{name}: 1x1x1 vs 2x2x2 supercell (folded k-grid)")
    prim = bulk("Si", "diamond", a=5.43)
    conv = bulk("Si", "diamond", a=5.43, cubic=True)
    fa = features(prim, grid=(24, 24, 24))
    fb = features(conv, grid=(12, 12, 12))
    _compare(fa, fb, "Si: primitive (2 atoms) vs conventional (8 atoms), dense grids")
    print("n_atoms_cell:", len(prim), "->", len(conv), "->", len(conv.repeat((2, 2, 2))), "(cell-dependent!)")
    for name, a in [("Si", prim), ("NaCl", bulk("NaCl", "rocksalt", a=5.64))]:
        t0 = topological_indices(a)
        for rep in ((1, 1, 1), (2, 2, 2)):
            for cell in ("prim", "conv"):
                b = a if cell == "prim" else bulk(*(("Si", "diamond") if name == "Si" else ("NaCl", "rocksalt")),
                                                  a=5.43 if name == "Si" else 5.64, cubic=True)
                t1 = topological_indices(b.repeat(rep))
                err = max(abs(t0[k] - t1[k]) for k in t0)
                print(f"{name}: topological indices, primitive vs {cell} x{rep}: max |delta| = {err:.1e}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        test()
    else:
        for path in sys.argv[1:]:
            print(path, features(read(path)))
