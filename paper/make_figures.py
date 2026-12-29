"""
Figures of the paper and of the supplement, drawn from the stored scores in results/. Needs no other data.

Usage, from the project root:   uv run --with matplotlib python paper/make_figures.py
Writes paper/output/figures/*.pdf
"""
import collections
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from common import (DUO, FAMILIES, GD, LIBRARIES, OUT, PRESSURE, REF, ROOT, SHUFFLED, TRIO, label, library_runs,
                    read, relative_to_one, sources)

F = OUT / "figures"
WIDTH = 6.25                                                          # inches
COLOR, MARKER = {"g09": "#2a78d6", "g58": "#c2501c"}, {"g09": "o", "g58": "s"}
GREY, LIGHT, FAINT, TEAL = "#6B6B6B", "#b9c0c8", "#c9ced4", "#0b6e5f"
PURPLE, GREEN, AMBER = "#7b4fb0", "#2f8f5b", "#d99a2b"
SMALL = 7.5

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "legend.fontsize": 8,
    "xtick.labelsize": SMALL, "ytick.labelsize": SMALL, "axes.linewidth": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "axes.titlelocation": "left", "lines.linewidth": 1.5, "patch.linewidth": 0.6,
    "savefig.bbox": "tight", "pdf.fonttype": 42, "figure.dpi": 200})


def letter(ax, s, dx, dy=1.03):
    ax.text(dx, dy, s, transform=ax.transAxes, fontweight="bold", fontsize=9.5, va="bottom", ha="left").set_in_layout(False)


def pressure_handles(**kw):
    return [plt.Line2D([], [], color=COLOR[t], marker=MARKER[t], ms=5, label=PRESSURE[t], **kw) for t in PRESSURE]


def highlight(ax, i):
    ax.axhspan(i - .5, i + .5, color="#fff3d6", lw=0, zorder=-5)


def save(fig, name):
    fig.savefig(F / f"{name}.pdf")
    plt.close(fig)
    print("drawn", name)


# ------------------------------------------------------------------------------------------------ Figure 1
def reach(neighbours, max_cell=6):
    """Number of links from atom 0 of the central cell to every atom of the infinite graph, within max_cell cells."""
    start = (0, 0, 0, 0)                                              # atom, and its cell
    dist, queue = {start: 0}, collections.deque([start])
    while queue:
        u = queue.popleft()
        for b, x, y, z in neighbours[u[0]]:
            n = (b, u[1] + x, u[2] + y, u[3] + z)
            if n not in dist and max(map(abs, n[1:])) <= max_cell:
                dist[n] = dist[u] + 1
                queue.append(n)
    return dist


def bond_graph(ax, mof, colour):
    z, pos, cell = np.array(mof["numbers"]), np.array(mof["positions"]), np.array(mof["cell"])
    neighbours = collections.defaultdict(list)
    for a, b, s in zip(mof["i"], mof["j"], mof["S"]):
        neighbours[a].append((b, *s))
    dist = reach(neighbours)
    xyz = {n: pos[n[0]] + np.array(n[1:]) @ cell for n in dist}
    c0 = xyz[0, 0, 0, 0].copy()
    rod = np.mean([xyz[n] for n in dist if z[n[0]] == 12 and np.hypot(*(xyz[n] - c0)[1:]) < 4.5 and abs((xyz[n] - c0)[0]) < 8], axis=0) - c0
    near = {n for n in dist if np.hypot(*(xyz[n] - c0 - rod)[1:]) < 20.5 and abs((xyz[n] - c0)[0]) < 7}
    for n in sorted(near, key=lambda n: -dist[n]):
        p = xyz[n] - c0
        for b, x, y, w in neighbours[n[0]]:
            o = (b, n[1] + x, n[2] + y, n[3] + w)
            if o in near and dist[o] <= dist[n] and not (z[n[0]] == 12 and z[b] == 12):      # links between Mg atoms are not drawn
                q = xyz[o] - c0
                ax.plot([p[1], q[1]], [p[2], q[2]], color=colour(dist[n]) if dist[n] <= 8 else "#e3e6ea", lw=.7,
                        zorder=100 - min(dist[n], 50), solid_capstyle="round")
        ax.scatter(p[1], p[2], s={12: 15, 1: 1.5}.get(int(z[n[0]]), 4), color=colour(dist[n]), lw=0, zorder=100.5 - min(dist[n], 50))
    ax.scatter(0, 0, s=42, fc="none", ec="black", lw=1.2, zorder=200)
    ax.axis("off")
    ax.set_aspect("equal")
    ax.margins(.02)
    ax.set_title("Bond graph\nof Mg-MOF-74")


def figure1(models):
    mof = json.load(open(ROOT / "paper" / "mgmof74_graph.json"))
    cmap = plt.get_cmap("viridis_r")

    def colour(r):
        return cmap(.05 + .9 * r / 8) if r <= 8 else "#d5d9de"

    fig = plt.figure(figsize=(WIDTH, 7.6), layout="constrained")
    top, middle, bottom = fig.subfigures(3, 1, height_ratios=[.86, 1.3, .72])
    ax = top.subplots(1, 4, width_ratios=[1.6, .72, .92, 1.06])
    bond_graph(ax[0], mof, colour)
    ax[0]._left_title.set_x(.13)
    letter(ax[0], "a", -.02, 1.12)
    degree, ev, shells = np.array(mof["degree"]), np.array(mof["spectra"]["norm"]), np.array(mof["coordination"]).mean(0)
    ax[1].bar(range(1, 8), np.bincount(degree.astype(int), minlength=8)[1:8] / len(degree), color=TEAL, width=.75)
    ax[1].set(title="Links per atom\n7 descriptors", xlabel="Links", ylabel="Share of atoms", xticks=[1, 3, 5, 7])
    h = ax[2].hist(ev, bins=np.linspace(0, 2, 21), color="#9cc5bd", weights=np.ones(len(ev)) / len(ev))[0].max()
    q = np.percentile(ev, [10, 25, 50, 75, 90])
    ax[2].plot([q[0], q[-1]], [h * 1.15] * 2, color=TEAL, lw=1)
    ax[2].scatter(q, [h * 1.15] * 5, marker="|", s=36, color=TEAL, lw=1.4)
    ax[2].text(q[2], h * 1.24, "percentiles", ha="center", fontsize=SMALL, color=TEAL)
    ax[2].annotate("", (ev.max(), 0), xytext=(ev.max(), h * 1.46), arrowprops=dict(arrowstyle="-|>", color="#c2501c", lw=.9))
    ax[2].text(ev.max() + .1, h * 1.5, "largest value", ha="right", fontsize=SMALL, color="#c2501c")
    ax[2].set(title="Graph spectrum\n87 descriptors", xlabel="Eigenvalue", ylabel="Share", xticks=[0, 1, 2], ylim=(0, h * 1.75),
              yticks=[0, .05, .1] if h > .09 else [0, .05])
    ax[3].bar(range(1, 9), shells, color=[colour(r) for r in range(1, 9)], width=.75)
    ax[3].set(title="Network growth\n22 descriptors", xlabel="Links from an atom", ylabel="Atoms found", xticks=[1, 4, 8])

    boot = read_bootstrap()
    w = models["HGB"].pivot_table(index=["target", "split", "seed"], columns="featureset", values="r2")
    gain = w[GD] - w[SHUFFLED]
    ax = middle.subplots(1, 2)
    for t, off in (("g58", .17), ("g09", -.17)):
        for i, f in enumerate(FAMILIES[::-1]):
            r = boot[(boot.target == t) & (boot.split == "lofo_" + f)].iloc[0]
            ax[0].plot([r.ci_low, r.ci_high], [i + off] * 2, color=COLOR[t], lw=1.5)
            ax[0].scatter(r.delta, i + off, color=COLOR[t], marker=MARKER[t], s=24, zorder=3)
        for i, g in enumerate(LIBRARIES[::-1]):
            x = gain[t, "lolo_" + g].values
            ax[1].scatter(x, [i + off] * len(x), color=COLOR[t], s=7, alpha=.35, lw=0)
            ax[1].scatter(x.mean(), i + off, color=COLOR[t], marker=MARKER[t], s=24, zorder=3)
    for a, names, title, s in ((ax[0], FAMILIES, "Families: 6 of 6 improve\nat both pressures", "b"),
                               (ax[1], LIBRARIES, "Libraries: 9 of 9 improve at 5.8 bar,\n8 of 9 at 0.9 bar", "c")):
        a.set_yticks(range(len(names)), [label(n) for n in names[::-1]])
        a.axvline(0, color="black", lw=.8)
        a.set(xlabel="Gain in $R^2$ over\nshuffled descriptors", title=title, xticks=[0, .05, .1, .15, .2], xlim=(-.04, .21),
              ylim=(-.6, len(names) - .4))
        letter(a, s, -.36)
    middle.legend(handles=pressure_handles(ls=""), loc="outside lower center", ncols=2)

    fam, lib = read("diagnostics/ensemble_*/combinations_lofo_.csv"), read("diagnostics/ensemble_*/combinations_lolo_.csv")
    ax, rng = bottom.subplots(), np.random.default_rng(0)
    rows = [("Families, tabular models", fam[~fam.gnn]), ("Libraries, tabular models", lib[~lib.gnn]), ("Libraries, with the GNN", lib[lib.gnn])]
    for i, (_, c) in enumerate(rows[::-1]):
        for t, off in (("g58", .19), ("g09", -.19)):
            x = c[c.target == t].gain.values
            assert len(x) == 63 and (x > 0).all()
            ax.scatter(x, i + off + rng.uniform(-.11, .11, 63), s=9, color=COLOR[t], alpha=.45, lw=0)
            ax.plot([np.median(x)] * 2, [i + off - .16, i + off + .16], color=COLOR[t], lw=2.4)
    ax.set_yticks(range(3), [n for n, _ in rows[::-1]])
    ax.axvline(0, color="black", lw=.8)
    ax.set(xlim=(-.004, .077), xlabel="Mean gain in $R^2$ over shuffled descriptors",
           title="All 63 ensembles show a positive mean gain at both pressures")
    letter(ax, "d", -.3)
    save(fig, "fig1_descriptors")


def read_bootstrap():
    """95 % intervals of the gain on the six families (seeds and test structures resampled); made by scripts/day_checks.py"""
    return pd.read_csv(ROOT / "results" / "paper_v3" / "bootstrap_combined.csv")


# ------------------------------------------------------------------------------------------------ Figure 2
def figure2():
    nb = read("diagnostics/nested_*/combinations_by_library.csv")
    ml = read("diagnostics/ensemble_*/main_lolo_.csv")
    ens = nb[nb.model.isin([TRIO, DUO])].groupby(["target", "model", "descriptors"]).r2.mean()
    single = ml.groupby(["target", "model", "descriptors"]).r2.mean()
    rows = [("LightGBM + MLP + GNN", TRIO), ("LightGBM + MLP", DUO), ("MLP", "MLP"), ("LightGBM", "LightGBM"), ("XGBoost", "XGBoost"),
            ("HGB", "HGB"), ("Random forest", "RF"), ("Extra trees", "ExtraTrees")]
    fig = plt.figure(figsize=(WIDTH, 6.6), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.35])
    axes = top.subplots(1, 2)
    for ax, t in zip(axes, PRESSURE):
        for i, (_, k) in enumerate(rows[::-1]):
            r = (ens if "+" in k else single)[t, k]
            first = i == 0
            ax.plot([r["shuffled"], r["real"]], [i, i], color=LIGHT, lw=2, zorder=1)
            ax.scatter(r["shuffled"], i, s=26, fc="white", ec=GREY, zorder=2, label="shuffled graph descriptors" if first else None)
            ax.scatter(r["real"], i, s=50 if k == TRIO else 30, color=TEAL, zorder=3, label="real graph descriptors" if first else None)
            if "+" in k:
                highlight(ax, i)
                ax.text(r["real"] + .008, i, f"{r['real']:.3f}", va="center", fontsize=SMALL, fontweight="bold" if k == TRIO else "normal")
        g = single[t, "GNN (5 seeds)", "-"]
        ax.axvline(g, color=PURPLE, ls="--", lw=1.5, label="GNN average (five networks)", zorder=0)
        ax.set(title=f"{PRESSURE[t]} (GNN {g:.3f})", xlabel="Mean $R^2$ on nine unseen libraries", ylim=(-.6, 7.6), xlim=(.47, .91))
        ax.set_yticks(range(8), [n for n, _ in rows[::-1]] if t == "g58" else [""] * 8)
    top.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    letter(axes[0], "a", -.62)
    axes = bottom.subplots(1, 2, sharey=True)
    for ax, t in zip(axes, PRESSURE):
        highlight(ax, LIBRARIES[::-1].index("experimental"))
        q = ml[ml.target == t]
        r2 = {k: q[(q.model == k) & (q.descriptors == "real")].set_index("group").r2 for k in ("LightGBM", "MLP")}
        r2["GNN"] = q[q.model == "GNN (5 seeds)"].set_index("group").r2
        trio = nb[(nb.target == t) & (nb.model == TRIO) & (nb.descriptors == "real")].set_index("library").r2
        for i, g in enumerate(LIBRARIES[::-1]):
            v = [x[g] for x in r2.values()]
            ax.plot([min(v), max(v)], [i, i], color=LIGHT, lw=1.5, zorder=1)
            for (k, x), c, m, off, name in zip(r2.items(), (GREEN, AMBER, PURPLE), "s^o", (.2, 0, -.2), ("LightGBM", "MLP", "GNN (five networks)")):
                ax.scatter(x[g], i + off, s=26, color=c, marker=m, zorder=3, label=name if i == 0 else None)
            ax.scatter(trio[g], i, s=52, marker="D", fc="none", ec="black", lw=1.3, zorder=4, label="ensemble of the three" if i == 0 else None)
        ax.set(title=PRESSURE[t], xlabel="$R^2$ on the unseen library", ylim=(-.6, 8.6), xlim=(.3, 1))
    axes[0].set_yticks(range(9), [label(g) for g in LIBRARIES[::-1]])
    bottom.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    letter(axes[0], "b", -.31)
    save(fig, "fig2_models")


# ------------------------------------------------------------------------------------------------ Figure 3
def figure3(v, core, rel):
    per_set = core.groupby(["featureset", "target", "test_library", "k", "sources"])[["r2", "rmse"]].mean()
    per_k = per_set.groupby(["featureset", "target", "test_library", "k"]).mean()
    r2, e = per_k.r2.unstack("k"), per_k.rmse.unstack("k")
    pct = 100 * e.div(e[1], axis=0)
    fig = plt.figure(figsize=(WIDTH, 7.9), layout="constrained")
    top, middle, bottom = fig.subfigures(3, 1, height_ratios=[1.02, 1.3, 1.12])
    ax = top.subplots(1, 2)
    for t, dy in zip(PRESSURE, (.0135, -.0135)):
        c, m = COLOR[t], MARKER[t]
        a, b = r2.loc[(GD, t)].mean(), r2.loc[(REF, t)].mean()
        ax[0].plot(a.index, a, color=c, marker=m, ms=6, lw=2.2, zorder=4)
        ax[0].plot(b.index, b, color=c, marker=m, ms=5, mfc="white", lw=1.3, ls="--", zorder=3)
        ax[0].text(6.25, a[6] + dy, f"{a[6]:.2f}", color=c, fontsize=11, fontweight="bold", va="center")
        ax[0].text(.8, a[1], f"{a[1]:.2f}", color=c, fontsize=11, fontweight="bold", va="center", ha="right")
        q = pct.loc[(GD, t)]
        for g in q.index:
            ax[1].plot(q.columns, q.loc[g], color=c, lw=.7, alpha=.35, zorder=1)
        ax[1].plot(q.columns, q.mean(), color=c, marker=m, ms=6, lw=2.2, zorder=4)
        y = q.mean()[6]
        ax[1].text(6.25, y + (-1.6 if t == "g58" else 1.6), f"\u2212{100 - y:.0f}%", fontsize=11, fontweight="bold", color=c, va="center")
    ax[0].axhline(0, color=FAINT, lw=.8, zorder=0)
    ax[0].set(xlim=(-.75, 7.4), ylim=(-.15, .72), ylabel="Mean $R^2$,\nnine unseen libraries", title="Accuracy")
    ax[1].set(xlim=(.7, 7.4), ylim=(60, 102), ylabel="RMSE, % of the\naverage single library", title="Error")
    for a in ax:
        a.set(xticks=[1, 2, 3, 6], xlabel="Source libraries in 4,000 training MOFs")
    handles = [plt.Line2D([], [], color=COLOR[t], marker=MARKER[t], ms=6, lw=2.2, label=PRESSURE[t] + ", mean of nine") for t in PRESSURE]
    handles += [plt.Line2D([], [], color=GREY, lw=.8, alpha=.6, label="each unseen library (b)"),
                plt.Line2D([], [], color=GREY, lw=1.3, ls="--", marker="o", mfc="white", ms=5, label="without graph descriptors (a)")]
    top.legend(handles=handles, loc="outside lower center", ncols=2)
    letter(ax[0], "a", -.2)
    letter(ax[1], "b", -.24)

    ax = middle.subplots(1, 2, sharex=True, sharey=True)
    for a, t in zip(ax, PRESSURE):
        highlight(a, LIBRARIES[::-1].index("experimental"))
        for i, g in enumerate(LIBRARIES[::-1]):
            q = per_set.rmse[GD, t, g]
            x, mix = 100 * q[1] / q[1].mean(), 100 * q[6].mean() / q[1].mean()
            a.plot([x.min(), x.max()], [i, i], color=LIGHT, lw=1.2, zorder=1)
            a.scatter(x, [i] * len(x), s=17, fc="white", ec="#444444", lw=.9, zorder=6, label="one library (each choice)" if i == 0 else None)
            a.scatter(mix, i, s=44, marker="D", color=TEAL, zorder=4, label="six libraries (mean over possible sets)" if i == 0 else None)
        a.axvline(100, color=FAINT, lw=.8, zorder=0)
        a.set(title=PRESSURE[t], xlabel="RMSE, % of the average single library", ylim=(-.6, 8.6))
    ax[0].set_yticks(range(9), [label(g) for g in LIBRARIES[::-1]])
    middle.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    letter(ax[0], "c", -.31)

    ax = bottom.subplots(1, 2)
    m = v[v.featureset == GD].groupby(["target", "test_library", "kind", "k", "n_train", "sources"]).rmse.mean().reset_index()
    ottawa = m[(m.sources == "Ottawa") & ((m.kind == "large") | (m.k == 1))]
    everything = ottawa[ottawa.n_train == ottawa.n_train.max()].set_index(["target", "test_library"]).rmse
    for t in PRESSURE:
        for d, ls, mk, fc, name in ((ottawa, (0, (4, 2)), "s", "white", "only Ottawa, "), (m[m.k == 6], "-", "D", COLOR[t], "six libraries, ")):
            q = d[d.target == t].groupby(["n_train", "test_library"]).rmse.mean().unstack("n_train").drop(index="Ottawa", errors="ignore")
            q = 100 * q.div(everything[t], axis=0)
            assert len(q) == 8
            ax[0].plot(q.columns, q.mean(), color=COLOR[t], ls=ls, marker=mk, ms=4.5, mfc=fc, lw=1.5, label=name + PRESSURE[t])
    ax[0].set_xscale("log")
    ax[0].set_xticks([1000, 4000, 24000, 194322], ["1k", "4k", "24k", "194k"])
    ax[0].xaxis.set_minor_formatter(mticker.NullFormatter())
    ax[0].axhline(100, color=FAINT, lw=.8, zorder=0)
    ax[0].text(230000, 99.2, "all Ottawa MOFs", fontsize=SMALL, color=GREY, va="top", ha="right")
    ax[0].set(xlabel="Training MOFs (log scale)", ylabel="RMSE, % of training\non all Ottawa MOFs", title="More MOFs or more sources?")
    ax[0].legend(fontsize=SMALL)
    letter(ax[0], "d", -.27)
    for t in PRESSURE:
        q = rel[rel.target == t]
        ax[1].scatter(q.dist, q.error, s=6, color=COLOR[t], alpha=.16, lw=0)
        z = q.groupby(["k", "test_library"])[["dist", "error"]].mean().groupby("k").mean()
        ax[1].plot(z.dist, z.error, color=COLOR[t], marker=MARKER[t], ms=6, mec="white", mew=.7, lw=1.6, zorder=4)
        if t == "g58":
            for k, xy, s in ((1, (112, 72), "1 library"), (6, (57, 108), "6 libraries")):
                ax[1].annotate(s, tuple(z.loc[k]), xytext=xy, fontsize=SMALL, fontweight="bold", va="center", zorder=6,
                               bbox=dict(fc="white", ec="none", pad=1, alpha=.85), arrowprops=dict(arrowstyle="-", color="black", lw=.8, shrinkB=4))
    ax[1].legend(handles=pressure_handles(), loc="lower right", fontsize=SMALL)
    ax[1].set(xlim=(55, 150), ylim=(20, 225), xlabel="Mean distance to nearest training\nMOF, % of average single library",
              ylabel="RMSE, % of the\naverage single library", title="Closer training sets, lower error")
    letter(ax[1], "e", -.27)
    save(fig, "fig3_sources")


# ------------------------------------------------------------------------------------------------ Supplement
def figure_s1(models):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9), layout="constrained", sharey=True)
    for ax, t in zip(axes, PRESSURE):
        m = []
        for d in models.values():
            r = d[d.target == t].groupby(["featureset", "split"]).r2.mean()
            m.append([100 * (r[GD, "lolo_" + g] - r[SHUFFLED, "lolo_" + g]) for g in LIBRARIES])
        im = ax.imshow(m, cmap="BrBG", vmin=-15, vmax=15, aspect="auto")
        for i, row in enumerate(m):
            for j, x in enumerate(row):
                ax.text(j, i, f"{x:+.0f}".replace("-", "\u2212") if abs(x) >= .5 else "0", ha="center", va="center", fontsize=SMALL,
                        color="white" if abs(x) > 10 else "black")
        ax.set_xticks(range(9), [label(g) for g in LIBRARIES], rotation=45, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(6), list(models))
        ax.set_title(PRESSURE[t])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.colorbar(im, ax=axes, shrink=.8, label="Gain in $R^2$ × 100")
    save(fig, "figS1_gain_by_model")


def figure_s2(rel):
    fig, axes = plt.subplots(3, 3, figsize=(WIDTH, 6), layout="constrained", sharex=True, sharey=True)
    for ax, g in zip(axes.flat, LIBRARIES):
        rho = []
        for t in PRESSURE:
            q = rel[(rel.target == t) & (rel.test_library == g)]
            ax.scatter(q.dist, q.error, s=9, color=COLOR[t], marker=MARKER[t], alpha=.55, lw=0)
            rho.append(q.dist.corr(q.error, method="spearman"))
        ax.set_title(f"{label(g)}: {rho[0]:.2f}, {rho[1]:.2f}")
    fig.supxlabel("Distance to nearest training MOF, % of the average single library", fontsize=8.5)
    fig.supylabel("RMSE, % of the average single library", fontsize=8.5)
    fig.legend(handles=pressure_handles(ls=""), loc="outside upper center", ncols=2)
    save(fig, "figS2_distance")


if __name__ == "__main__":
    F.mkdir(parents=True, exist_ok=True)
    models = library_runs()
    v, core = sources()
    rel = relative_to_one(core)
    figure1(models)
    figure2()
    figure3(v, core, rel)
    figure_s1(models)
    figure_s2(rel)
    print("written to", F.relative_to(ROOT))
