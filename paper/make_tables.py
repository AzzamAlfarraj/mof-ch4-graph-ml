"""
Tables of the paper and of the supplement, calculated from the stored scores in results/. Needs no other data.

Usage, from the project root:   uv run python paper/make_tables.py
Writes paper/output/tables/*.csv (R2 and gains in R2; RMSE changes in percent)
"""
import numpy as np
import pandas as pd
from common import (DUO, FAMILIES, GD, LIBRARIES, OUT, PRESSURE, REF, RESULTS, SHUFFLED, TRIO, ci95, gain, gnn_run, label,
                    library_runs, newest, read, relative_to_one, run, sources)

T = OUT / "tables"


def save(name, rows, digits=4):
    d = pd.DataFrame(rows).round(digits)
    d.to_csv(T / f"{name}.csv", index=False)
    print(f"{name}: {len(d)} rows")


def flat(g, keys=("mean", "median", "improved", "rmse_change")):
    return {f"{k} {PRESSURE.get(t, t)}": g[t][k] for t in g for k in keys}


def table2(conf, lib):
    rows = []
    for name, d, pre in (("Six families", conf, "lofo_"), ("Nine libraries", lib, "lolo_")):
        s, r = gain(d, GD, SHUFFLED, pre), gain(d, GD, REF, pre)
        for t, bar in PRESSURE.items():
            rows.append({"groups": name, "pressure": bar, "G+C+B": r[t]["r2_b"], "shuffled": s[t]["r2_b"], "real": s[t]["r2_a"],
                         "improved over G+C+B": r[t]["improved"], "improved over shuffled": s[t]["improved"]})
    save("table2_primary_and_library_test", rows)


def table3(models):
    rows = []
    for m, d in models.items():
        g = gain(d, GD, SHUFFLED, "lolo_")
        rows.append({"model": m, **{f"{n} {PRESSURE[t]}": g[t][k] for t in g for n, k in (
            ("shuffled", "r2_b"), ("real", "r2_a"), ("RMSE change", "rmse_change"), ("improved", "improved"))}})
    save("table3_models", rows)


def table_s2(conf, lib):
    ladder, ladder9, press9 = run("hgb_ladder_day"), run("hgb_ladder_lib9"), run("hgb_press_lib9")
    sets = {"G": "G", "G+C": "G+C", REF: "G+C+B", "G+C+GI": "G+C+GD", "G+C+B+D": "G+C+B + degree statistics (7)",
            "G+C+B+GIlocal": "G+C+B + subset of 51 GD", "G+C+B+GInonlocal": "G+C+B + subset of 65 GD", GD: "G+C+B+GD",
            SHUFFLED: "G+C+B + shuffled GD", "G+R": "G+RAC", "G+R+GI": "G+RAC+GD", "G+C+B+R": "G+C+B+RAC"}
    prefix = {"random": ("random", conf, ladder), "families": ("lofo_", conf, ladder), "nets": ("lotopo_", conf, ladder),
              "libraries": ("lolo_", lib, ladder9)}

    def mean_r2(frames, pre, t, fs):
        for d in frames:                                                      # the first run that holds this feature set
            q = d[d.split.str.startswith(pre) & (d.target == t) & (d.featureset == fs)]
            if len(q):
                return q.groupby("split").r2.mean().mean()
        return np.nan

    rows = []
    for fs, name in sets.items():
        row = {"descriptors": name}
        for t, bar in PRESSURE.items():
            row |= {f"{n} {bar}": mean_r2(frames, pre, t, fs) for n, (pre, *frames) in prefix.items()}
        row["libraries 65 bar"] = mean_r2((press9, ladder9), "lolo_", "g65", fs)
        rows.append(row)
    save("tableS2_descriptor_sets", rows)


def table_s3(models):
    rows, splits = [], ["lolo_" + x for x in LIBRARIES]
    gnn = gnn_run()
    for t, bar in PRESSURE.items():
        for m, d in models.items():
            r = d[d.target == t].groupby(["featureset", "split"]).r2.mean().unstack()
            for fs, name in ((REF, "G+C+B"), (SHUFFLED, "+ shuffled GD"), (GD, "+ GD")):
                v = r.loc[fs, splits]
                rows.append({"pressure": bar, "model": m, "descriptors": name, **dict(zip(map(label, LIBRARIES), v)), "mean": v.mean()})
        v = gnn[gnn.target == t].groupby("split").r2.mean()[splits]
        rows.append({"pressure": bar, "model": "GNN", "descriptors": "G+C and graph", **dict(zip(map(label, LIBRARIES), v)), "mean": v.mean()})
    save("tableS3_every_model_and_library", rows)


def table_s4():
    q = read("tune/tune9/scores_all.csv").groupby(["target", "settings", "model", "library"]).r2.mean()
    names = {"LightGBM real": "LightGBM, GD", "LightGBM shuffled": "LightGBM, shuffled GD", "MLP real": "MLP, GD",
             "MLP shuffled": "MLP, shuffled GD", "GNN": "GNN", "average of 3: GNN + LightGBM + MLP real": "LightGBM + MLP + GNN, GD"}
    cols = [(t, s, f"{n} {PRESSURE[t]}") for t in PRESSURE for s, n in (("paper", "fixed"), ("chosen", "tuned"))]
    rows = [{"model": n, **{c: q[t, s, k].mean() for t, s, c in cols}} for k, n in names.items()]
    for m in ("LightGBM", "MLP"):
        d = {c: q[t, s, m + " real"] - q[t, s, m + " shuffled"] for t, s, c in cols}
        rows.append({"model": m + ", gain from GD", **{c: x.mean() for c, x in d.items()},
                     **{c + ", improved": f"{(x > 0).sum()}/9" for c, x in d.items()}})
    save("tableS4_tuned_settings", rows)


def table_s5(conf, lib):
    rows = [{"groups": g, "check": n, **flat(gain(d, a, b, pre))} for g, n, d, a, b, pre in (
        ("families", "all descriptors (primary test)", conf, GD, SHUFFLED, "lofo_"),
        ("families", "without cell-dependent geometry", run("hgb_g10_conf"), GD, SHUFFLED, "lofo_"),
        ("families", "without percentiles and fractions below 0.1", run("hgb_extra_day"), "G+C+B+GI-nostep", SHUFFLED, "lofo_"),
        ("families", "without the operator with atom types", conf, "G+C+B+GI-noLJ", SHUFFLED, "lofo_"),
        ("libraries", "all descriptors", lib, GD, SHUFFLED, "lolo_"),
        ("libraries", "compared with G+C+B", lib, GD, REF, "lolo_"),
        ("libraries", "without the m29 structures", run("hgb_nom29_library"), GD, SHUFFLED, "lolo_"),
        ("nets", "all descriptors", conf, GD, SHUFFLED, "lotopo_"),
        ("random split", "all descriptors", conf, GD, SHUFFLED, "random"))]
    save("tableS5a_checks", rows)
    rows = []
    for name, d, t in (("uptake at 65 bar", run("hgb_press_lib9"), "g65"), ("uptake at 5.8 bar", lib, "g58"),
                       ("uptake at 0.9 bar", lib, "g09"), ("delivered methane, 65 to 5.8 bar", lib, "wc1")):
        g, r = gain(d, GD, SHUFFLED, "lolo_", (t,))[t], gain(d, GD, REF, "lolo_", (t,))[t]
        rows.append({"quantity": name, "G+C+B": r["r2_b"], "shuffled": g["r2_b"], "real": g["r2_a"], "gain": g["mean"],
                     "improved": g["improved"], "RMSE change": g["rmse_change"]})
    save("tableS5b_predicted_quantity", rows, 5)
    rows = []
    for tag, pre, groups in (("hgb_g14_conf", "lofo_", FAMILIES), ("hgb_library", "lolo_", LIBRARIES)):
        d = read(f"label_check/gain_by_part_{tag}.csv").set_index(["target", "part", "split"])
        for g in groups:
            row = {"test": "families" if pre == "lofo_" else "libraries", "group": label(g)}
            for part, name in (("normal", "5.8 not higher than 9 bar"), ("inverted", "5.8 higher than 9 bar")):
                for t, bar in PRESSURE.items():
                    if (t, part, pre + g) in d.index:
                        x = d.loc[(t, part, pre + g)]
                        row |= {f"n, {name}": int(x.n), f"gain {bar}, {name}": x.dr2}
            rows.append(row)
    save("tableS5c_by_published_uptake", rows)


def table_s6():
    d = pd.read_csv(newest("diagnostics/library_shortlists.csv"))
    d = d[(d.fraction == 0.05) & (d.run == "HGB, 9 libraries")]
    rows = []
    for g in LIBRARIES:
        q = d[d.split == "lolo_" + g]
        rows.append({"library": label(g), "top 5%": int(q.k.iloc[0]), **{
            f"{PRESSURE[t]}, {u}, {n}": q[(q.target == t) & (q.unit == u) & (q.featureset == fs)].hits.mean()
            for t in PRESSURE for u in ("per gram", "per volume") for fs, n in ((REF, "G+C+B"), (GD, "+ GD"))}})
    share = {c: 100 * np.mean([r[c] / r["top 5%"] for r in rows]) for c in rows[0] if c not in ("library", "top 5%")}
    save("tableS6_highest_uptake", rows + [{"library": "mean share, %", **share}])


def table_s7():
    nb = read("diagnostics/nested_*/combinations_by_library.csv")
    r = nb.groupby(["descriptors", "target", "model"]).r2.mean()
    both = r["real"].groupby("model").mean().sort_values(ascending=False)
    assert len(both) == 127
    rows = []
    for i, m in enumerate(both.index, 1):
        row = {"rank": i, "ensemble": m.replace("+", " + ")}
        for d in ("real", "shuffled"):
            row |= {f"{d} {bar}": r[d, t].get(m, np.nan) for t, bar in PRESSURE.items()}
        rows.append(row)
    save("tableS7a_all_127_ensembles", rows)

    ml = read("diagnostics/ensemble_*/main_lolo_.csv")
    gnn = ml[ml.model == "GNN (5 seeds)"].set_index(["target", "group"]).sort_index()
    real = nb[nb.descriptors == "real"].set_index(["model", "target", "library"]).sort_index()
    shuf = nb[nb.descriptors == "shuffled"].set_index(["model", "target", "library"]).sort_index()
    rows = []

    def add(name, t, d2, change):
        rows.append({"comparison": name, "pressure": PRESSURE[t], "difference": d2.mean(), "low": d2.mean() - ci95(d2), "high": d2.mean() + ci95(d2),
                     "higher in": f"{(d2 > 0).sum()}/9", "RMSE change": 100 * change.mean()})

    for m in (TRIO, DUO):
        for t in PRESSURE:
            a, b = real.loc[(m, t)].r2, gnn.loc[t].r2                        # same test structures: the RMSE ratio follows from R2
            add(f"{m} minus GNN (five networks)", t, a - b, np.sqrt((1 - a) / (1 - b)) - 1)
    for m in (TRIO, DUO):
        for t in PRESSURE:
            a, b = real.loc[(m, t)].r2, shuf.loc[(m, t)].r2
            add(f"{m}, real minus shuffled GD", t, a - b, np.sqrt((1 - a) / (1 - b)) - 1)
    for m, name in (("all table models", "all six tabular models"), ("all table models + GNN", "all six and GNN")):
        for t in PRESSURE:
            q = ml[(ml.target == t) & (ml.model == m)].pivot(index="group", columns="descriptors", values=["r2", "rmse"])
            add(f"{name}, real minus shuffled GD", t, q.r2.real - q.r2.shuffled, q.rmse.real / q.rmse.shuffled - 1)
    save("tableS7b_paired_differences", rows)

    m = nb[nb.descriptors == "real"].groupby(["model", "library"]).r2.mean().unstack("library")
    rows = []
    for g in LIBRARIES:
        z = m.drop(columns=g).mean(axis=1).sort_values(ascending=False)
        rows.append({"library left out": label(g), "first": z.index[0], "mean R2": z.iloc[0], "second": z.index[1], "mean R2 ": z.iloc[1]})
    save("tableS7c_ranking_without_one_library", rows)


def table_s8():
    _, core = sources()
    s = core.groupby(["featureset", "target", "test_library", "k", "sources"])[["r2", "rmse"]].mean()
    r2 = s.r2.groupby(["featureset", "target", "test_library", "k"]).mean().unstack("k")
    e = s.rmse.groupby(["featureset", "target", "test_library", "k"]).mean().unstack("k")
    pct = 100 * e.div(e[1], axis=0)
    ks = (1, 2, 3, 6)
    rows = []
    for fs, n in ((GD, "G+C+B+GD"), (REF, "G+C+B")):
        rows.append({"descriptors": n, "score": "R2", **{f"{k}, {PRESSURE[t]}": r2.loc[(fs, t)][k].mean() for t in PRESSURE for k in ks}})
        rows.append({"descriptors": n, "score": "RMSE, %", **{f"{k}, {PRESSURE[t]}": pct.loc[(fs, t)][k].mean() for t in PRESSURE for k in ks}})
    rows.append({"descriptors": "GD better, of nine", "score": "R2",
                 **{f"{k}, {PRESSURE[t]}": int((r2.loc[(GD, t)][k] > r2.loc[(REF, t)][k]).sum()) for t in PRESSURE for k in ks}})
    save("tableS8a_number_of_sources", rows)
    save("tableS8b_number_of_sources_by_library", [
        {"unseen library": label(g), **{f"{k}, {PRESSURE[t]}": r2.loc[(GD, t, g)][k] for t in PRESSURE for k in ks}} for g in LIBRARIES])
    x = relative_to_one(core)
    rows = []
    for t, bar in PRESSURE.items():
        for g in LIBRARIES:
            q = s.rmse[GD, t, g]
            one, mix = q[1], q[6].mean()
            z = x[(x.target == t) & (x.test_library == g)]
            rows.append({"pressure": bar, "unseen library": label(g), "RMSE, one library, mmol/g": one.mean(),
                         **{f"{k} libraries, %": 100 * q[k].mean() / one.mean() for k in (2, 3, 6)},
                         "best single source": label(one.idxmin()), "its error, %": 100 * one.min() / one.mean(),
                         "rank of the mix": f"{int((one < mix).sum()) + 1} of {len(one) + 1}",
                         "correlation with distance": z.dist.corr(z.error, method="spearman")})
    save("tableS8c_errors_by_library", rows)
    # each six-library mix against the average of its own six sources used alone
    rows = []
    for t, bar in PRESSURE.items():
        for g in LIBRARIES:
            q = s.rmse[GD, t, g]
            for mix, value in q[6].items():
                alone = q[1][mix.split("+")].mean()
                rows.append({"pressure": bar, "unseen library": label(g), "six sources": mix, "RMSE, mix": value,
                             "RMSE, mean of the six alone": alone, "change, %": 100 * (value / alone - 1)})
    save("tableS8d_mix_against_its_own_sources", rows)


def table_s8_sizes():
    """Six sources against the average single source at 1,000, 2,000 and 4,000 training structures."""
    v, _ = sources()
    v = v[(v.kind == "core") & v.k.isin([1, 6])]
    s = v.groupby(["n_train", "featureset", "target", "test_library", "k", "sources"])[["r2", "rmse"]].mean()
    m = s.groupby(["n_train", "featureset", "target", "test_library", "k"]).mean()          # each choice of sources counts once
    rows = []
    for n in (1000, 2000, 4000):
        for fs, name in ((GD, "G+C+B+GD"), (REF, "G+C+B")):
            row = {"training structures": n, "descriptors": name}
            for t, bar in PRESSURE.items():
                r2, e = m.r2.loc[(n, fs, t)].unstack("k"), m.rmse.loc[(n, fs, t)].unstack("k")
                row |= {f"R2, one source, {bar}": r2[1].mean(), f"R2, six sources, {bar}": r2[6].mean(),
                        f"RMSE reduction, %, {bar}": 100 * (1 - e[6] / e[1]).mean(), f"improved, {bar}": f"{int((e[6] < e[1]).sum())}/{len(e)}"}
            rows.append(row)
    save("tableS8e_training_sizes", rows)


def table_s13():
    d = read("diagnostics/why_*/A_thirds_hgb_library.csv")
    save("tableS13_structural_properties", [
        {"property": p, **{f"{n} {PRESSURE[t]}": v for t in PRESSURE for n, v in (
            lambda q: (("lowest third, %", 100 * q.low.mean()), ("highest third, %", 100 * q.high.mean()),
                       ("highest > lowest", f"{(q.high_minus_low > 0).sum()}/{len(q)}")))(d[(d.property == p) & (d.target == t)])}}
        for p in d.property.unique()], 2)


if __name__ == "__main__":
    T.mkdir(parents=True, exist_ok=True)
    conf, models = run("hgb_g14_conf"), library_runs()
    lib = models["HGB"]
    table2(conf, lib)
    table3(models)
    table_s2(conf, lib)
    table_s3(models)
    table_s4()
    table_s5(conf, lib)
    table_s6()
    table_s7()
    table_s8()
    table_s8_sizes()
    table_s13()
    print("written to", T.relative_to(RESULTS.parent))
