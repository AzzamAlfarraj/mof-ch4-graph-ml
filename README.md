# Graph-based machine learning for methane uptake in MOFs

Code and results for the paper

> A. Alfarraj, *Graph descriptors and diverse training sources improve machine learning predictions of methane uptake in unseen MOF libraries* (2026).

<p align="center"><img src="paper/graphical_abstract.png" width="600" alt="Graphical abstract: graph descriptors of the MOF bond graph and mixed training libraries feed machine-learning models that predict methane uptake in an unseen library. Mean R2 at 5.8 bar: 0.699, 0.743 with graph descriptors, 0.825 with an ensemble; at 0.9 bar: 0.625, 0.653, 0.764."></p>

The bonds of a metal–organic framework (MOF) form a graph that repeats in space. This code turns that graph into 116 numbers per structure (the graph descriptors, GD) and tests how much they improve the prediction of methane uptake at 5.8 and 0.9 bar for families and libraries of MOFs that the models have not seen. Six models for tabular data, a graph neural network (GNN) and their ensembles are compared. It also tests how the error changes when the training structures come from several libraries instead of one.

## Contents

| Path | Content |
|---|---|
| `src/mofspec/` | The method: reading structures, bond graphs, descriptors, feature sets, data splits, models |
| `scripts/` | Calculation of the descriptors, all model runs and the analyses |
| `paper/` | Scripts that make the figures and tables of the paper; graphical abstract |
| `results/` | Scores and settings of every run |
| `docs/decisions.md` | Dated log of the design, rules and outcome of each test |

The descriptors, the predictions of the main tests and the group of every structure are in the Zenodo archive ([10.5281/zenodo.25762016](https://doi.org/10.5281/zenodo.25762016)). The structures, uptakes, and geometric and RAC descriptors are those of Kou et al. ([10.5281/zenodo.18522489](https://doi.org/10.5281/zenodo.18522489)) and are not copied here.

## Install

Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/azzamalfarraj/mof-ch4-graph-ml.git
cd mof-ch4-graph-ml
uv sync
```

## Make the figures and tables

This takes about a minute and needs only the files in this repository.

```bash
uv run python paper/make_tables.py
uv run --with matplotlib python paper/make_figures.py
```

The output is written to `paper/output/`.

## Calculate the descriptors for your own structures

```bash
uv run python -m mofspec.graphs.periodic_spectral test          # compares different unit cells of the same crystal
uv run python scripts/extract_features.py MY_CIFS OUT           # degree, spectral and composition descriptors
uv run python scripts/extract_features.py MY_CIFS OUT_B --only-bonds   # bond types and topological indices
```

## Repeat the model runs

1. Put the files of Kou et al. in `data/raw/kou2026_figshare29937104/`, with the CIF files in `cifs/` and the CSV files in `tables/`.
2. Unpack `descriptors.zip` from Zenodo here. It fills `data/interim/`. To calculate these files from the structures instead, use the two `extract_features.py` commands above with the folders `data/interim/features_v4` and `data/interim/features_bonds_v2`.
3. For the GNN, build the graphs: `uv run python scripts/build_graphs.py data/raw/kou2026_figshare29937104/cifs data/processed/graphs_v1`.
4. Start a run:

| Script | Runs | In the paper |
|---|---|---|
| `run_confirm.sh` | Primary test on six families; other models on families, nets and the random split | Table 2, Tables S2 and S5 |
| `run_day.sh` | Blocks added one by one, further checks, intervals | Figure 1, Tables S2 and S5 |
| `run_library.sh` | Nine unseen libraries, HGB and LightGBM; delivered methane | Tables 2 and 3, Tables S3, S5 and S6 |
| `run_lib9.sh` | Nine unseen libraries, other models; number of training sources | Figure 3, Table 3, Tables S2, S3 and S8 |
| `run_gnn3.sh` | GNN on nine unseen libraries | Figure 2, Table S3 |
| `run_tune.sh` | Choice of settings without the test library | Table S4 |
| `explain_gains.py` | Distances to the training set; structural properties | Figures 3 and S2, Table S13 |
| `ensemble_test.py`, `ensemble_nested.py` | Ensembles from stored predictions | Figures 1 and 2, Table S7 |
| `label_check.py` | Check of the published uptakes; gain for two parts of each test group | Table S5 |

The runs used a workstation with an NVIDIA RTX 5090 GPU and 24 processor cores and took between about 2 and 14 hours each.

To work with the stored predictions, unpack `predictions.zip` from Zenodo here. It holds the tests on unseen families and libraries with G+C+B alone, with shuffled GD and with GD, for all models. The other predictions can be made again with the scripts above. The published uptakes are not included in them. `uv run python scripts/restore_uptakes.py` adds them from the tables of Kou et al.

## Names

| In the code | In the paper |
|---|---|
| `G`, `C`, `B`, `R` | Pore geometry (14), composition (9), bond types and local coordination (41), RAC (148) |
| `GI`, or `D+ALL+T` | GD: degree statistics (7), spectral descriptors (87), topological indices (22) |
| `GIperm` | Shuffled GD |
| `GIlocal`, `GInonlocal` | The subsets of 51 and 65 graph descriptors |
| `g58`, `g09`, `g65`, `wc1` | Uptake at 5.8, 0.9 and 65 bar; uptake at 65 minus uptake at 5.8 bar |
| `lofo_`, `lolo_`, `lotopo_` | One family, library or net left out of training |
| `hgb`, `lgbm`, `xgb`, `rf`, `et`, `mlp` | HGB, LightGBM, XGBoost, random forest, extremely randomized trees, multilayer perceptron |

## License and citation

The code is released under the MIT license. `CITATION.cff` holds the citation. Please also cite Kou et al. for the structures and uptakes.

Contact: Azzam Alfarraj, King Fahd University of Petroleum & Minerals, azzam@kfupm.edu.sa
