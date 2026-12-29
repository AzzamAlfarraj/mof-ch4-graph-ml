# Decision log

Dated record of the tests: question, design, rules and outcome. This is a copy of the log that was kept during the work.
3 notes on the choice of journal, its dates and the wording of the paper were left out, and one heading was shortened to match. Nothing else was changed.

- Codes such as `7de9dee` are versions in the private working repository.
- GI is the block called GD in the paper; GIperm is the shuffled GD. `README.md` lists the other names.

## 2026-10-08 Question and data facts
- Question: do intensive periodic-graph spectral descriptors add information beyond geometry (Zeo++) and RAC chemistry for CH4 uptake, especially at 5.8 bar and on held-out families/topologies?
- Data: Kou et al. 2026 (J. Mater. Chem. A 14, 15018), Figshare 29937104. Labels in Methane_storage_g.csv are mmol/g (max working capacity 57.888 mmol/g = 0.9287 g/g, matching the paper).
- 252,352 names match between Geometric_descriptors.csv and Methane_storage_g.csv. 16 rows dropped (negative working capacity or uptake < 0.01 mmol/g at 65 bar).
- Geometry-only baseline (14 Zeo++ descriptors, gradient boosting, untuned, single split): 65 bar R2 0.98 (random), 5.8 bar R2 0.73 (random) and 0.03 to 0.49 on held-out families.
- Pipeline check on this machine: supercell invariance 5e-16 (Si), 7e-16 (NaCl); primitive vs conventional 6.9e-4.

## 2026-10-08 Feature runs and fixes
- Spectral features v3 (5 operators + legacy) for 245,364 / 252,352 CIFs; 6,988 read errors (IndexError), diagnosis pending.
- NW CIFs are named hMOF_*, labels hypotheticalMOF_*; matched by canonical_name. Earlier runs excluded NW.
- Volumetric labels = gravimetric x density x 22.414 exactly -> model gravimetric targets only.
- uptake(5.8 bar, storage file) > uptake(9 bar, purification file) in 74,267 rows -> never mix pressures across files.
- Preliminary (NW excluded, untuned): composition lifts 5.8 bar out-of-distribution R2 from ~0.04 to 0.45-0.65;
  graph blocks add +0.13 to +0.18 over G+C under topology holdout (5/5 splits); no reliable gain under family holdout;
  LJ operator not supported.

## 2026-10-12 Pre-registration of the confirmatory run (written before launch)
- Primary hypotheses (Holm over two): with HGB (default settings, 5 seeds, 14 Zeo++ descriptors) on held-out
  families, R2(G+C+B+GI) > R2(G+C+B+GIperm) at 0.9 bar (H1) and 5.8 bar (H2). GI = degree statistics + spectral
  blocks S, Sc, We, Wd, LJ + topological indices, as declared earlier. GIperm = the same block with rows permuted
  jointly over the dataset (one permutation per seed). Test: one-sided exact sign test over the 6 families on
  seed-averaged paired dR2.
- Decision rule (fixed after the exploratory phase; applied to every model, target, block and split type in one
  table): a gain counts if the median paired dR2 >= 0.01, it exceeds the permuted-GI control, and it holds in
  >= 5/6 families (>= 4/5 topologies). Sensitivity at 0.005 and 0.02 reported.
- Descriptive only: other targets, topology holdout, other models (LightGBM, XGBoost x3; ExtraTrees, RandomForest
  x2), G10 vs G14, the 2x2 design (+/-B, +/-GI), local vs nonlocal GI, GI without LJ, RAC baseline (Kou et al.,
  176 descriptors), MLP and GNN with input limits, GNN with element classes.
- The earlier "null" G+C+B+D+N(ALL) contained the 7 degree features; renamed "D + noise", superseded by GIperm.
- Topology parser fixed: 4,215 Ottawa names now get their net (incl. 60 nbo, 50 fsc that previously stayed in
  training when nbo/fsc were held out). Earlier GNN runs used the old parse.
- UFF well depths: all 76 verified against Open Babel UFF.prm (agreement within 2%).
- Long-training GNN (300 passes): random +0.005, topologies mixed or up, families down (5.8 bar -0.041, 0/6).
  Main GNN results stay at 30 passes; the long run is reported as a sensitivity result.
- RACs were not used earlier because the descriptor file had not been downloaded; added 2026-10-12.

## 2026-10-13 Round-2 analyses
- Confirmatory run (12 Oct): H1 and H2 pass (6/6 families each, Holm p = 0.031); combined seed+MOF bootstrap
  intervals exclude 0 for all 12 family results. Failed first launch excluded (CPU oversubscription; thread limits added).
- Round-2 analyses (13 Oct, descriptive): gain unchanged without step-like summaries; every nonlocal sub-block
  variant passes on families; grid deviations only in quantiles and fraction below 0.1; MLP passes against the
  permuted control; RACs per atom worse than as provided; ladder rerun with 5 seeds; 3 identity outliers all have
  self-loops; 54.9 % bipartite bond graphs; topology results heterogeneous (significant in both directions).

## 2026-12-25 EXPLORATORY: held-out source libraries, delivered methane, no-m29 check (written before launch)
- Finding (names only, no scores used): the families irmof (11,116 structures) and other (23,210) are not separate
  sources. 5,100 structures of "other" follow the same naming as all of irmof (metal-linker-linker_No<k>; 13 metal nodes
  shared), so holding out one family left the other part of the same library in training. "other" also mixes five
  further sources. New label mofspec.splits.library: Ottawa 194,322, NW 17,779, linker 16,216, cuf 6,440, experimental
  6,108, syn 4,943, ddmof 4,578, node_edge 1,418, pmof 548 (before the 16-row label filter). These sizes equal those of the
  nine libraries in Chowdhury et al. 2026 (doi 10.1007/s44163-026-02574-5).
- Rule set before the names were opened: the pre-specified six-family test (7de9dee) stays the primary test, reported as
  run, with the overlap disclosed. The library test is an additional, exploratory check and does not replace it.
- Question 1: does G+C+B+GI beat G+C+B+GIperm when whole libraries are held out? HGB as before, 5 seeds, 0.9 and 5.8 bar.
  Reading fixed now: "holds" = median dR2 >= 0.01 and positive in >= 8 of 9 libraries at that pressure. Any other outcome
  is reported as it is, with the claim limited accordingly. Ottawa, NW, ddmof and node_edge are (nearly) the old groups; the
  new information is in linker, cuf, experimental, syn and pmof. LightGBM (3 seeds) and GNN+G+C with input limits
  (3 seeds) on the same splits are descriptive.
- Question 2: does GI help for delivered methane, wc1 = uptake(65 bar) - uptake(5.8 bar)? Trained directly on wc1; 9
  libraries and the original 6 families. Main reading: top-5 % shortlist per volume, against G+C+B and GIperm. Reported
  whatever the outcome.
- Question 3: does the result depend on the m29 structures (35,546; 14 % of the data; 98.8 % of pts)? ARC-MOF v6 removed
  them because the metal unit is not known to exist. Rerun of question 1 with m29 left out of training and test.
- Code: scripts/run_library.sh, scripts/summarize_library.py; new option --split-types leave_library_out and
  --drop-key-prefix. Existing splits and results are unchanged by the edits.

## 2026-12-25 Outcome of the library run (exploratory; code a2efd8d; all stages done, none failed)
- Runs: results/confirm/2026-12-25T12-49-03_hgb_library, 13-27-38_hgb_wc1_family_library, 13-35-57_hgb_nom29_library,
  13-58-23_lgbm_library; results/gnn/2026-12-25T12-49-04, 13-30-30, 14-12-05 (seeds 0-2).
- Question 1 (HGB, 9 libraries, GI vs GIperm): the reading "holds" is met at both pressures. 0.9 bar: R2 0.622 -> 0.653,
  mean +0.031, median +0.024, 8/9 (experimental -0.0004), RMSE -4.3 %. 5.8 bar: 0.698 -> 0.743, mean +0.045,
  median +0.023, 9/9, RMSE -7.5 %. Holm p 0.020 and 0.004. LightGBM: 8/9 (experimental -0.012) and 9/9.
- Question 2 (delivered methane, wc1): no useful gain. R2 0.984 -> 0.985 on libraries, 0.991 -> 0.991 on families.
  Top-5 % per volume, HGB against G+C+B: +1.9 % (libraries), +1.7 % (families).
- Question 3 (without m29): 5.8 bar holds (9/9, median +0.018). 0.9 bar does not meet the 8/9 count (7/9; experimental
  -0.010, pmof -0.016), with median +0.034. The cuf gain at 5.8 bar falls from +0.180 to +0.046.
- GNN+G+C on libraries: mean R2 0.685 (0.9 bar) and 0.780 (5.8 bar); LightGBM with GI 0.695 and 0.773. On experimental at
  0.9 bar the GNN is unstable (0.203, 0.017, 0.483). "GNN most accurate" is no longer a general statement.

## 2026-12-25 EXPLORATORY overnight run on the nine source libraries (written before launch)
- Does not replace the pre-specified six-family test (7de9dee). Every outcome is reported. This is the last computing run
  for paper 1 apart from corrections; numbers freeze after it.
- Question A, more data or more variety (scripts/variety_models.py, HGB, fixed model seed, 5 random draws, 0.9 and 5.8 bar,
  G+C+B and G+C+B+GI). Training libraries: Ottawa, NW, linker, cuf, experimental, syn, ddmof. At fixed N = 1000, 2000, 4000,
  equal shares of 1, 2, 3 or 6 libraries (all subsets); large sets: Ottawa 16000, 64000 and all, NW 16000, linker 16000, six
  libraries 24000. Tested on every complete library that was not in training; pmof and node_edge never train.
  Readings fixed now, for G+C+B+GI, RMSE averaged over draws and over training sets of one kind, per pressure:
  D1 "variety helps at equal size": at N = 4000, six libraries beat the average single library in >= 8 of 9 test libraries.
  D2 "variety beats quantity": 4000 MOFs from six libraries beat all Ottawa MOFs (194,322) in >= 7 of 8 test libraries.
  Descriptive: the best single library (known only with hindsight), N = 1000 and 2000, the large sets, G+C+B, and whether
  the RMSE reduction from GI changes with the number of libraries (D3).
- Question B, do the library results hold for the other models? XGBoost (3 seeds), ExtraTrees and Random Forest (2), MLP with
  input limits (3); GI vs GIperm. Same reading as before: median dR2 >= 0.01 and positive in >= 8 of 9.
- Question C, descriptive: HGB feature ladder (G, G+C, G+C+GI) and other pressures (0.01, 4.4, 9, 65 bar; 3 seeds).
- Question D, descriptive: is the GNN unstable on the experimental library because of elements not seen in training? GNN with
  six element classes (seeds 0-2), two more seeds of GNN+G+C (3, 4), and the hybrid GNN with B and GI (seeds 0-2).
- Predictions of the variety run are saved for the first draw only (size); random orders are saved for all draws.
- Code: scripts/run_lib9.sh, scripts/variety_models.py, scripts/summarize_lib9.py (new files; no existing file changed).
- Correction before launch: the first small test stopped because some bond-length columns are empty in small training sets.
  Columns filled for fewer than 20 training MOFs are now left out of that fit. HGB needs 20 MOFs per leaf, so it could not
  have used them. No result was seen and no other setting changed.

## 2026-12-26 Outcome of the overnight run (lib9, code 0e0bcd6; exploratory)
- All 15 stages finished. Numbers recomputed from the raw rows. Paper 1 numbers are frozen from here, apart from corrections.
- A (G+C+B+GI, RMSE): D1 holds, 9/9 at both pressures (error -26 % at 0.9 bar, -29 % at 5.8 bar). D2 does not hold: 4/8 and 2/8
  (mean RMSE ratio 0.997 and 1.071). The mix does not beat the best single library chosen with hindsight (4/9 and 4/9).
- B (GI vs GIperm, median >= 0.01 and >= 8/9): with the earlier HGB and LightGBM runs, met by 3 of 6 models at 0.9 bar (HGB,
  LightGBM, MLP) and 5 of 6 at 5.8 bar (all but ExtraTrees). Mean gain positive for 6 of 6 at both.
- C: B alone adds nothing on unseen libraries (G+C to G+C+B: -0.003 and -0.010 in R2). Rule not met at 0.01, 4.4, 9 and 65 bar.
- D: GNN 0.693 / 0.776 (5 seeds), element classes 0.682 / 0.784, with B and GI 0.673 / 0.755. The instability on the experimental
  library at 0.9 bar stays with element classes, so unseen elements do not explain it.
- Correction: the library sizes equal those of Chowdhury et al. 2026 except the largest (theirs 194,323, ours 194,322).

## 2026-12-26 Label check, and EXPLORATORY GNN run on three conditions (written before launch)
- Why: uptake(5.8 bar) > uptake(9 bar) at 298 K in 74,267 of 252,352 structures. Question: our error or the data?
- Reading of the files is correct: headers, one-to-one join on the exact raw names, same row order, pipeline values identical to
  the raw values. The inversions are in the published tables. This is not simulation noise (59,846 exceed 10 %).
- They follow pore size: 84 % of structures with largest pore below 8 A, 0.2 % above 12 A. The conditions fall into two groups:
  0.9, 5.8 and 65 bar agree with each other; 4.4 and 9 bar agree with each other and are lower in small pores.
- Against measured isotherms (Mason et al. 2014, Langmuir fits, 298 K): Mg-MOF-74 (VOGTIV_clean_h) label / measured, mmol/g:
  0.9 bar 0.90 / 1.13; 5.8 bar 5.01 / 4.79; 9 bar 3.13 / 6.09; 65 bar 11.31 / 11.33. So 9 bar (and with it 4.4 bar) is doubtful,
  and the two primary pressures are not. 0.01 bar "at 338 K" is also doubtful: per bar it exceeds 0.9 bar at 298 K.
- Primary result checked on saved predictions (real vs shuffled GI): without the inverted structures in the test groups the gain is
  +0.091 (0.9 bar) and +0.043 (5.8 bar), 6/6 families at both; libraries +0.059 and +0.050, 9/9 at both. On the inverted
  structures alone: families 6/6 and 5/6, libraries 5/8 and 6/8. The gain is not produced by the inversions.
- Consequence: 0.01, 4.4 and 9 bar are not used for any claim. The primary test (7de9dee) is unchanged.
- One model learned from the doubtful labels: the GNN predicts all six conditions together. New run: the same GNN+G+C with input
  limits, trained on 0.9, 5.8 and 65 bar only, nine held-out libraries, seeds 0-4.
- Fixed now: whatever the outcome, this GNN replaces the six-condition GNN in the main comparison with the tabular models, and both are
  reported. "Same level" is written only if the mean R2 of LightGBM+GI is within 0.01 of the GNN at that pressure.
- Corrections to earlier entries: four library sizes differ from Chowdhury et al. 2026, not one (Ottawa 1, NW 5, linker 1,
  experimental 10; 252,353 against 252,336 in total; ours after the 16-row filter). The old topology parse changes the five topology test sets by
  173 in total, not 171.
- Code: scripts/run_gnn3.sh; new option --targets in scripts/gnn_train.py (default: all six, unchanged).

## 2026-12-26 Outcome of the GNN on three conditions; EXPLORATORY "why" analysis of saved predictions (written before it is run)
- Outcome (commit 2ac7397, 45 fits, nine held-out libraries): mean R2 0.714 (0.9 bar) and 0.786 (5.8 bar); six-condition GNN 0.693 and
  0.776; LightGBM+GI 0.695 and 0.773; MLP+GI 0.692 and 0.773. The GNN is ahead of LightGBM+GI by 0.020 and 0.013, more than the 0.01
  fixed before the run: "same level" is not written. This GNN replaces the six-condition GNN in the main comparison.
- Question now: why do the graph descriptors and the mixed training sets help? Nothing is trained; only saved predictions are read.
- A. Share of squared error removed by real against shuffled GI (HGB), lowest against highest third of five properties inside each
  held-out group: largest pore diameter, void fraction, share of metal atoms, bonds per metal atom, bonds per atom. A property is said to
  matter only if the same third gains more in >= 8/9 libraries at both pressures (families: >= 5/6, as a check). By metal: descriptive.
- B. Mean distance from the test structures to the nearest of the 4,000 training structures, in descriptor space without uptakes. Distance
  is said to account for much of the benefit of mixing only if (1) larger distance goes with larger error in >= 8/9 libraries and (2) the
  reduction predicted from distance, with the slope fitted on single-library sets only, is at least half the observed one, both at both
  pressures. The share of the error that is a constant offset is descriptive.
- C. Equal-weight averages over three seeds and over models (HGB, LightGBM, XGBoost, MLP, GNN). All listed averages are reported;
  descriptive.
- Reported whatever the outcome. If A and B give no clear answer, the paper offers no explanation as a finding.
- Observed while planning: all three boosted models stop at their tree limit (HGB 400, LightGBM and XGBoost 3,000) and the MLP at
  60 passes, so their settings are fixed but not tuned.
- Code: scripts/explain_gains.py.

## 2026-12-26 Outcome of the "why" analysis; EXPLORATORY tuning of LightGBM, MLP and GNN (written before launch)
- Outcome (commit 3ca5c0d). A: no property of the structures met the rule at both pressures, so no claim on where GI helps. B: rule met.
  Larger distance to the training set goes with larger error in 9/9 libraries at both pressures; the reduction predicted from distance is
  15.1 of 25.8 % (0.9 bar) and 21.1 of 28.6 % (5.8 bar). C: LightGBM+MLP averages reach 0.745 and 0.810 against 0.742 and 0.806 for the
  GNN average (six against three fitted models).
- Why a tuning run: the settings of all models were fixed and never tuned, and the boosted models and the MLP stop at their limits.
- Design: for each of the 36 pairs of libraries, train on the other seven and score on both. The settings for test library a are those with
  the lowest mean relative RMSE on the other eight, from models that saw neither a nor b. No score on a is used. Then refit on eight libraries
  (seeds 0-2) and test on a.
- Settings. LightGBM: 63, 15 or 255 leaves; at least 300 structures per leaf with L2 10; 30 % of columns; each at 300, 1,000, 3,000 and 6,000
  trees. MLP: as before; up to 200 passes; dropout 0.3; weight decay 0.1; wider. GNN (0.9, 5.8, 65 bar): as before; 10 passes;
  dropout 0.2 with weight decay 0.01; width 256. One seed in the search. A setting not finished when the search time ends is not used.
- Fixed now: the chosen settings replace the fixed ones in the comparison of LightGBM, MLP and GNN, whatever the outcome; both are reported.
  "Same level" only if within 0.01 mean R2 at that pressure. Averages are compared with an equal number of fitted models (LightGBM + MLP
  against two GNN seeds). The primary test (7de9dee, HGB) and all other results keep their settings.
- This is the last training run for the paper; results are frozen after it.
- Code: scripts/tune_models.py, scripts/summarize_tune.py, scripts/run_tune.sh; gnn_train.py: new options --hidden, --dropout, --weight-decay
  (defaults unchanged, network identical).

## 2026-12-27 Tuning run: GNN part stopped, repaired and continued (written before any GNN score was looked at)
- LightGBM and MLP finished. The GNN stopped after 9.35 h in its fourth setting (width 256), pair 25 of 36: the GPU ran out of memory
  while predicting. Three settings are complete.
- Repair: GPU memory is released between fits, and predictions are made for 256 instead of 1,024 structures at a time (memory only; the
  network, training and settings are unchanged).
- Deviation from the entry of 2026-12-26: the remaining 12 pairs of width 256 are completed even if this passes the search time of 10 h.
  Reason: the GNN gets its complete search, so that the comparison is not in favour of the table models.

## 2026-12-27 EXPLORATORY ensemble test; place of the tuning results (written before the ensemble test is run and before any tuned GNN score)
- Question: do the graph descriptors still help when models are combined? Nothing is trained; saved predictions with the fixed settings.
- An ensemble is the equal-weight mean of its models, each the mean of seeds 0 and 1, formed once with real and once with shuffled GI.
- 1. Main test: all six table models, and all six plus the GNN, on the nine libraries. Rule as for the libraries: median gain in R2 >= 0.01
  and a gain in >= 8/9 libraries at both pressures. Six families: the table models with saved predictions, median >= 0.01 and >= 5/6.
- 2. All 63 combinations of the six table models, without and with the GNN: only the spread of the gain is reported. No best combination
  is chosen or quoted as a result, because it would be chosen on the test scores.
- Tuning outcome so far (nine libraries, real GI): LightGBM 0.695 -> 0.709 and 0.773 -> 0.776; MLP 0.692 -> 0.672 and 0.773 -> 0.773.
  Real over shuffled GI after tuning: LightGBM +0.048 and +0.053 (9/9, 9/9), MLP +0.046 and +0.043 (8/9, 8/9).
- Change of the plan of 2026-12-26: the main text keeps the fixed settings for all models, as in all other results. The tuned results are
  given in one sentence and one supplementary table, all three models, whatever the tuned GNN shows. Decided after the LightGBM and MLP
  outcome and before the GNN outcome; reason: one set of settings throughout the paper, and tuning changed little.
- Code: scripts/ensemble_test.py.

## 2026-12-27 Outcome of the ensemble test; EXPLORATORY combined model chosen without the test library (written before it is run)
- Outcome (nine libraries, real against shuffled GI): six table models +0.033 and +0.033 (8/9, 8/9, rule met); with the GNN +0.024 (7/9, rule
  not met) and +0.024 (8/9, met); six families +0.044 (6/6) and +0.030 (5/6), met. Mean gain positive in 63/63 combinations at both
  pressures, also with the GNN. The full ensemble is less accurate than the GNN alone.
- Seen before this test: the ranking of all combinations by their test scores; best LightGBM+MLP+GNN, 0.764 and 0.825. This score is
  not used as a result, because the combination was found on the test scores.
- Now: for each library the combination is chosen by its mean R2 on the other eight libraries (average of 0.9 and 5.8 bar) and scored on the
  library left out. Candidates: all 63 combinations of the six table models, each without and with the GNN, and the GNN alone. No score on
  the test library is used; the models scored on the other eight had it among their training data, as in every leave-one-out test.
- Fixed reading: "more accurate on average than the GNN alone" is written only if the mean R2 exceeds that of the five-seed GNN by at least
  0.01 at both pressures. The number of libraries with a higher score is always given. The same choice is made with shuffled GI.
- This is the last analysis; results are frozen after it and the tuned GNN.
- Code: scripts/ensemble_nested.py.

## 2026-12-27 Tuning report: faster script (no change of method)
- The tuning run finished (GNN 12:04). scripts/summarize_tune.py compared structure names one by one and would have needed days on the
  full dataset. It was stopped; it now matches structures by row number. On the test project the report is identical.
- Nothing was trained again; predictions and chosen settings are unchanged. The outcome is reported as decided earlier today.
