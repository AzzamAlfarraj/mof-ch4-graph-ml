#!/usr/bin/env bash
# EXPLORATORY overnight run on the nine source libraries: more data or more variety; the remaining models, pressures and GNN
# variants on the same nine splits. Finished stages are skipped when this is run again. Decision entry: 2026-12-25.
#   CPU: C1 HGB ladder -> C2 HGB variety -> C3 HGB other pressures -> C4 XGBoost -> C5 ExtraTrees -> C6 Random Forest
#   GPU: G0-G2 GNN element classes -> G3-G4 GNN seeds 3, 4 -> M MLP -> H0-H2 hybrid GNN
# Usage , from the project root, inside tmux:   bash scripts/run_lib9.sh
# Progress: cat results/diagnostics/lib9.log                Report: results/diagnostics/REPORT_lib9.txt
set -u
cd "$(dirname "$0")/.."
NAME=lib9
RAW=data/raw/kou2026_figshare29937104
TABLES=$RAW/tables
SPEC=data/interim/features_v4/features.csv.gz
BONDS=data/interim/features_bonds_v2/features.csv.gz
GRAPHS=data/processed/graphs_v1/graphs.npz
RAC="$TABLES/Chemical descriptors.csv"
DIAG=results/diagnostics; STAGES=$DIAG/stages_$NAME; LOG=$DIAG/$NAME.log
mkdir -p "$STAGES"
CM=(uv run python scripts/confirm_models.py --tables "$TABLES" --graph "$SPEC" --bonds "$BONDS" --rac "$RAC"
    --split-types leave_library_out)
GN=(uv run python scripts/gnn_train.py --tables "$TABLES" --graph "$SPEC" --bonds "$BONDS" --graphs "$GRAPHS" --clip
    --split-types leave_library_out --save-preds)
THREE="G+C+B,G+C+B+D+ALL+T,G+C+B+GIperm"

stage () {   # stage STAGENAME command...
  local s=$1; shift
  if [ -f "$STAGES/$s.done" ]; then echo "$(date '+%F %T') skip  $s" | tee -a "$LOG"; return 0; fi
  echo "$(date '+%F %T') start $s" | tee -a "$LOG"
  if "$@" > "$DIAG/${NAME}_$s.log" 2>&1; then
    touch "$STAGES/$s.done"; echo "$(date '+%F %T') done  $s" | tee -a "$LOG"
  else
    echo "$(date '+%F %T') FAILED $s (see $DIAG/${NAME}_$s.log)" | tee -a "$LOG"
  fi
}

cpu_track () {
  export OMP_NUM_THREADS=18 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  stage C1_ladder   "${CM[@]}" --model hgb --seeds 0,1,2,3,4 --threads 18 --targets g09,g58,g65 --sets "G,G+C,G+C+GI" --tag hgb_ladder_$NAME
  stage C2_variety  uv run python scripts/variety_models.py --tables "$TABLES" --graph "$SPEC" --bonds "$BONDS" --tag hgb_variety_$NAME
  stage C3_press    "${CM[@]}" --model hgb --seeds 0,1,2 --threads 18 --targets g001,g44,g9,g65 --sets "$THREE" --tag hgb_press_$NAME
  stage C4_xgb      "${CM[@]}" --model xgb --seeds 0,1,2 --threads 18 --targets g09,g58 --sets "$THREE" --tag xgb_$NAME
  stage C5_et       "${CM[@]}" --model et  --seeds 0,1   --threads 18 --targets g09,g58 --sets "$THREE" --tag et_$NAME
  stage C6_rf       "${CM[@]}" --model rf  --seeds 0,1   --threads 18 --targets g09,g58 --sets "$THREE" --tag rf_$NAME
}
gpu_track () {
  export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  for s in 0 1 2; do stage "G${s}_eclass" "${GN[@]}" --variant GNN+G+C --element-classes --seed "$s" --tag "gnn_eclass_s${s}_$NAME"; done
  for s in 3 4; do   stage "G${s}_gnn"    "${GN[@]}" --variant GNN+G+C --seed "$s" --tag "gnn_s${s}_$NAME"; done
  stage M_mlp "${CM[@]}" --model mlp --seeds 0,1,2 --threads 4 --targets g09,g58 --sets "$THREE" --tag mlp_$NAME
  for s in 0 1 2; do stage "H${s}_hybrid" "${GN[@]}" --variant GNN+G+C+B+GI --seed "$s" --tag "gnn_hybrid_s${s}_$NAME"; done
}

echo "$(date '+%F %T') ===== $NAME start =====" | tee -a "$LOG"
cpu_track & PC=$!
gpu_track & PG=$!
wait $PC $PG
{ echo "LIB9 REPORT  $(date '+%F %T')"; echo; cat "$LOG"; echo
  uv run python scripts/summarize_lib9.py
} > "$DIAG/REPORT_$NAME.txt" 2>&1
echo "$(date '+%F %T') ===== $NAME finished; report: $DIAG/REPORT_$NAME.txt =====" | tee -a "$LOG"
