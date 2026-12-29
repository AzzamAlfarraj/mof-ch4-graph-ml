#!/usr/bin/env bash
# EXPLORATORY: do the gains hold when whole source libraries are held out, for delivered methane, and without m29?
# Finished stages are skipped when this is run again. Decision entry: docs/decisions.md, 2026-12-25.
#   CPU: A1 HGB x5 on 9 libraries (g09, g58, wc1) -> A2 HGB x5 delivered methane on the original 6 families
#        -> A3 HGB x5 on 9 libraries without m29 -> A4 LightGBM x3 on 9 libraries
#   GPU: B0-B2 GNN+G+C with input limits, seeds 0-2, on 9 libraries
# Usage , from the project root, inside tmux:   bash scripts/run_library.sh
# Progress: cat results/diagnostics/library.log             Report: results/diagnostics/REPORT_library.txt
set -u
cd "$(dirname "$0")/.."
NAME=library
RAW=data/raw/kou2026_figshare29937104
TABLES=$RAW/tables
SPEC=data/interim/features_v4/features.csv.gz
BONDS=data/interim/features_bonds_v2/features.csv.gz
GRAPHS=data/processed/graphs_v1/graphs.npz
RAC="$TABLES/Chemical descriptors.csv"
DIAG=results/diagnostics; STAGES=$DIAG/stages_$NAME; LOG=$DIAG/$NAME.log
mkdir -p "$STAGES"
CM=(uv run python scripts/confirm_models.py --tables "$TABLES" --graph "$SPEC" --bonds "$BONDS" --rac "$RAC")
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
  stage A1_hgb       "${CM[@]}" --model hgb  --seeds 0,1,2,3,4 --threads 18 --targets g09,g58,wc1 --sets "$THREE" \
                     --split-types leave_library_out --tag hgb_$NAME
  stage A2_hgb_wc1   "${CM[@]}" --model hgb  --seeds 0,1,2,3,4 --threads 18 --targets wc1 --sets "$THREE" \
                     --split-types leave_family_out --tag hgb_wc1_family_$NAME
  stage A3_hgb_nom29 "${CM[@]}" --model hgb  --seeds 0,1,2,3,4 --threads 18 --targets g09,g58 --sets "$THREE" \
                     --split-types leave_library_out --drop-key-prefix m29_ --tag hgb_nom29_$NAME
  stage A4_lgbm      "${CM[@]}" --model lgbm --seeds 0,1,2 --threads 18 --targets g09,g58 --sets "$THREE" \
                     --split-types leave_library_out --tag lgbm_$NAME
}
gpu_track () {
  export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  for s in 0 1 2; do
    stage "B${s}_gnn" uv run python scripts/gnn_train.py --tables "$TABLES" --graph "$SPEC" --bonds "$BONDS" \
          --graphs "$GRAPHS" --variant GNN+G+C --clip --seed "$s" --split-types leave_library_out --save-preds \
          --tag "gnn_s${s}_$NAME"
  done
}

echo "$(date '+%F %T') ===== $NAME start =====" | tee -a "$LOG"
cpu_track & PC=$!
gpu_track & PG=$!
wait $PC $PG
{ echo "LIBRARY REPORT  $(date '+%F %T')"; echo; cat "$LOG"; echo
  uv run python scripts/summarize_library.py --tables "$TABLES"
} > "$DIAG/REPORT_$NAME.txt" 2>&1
echo "$(date '+%F %T') ===== $NAME finished; report: $DIAG/REPORT_$NAME.txt =====" | tee -a "$LOG"
