#!/usr/bin/env bash
# EXPLORATORY: GNN trained on the three mutually consistent conditions only (0.9, 5.8, 65 bar), nine held-out source libraries.
# Finished stages are skipped when this is run again. Decision entry: docs/decisions.md, 2026-12-26 (label check).
# Usage , from the project root, inside tmux:   bash scripts/run_gnn3.sh
# Progress: cat results/diagnostics/gnn3.log
set -u
cd "$(dirname "$0")/.."
NAME=gnn3
TABLES=data/raw/kou2026_figshare29937104/tables
DIAG=results/diagnostics; STAGES=$DIAG/stages_$NAME; LOG=$DIAG/$NAME.log
mkdir -p "$STAGES"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "$(date '+%F %T') ===== $NAME start =====" | tee -a "$LOG"
for s in 0 1 2 3 4; do
  [ -f "$STAGES/s$s.done" ] && { echo "$(date '+%F %T') skip  s$s" | tee -a "$LOG"; continue; }
  echo "$(date '+%F %T') start s$s" | tee -a "$LOG"
  if uv run python scripts/gnn_train.py --tables "$TABLES" --graph data/interim/features_v4/features.csv.gz \
       --bonds data/interim/features_bonds_v2/features.csv.gz --graphs data/processed/graphs_v1/graphs.npz \
       --variant GNN+G+C --clip --seed "$s" --targets g09,g58,g65 --split-types leave_library_out --save-preds \
       --tag "gnn3_s$s" > "$DIAG/${NAME}_s$s.log" 2>&1; then
    touch "$STAGES/s$s.done"; echo "$(date '+%F %T') done  s$s" | tee -a "$LOG"
  else
    echo "$(date '+%F %T') FAILED s$s (see $DIAG/${NAME}_s$s.log)" | tee -a "$LOG"
  fi
done
echo "$(date '+%F %T') ===== $NAME end =====" | tee -a "$LOG"
