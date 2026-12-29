#!/usr/bin/env bash
# EXPLORATORY: equal small search over settings for LightGBM (CPU), the MLP and the GNN (GPU), nine held-out source libraries.
# Restarting continues where it stopped. Decision entry: docs/decisions.md, 2026-12-26 (tuning).
# Usage , from the project root, inside tmux:   bash scripts/run_tune.sh
set -u
cd "$(dirname "$0")/.."
RUN=${CH4_TUNE:-results/tune/tune9}; TABLES=data/raw/kou2026_figshare29937104/tables; EXTRA=${CH4_EXTRA:-}
mkdir -p "$RUN"; LOG=$RUN/tune.log
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
one () {   # model threads hours
  [ -f "$RUN/$1.done" ] && { echo "$(date '+%F %T') skip  $1" >> "$LOG"; return; }
  echo "$(date '+%F %T') start $1" >> "$LOG"
  if OMP_NUM_THREADS=$2 uv run python scripts/tune_models.py --model "$1" --run "$RUN" --threads "$2" --search-hours "$3" --tables "$TABLES" \
     --graph data/interim/features_v4/features.csv.gz --bonds data/interim/features_bonds_v2/features.csv.gz \
     --graphs data/processed/graphs_v1/graphs.npz $EXTRA >> "$RUN/$1.log" 2>&1
  then touch "$RUN/$1.done"; echo "$(date '+%F %T') done  $1" >> "$LOG"; else echo "$(date '+%F %T') FAILED $1 (see $RUN/$1.log)" >> "$LOG"; fi
}
echo "$(date '+%F %T') ===== tune start =====" >> "$LOG"
A=${CH4_THREADS:-16}; B=${CH4_THREADS:-3}
one lgbm $A 9 & one mlp $B 9 & one gnn $B 10 &
wait
grep -q FAILED "$LOG" || uv run python scripts/summarize_tune.py --run "$RUN" --tables "$TABLES" > "$RUN/REPORT_tune.txt" 2>&1 || echo "$(date '+%F %T') FAILED report" >> "$LOG"
echo "$(date '+%F %T') ===== tune end =====" >> "$LOG"
