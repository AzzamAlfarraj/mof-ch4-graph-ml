#!/usr/bin/env bash
# Round-2 analysis run (about 3-3.5 h): two tracks, stage-marked, thread budget 18 + 4 + 4x1.
#   CPU: D1 HGB x5 (step-like removal, nonlocal sub-blocks, per-atom RACs) -> D2 HGB x5 ladder (G, G+C, G+C+B, C+B+GI, GI)
#   GPU: Q quick analyses (combined bootstrap, grid breakdown, RAC coverage, identity tracing, bipartite, curve)
#        -> D3 MLP x3 with the permuted control
# Usage , from the project root, inside tmux:   bash scripts/run_day.sh
# Progress: cat results/diagnostics/day_v2.log            Report: results/diagnostics/REPORT_day_v2.txt
set -u
cd "$(dirname "$0")/.."
RAW=data/raw/kou2026_figshare29937104
TABLES=$RAW/tables
RAC=$(ls "$TABLES"/*hemical*escriptor*.csv 2>/dev/null | head -1)
DIAG=results/diagnostics
STAGES=$DIAG/stages_day_v2
LOG=$DIAG/day_v2.log
mkdir -p "$STAGES"
CM=(uv run python scripts/confirm_models.py --tables "$TABLES" --graph data/interim/features_v4/features.csv.gz
    --bonds data/interim/features_bonds_v2/features.csv.gz --rac "$RAC")
EXTRA="G+C+B,G+C+B+D+ALL+T,G+C+B+GIperm,G+C+B+GI-nostep,G+C+B+GInonlocal,G+C+B+GInonlocal-nostep,G+C+B+GInonlocal-noheat,G+C+B+GInonlocal-nocs,G+C+B+GInonlocal-noquant,G+R,G+Rpa,G+Rpa+GI"
LADDER="G,G+C,G+C+B,C+B+D+ALL+T,G+C+B+D+ALL+T"

stage () {
  local name=$1; shift
  if [ -f "$STAGES/$name.done" ]; then echo "$(date '+%F %T') skip  $name (already done)" | tee -a "$LOG"; return 0; fi
  echo "$(date '+%F %T') start $name" | tee -a "$LOG"
  if "$@" > "$DIAG/day_v2_$name.log" 2>&1; then
    touch "$STAGES/$name.done"; echo "$(date '+%F %T') done  $name" | tee -a "$LOG"
  else
    echo "$(date '+%F %T') FAILED $name (see $DIAG/day_v2_$name.log)" | tee -a "$LOG"
  fi
}

cpu_track () {
  export OMP_NUM_THREADS=18 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  stage D1_hgb_extra  "${CM[@]}" --model hgb --seeds 0,1,2,3,4 --sets "$EXTRA" --targets g09,g58 --threads 18 --tag hgb_extra_day
  stage D2_hgb_ladder "${CM[@]}" --model hgb --seeds 0,1,2,3,4 --sets "$LADDER" --targets g09,g58,g65 --threads 18 --tag hgb_ladder_day
}

gpu_track () {
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  stage Q_quick uv run python scripts/day_checks.py --workers 4
  export OMP_NUM_THREADS=4
  stage D3_mlp_perm "${CM[@]}" --model mlp --seeds 0,1,2 --sets "G+C+B,G+C+B+D+ALL+T,G+C+B+GIperm" --targets g09,g58 --threads 4 --tag mlp_perm_day
}

echo "$(date '+%F %T') ===== day run start (RAC: ${RAC:-NOT FOUND}) =====" | tee -a "$LOG"
cpu_track &
PC=$!
gpu_track &
PG=$!
wait $PC $PG
{ echo "ROUND-2 ANALYSIS REPORT  $(date '+%F %T')"; echo; cat "$LOG"; echo
  uv run python scripts/summarize_day.py
  echo; echo "################ quick analyses"; cat "$DIAG/day_v2_Q_quick.log"
} > "$DIAG/REPORT_day_v2.txt" 2>&1
echo "$(date '+%F %T') report written: $DIAG/REPORT_day_v2.txt" | tee -a "$LOG"
