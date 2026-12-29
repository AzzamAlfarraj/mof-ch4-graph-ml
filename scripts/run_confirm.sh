#!/usr/bin/env bash
# Confirmatory overnight run (pre-registered in docs/decisions.md, 2026-10-12). Two parallel tracks, stage-marked;
# no new split starts after the deadline. Re-running skips finished stages.
#   CPU: HGB x5 seeds (G14; all sets incl. RAC, local/nonlocal, no-LJ) -> HGB other targets -> LightGBM x3 ->
#        HGB x5 (G10) -> ExtraTrees x2 -> XGBoost x3 -> RandomForest x2
#   GPU: cheap checks (4 CPU workers) -> GNN element classes x3 -> MLP with input limits x3
# Thread budget: 18 (CPU track) + 4 (GPU track) + 1 per check worker, on 24 cores.
# Usage , from the project root, inside tmux:     bash scripts/run_confirm.sh
# Progress: cat results/diagnostics/confirm_v2.log             Report: results/diagnostics/REPORT_confirm_v2.txt
set -u
cd "$(dirname "$0")/.."
HOURS=${HOURS:-11.5}
RAW=data/raw/kou2026_figshare29937104
TABLES=$RAW/tables
SPEC=data/interim/features_v4/features.csv.gz
BONDS=data/interim/features_bonds_v2/features.csv.gz
GRAPHS=data/processed/graphs_v1/graphs.npz
RAC=$(ls "$TABLES"/*hemical*escriptor*.csv 2>/dev/null | head -1)
DIAG=results/diagnostics
STAGES=$DIAG/stages_confirm_v2
LOG=$DIAG/confirm_v2.log
mkdir -p "$STAGES"
DEADLINE=$(python3 -c "import time; print(int(time.time() + $HOURS * 3600))")
CORE="G+C,G+C+B,G+C+GI,G+C+B+D+ALL+T,G+C+B+GIperm,G+C+B+D"
ALLSETS="$CORE,G+C+B+GI-noLJ,G+C+B+GIlocal,G+C+B+GInonlocal,G+R,G+R+GI,G+C+B+R"
FOUR="G+C+B,G+C+GI,G+C+B+D+ALL+T,G+C+B+GIperm"
GROUPED="leave_family_out,leave_topology_out"
CM=(uv run python scripts/confirm_models.py --tables "$TABLES" --graph "$SPEC" --bonds "$BONDS" --rac "$RAC"
    --deadline "$DEADLINE")

stage () {   # stage NAME command...
  local name=$1; shift
  if [ -f "$STAGES/$name.done" ]; then echo "$(date '+%F %T') skip  $name (already done)" | tee -a "$LOG"; return 0; fi
  echo "$(date '+%F %T') start $name" | tee -a "$LOG"
  if "$@" > "$DIAG/confirm_v2_$name.log" 2>&1; then
    touch "$STAGES/$name.done"; echo "$(date '+%F %T') done  $name" | tee -a "$LOG"
  else
    echo "$(date '+%F %T') FAILED $name (see $DIAG/confirm_v2_$name.log)" | tee -a "$LOG"
  fi
}

cpu_track () {
  export OMP_NUM_THREADS=18 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1     # thread budget: 18 cores for the tree models
  stage C1_hgb_g14     "${CM[@]}" --model hgb  --seeds 0,1,2,3,4 --sets "$ALLSETS" --targets g09,g58 --threads 18 --tag hgb_g14_conf
  stage C2_hgb_other   "${CM[@]}" --model hgb  --seeds 0 --sets "$CORE" --targets g001,g44,g9,g65 --threads 18 --tag hgb_other_conf
  stage C3_lgbm        "${CM[@]}" --model lgbm --seeds 0,1,2 --sets "$FOUR" --targets g09,g58 --threads 18 --tag lgbm_conf
  stage C4_hgb_g10     "${CM[@]}" --model hgb  --seeds 0,1,2,3,4 --sets "$CORE" --targets g09,g58 --geomset intensive --threads 18 --tag hgb_g10_conf
  stage C5_et          "${CM[@]}" --model et   --seeds 0,1 --sets "$FOUR" --targets g09,g58 --split-types "$GROUPED" --threads 18 --tag et_conf
  stage C6_xgb         "${CM[@]}" --model xgb  --seeds 0,1,2 --sets "$FOUR" --targets g09,g58 --threads 18 --tag xgb_conf
  stage C7_rf          "${CM[@]}" --model rf   --seeds 0,1 --sets "$FOUR" --targets g09,g58 --split-types "$GROUPED" --threads 18 --tag rf_conf
}

gpu_track () {
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1      # checks: 4 single-thread workers
  stage N0_cheap_checks uv run python scripts/cheap_checks.py --workers 4
  export OMP_NUM_THREADS=4                                                  # GNN / MLP: 4 CPU threads
  for s in 0 1 2; do
    stage "N1_gnn_eclass_s$s" uv run python scripts/gnn_train.py --tables "$TABLES" --graph "$SPEC" --bonds "$BONDS" \
          --graphs "$GRAPHS" --variant GNN+G+C --clip --element-classes --seed "$s" --save-preds --deadline "$DEADLINE" \
          --tag "gnn_eclass_clip_s${s}_v2"
  done
  stage N2_mlp_limits "${CM[@]}" --model mlp --seeds 0,1,2 --sets "G+C+B,G+C+B+D+ALL+T" --targets g001,g09,g58 --threads 4 --tag mlp_limits_conf
}

echo "$(date '+%F %T') ===== confirm start (deadline in $HOURS h; RAC file: ${RAC:-NOT FOUND}) =====" | tee -a "$LOG"
cpu_track &
PC=$!
gpu_track &
PG=$!
wait $PC $PG
{ echo "CONFIRMATORY REPORT  $(date '+%F %T')"; echo; cat "$LOG"; echo
  uv run python scripts/summarize_confirm.py
  echo; echo "################ cheap checks"; cat "$DIAG/confirm_v2_N0_cheap_checks.log"
} > "$DIAG/REPORT_confirm_v2.txt" 2>&1
echo "$(date '+%F %T') report written: $DIAG/REPORT_confirm_v2.txt" | tee -a "$LOG"
