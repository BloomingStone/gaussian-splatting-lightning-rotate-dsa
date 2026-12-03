#!/bin/bash
# 补跑所有「ckpt 有但 metrics 缺」的 stage2/joint grid eval（幂等）。
# stage2 用 stage2-flow 配置，joint 用 joint 配置。
# 用法: bash scripts/training/run_asoca_backfill_eval.sh <gpu>
set -u
cd "$(dirname "$0")/../.."

GPU="$1"
PY="${PY:-pixi run python}"
ASOCA_ROOT="${ASOCA_ROOT:-/media/F/sj/Data/dalitang_data/rot_dsa_data/flow}"
GRID_EVAL=scripts/eval/stage2_grid_eval.py
[[ -f "$GRID_EVAL" ]] || GRID_EVAL=scripts/stage2_grid_eval.py

log() { echo "[$(date +%H:%M:%S)] $*"; }

for scheme in stage2 joint; do
    if [ "$scheme" = stage2 ]; then
        CFG=configs/gen_4d_output_all/flow-mlp-stage2-flow.yaml
    else
        CFG=configs/gen_4d_output_all/flow-mlp-joint.yaml
    fi
    for d in outputs/asoca/l2-mult/*_${scheme}; do
        [ -d "$d" ] || continue
        [ -f "$d/grid_eval/metrics.json" ] && continue
        ck=$(ls -t "$d/checkpoints/"*.ckpt 2>/dev/null | head -1)
        [ -z "$ck" ] && continue
        name=$(basename "$d")
        if [ "$scheme" = stage2 ]; then case="${name%_stage2}"; else case="${name%_joint}"; fi
        data="$ASOCA_ROOT/$case"
        log "=== $case $scheme eval 补跑 ==="
        GRID_EVAL_OUT="$d/grid_eval" GRID_EVAL_TIME_THRESHOLD=0.22 \
            CUDA_VISIBLE_DEVICES=$GPU $PY $GRID_EVAL validate \
            --config "$CFG" --data.path "$data" --ckpt_path "$ck" \
            > "outputs/asoca/l2-mult/${case}_${scheme}_eval.log" 2>&1 \
            || log "!! $case $scheme eval FAILED"
    done
done
log "补跑结束"
