#!/bin/bash
# ASOCA L1 基准实验 runner：normal 前 10 例 × (stage1 pper4 + stage2 full)。
# 每卡一个 worker，串行处理分配给它的 case；每个 case 依次跑
# stage1 训练 → stage1 3D 指标 → stage2 训练 → stage2 2D 指标，并记录 wall-clock 时间。
#
# 用法（项目根目录）：
#   bash scripts/asoca/run_asoca_l1.sh <gpu> <case1> <case2> ...
# 环境变量：
#   ASOCA_ROOT   数据根目录（默认 /media/F/sj/Data/dalitang_data/rot_dsa_data/flow）
#   PY           解释器（默认 .pixi/envs/default/bin/python）
set -u
cd "$(dirname "$0")/.."

mkdir -p outputs/asoca/l1

PY="${PY:-.pixi/envs/default/bin/python}"
ASOCA_ROOT="${ASOCA_ROOT:-/media/F/sj/Data/dalitang_data/rot_dsa_data/flow}"
STAGE1_CFG=dev_grid_views/stage1-hashgrid_regular_and_depth_regular/best_pper4.yaml
STAGE2_CFG=configs/gen_4d_output_all/flow-mlp-stage2-flow.yaml

GPU="$1"; shift
CASES=("$@")

log() { echo "[$(date +%H:%M:%S)] $*"; }

run_case() {
    local case="$1"
    local data="$ASOCA_ROOT/$case"
    local s1="asoca/l1/${case}_stage1"
    local s2="asoca/l1/${case}_stage2"

    log "=== $case stage1 训练 (GPU $GPU) ==="
    local t0=$(date +%s)
    CUDA_VISIBLE_DEVICES=$GPU "$PY" main.py fit \
        --config "$STAGE1_CFG" --data.path "$data" \
        -n "$s1" --overwrite_output > "outputs/asoca/l1/${case}_stage1.log" 2>&1
    local rc=$?
    local t1=$(date +%s)
    [ $rc -ne 0 ] && { log "!! $case stage1 FAILED ($rc)"; return 1; }
    log "   stage1 done in $(( (t1-t0)/60 ))m$(( (t1-t0)%60 ))s"

    local s1ckpt=$(ls -t "outputs/$s1/checkpoints/"*.ckpt 2>/dev/null | head -1)
    [ -z "$s1ckpt" ] && { log "!! $case stage1 无 ckpt"; return 1; }

    log "=== $case stage1 3D 指标 ==="
    VOL3D_OUT="outputs/$s1/vol3d" VOL3D_PHASE=0.0 CUDA_VISIBLE_DEVICES=$GPU \
        "$PY" scripts/eval/export_volume_3d_metrics.py validate \
        --config "$STAGE1_CFG" --data.path "$data" --ckpt_path "$s1ckpt" \
        > "outputs/asoca/l1/${case}_stage1_3d.log" 2>&1
    log "   stage1 3D done"

    log "=== $case stage2 训练 (full: 全帧+gate) ==="
    t0=$(date +%s)
    CUDA_VISIBLE_DEVICES=$GPU "$PY" main.py fit \
        --config "$STAGE2_CFG" --data.path "$data" \
        --model.initialize_from "outputs/$s1" \
        --data.parser.init_args.spliter.init_args.end_frame 180 \
        -n "$s2" --overwrite_output > "outputs/asoca/l1/${case}_stage2.log" 2>&1
    rc=$?
    t1=$(date +%s)
    [ $rc -ne 0 ] && { log "!! $case stage2 FAILED ($rc)"; return 1; }
    log "   stage2 done in $(( (t1-t0)/60 ))m$(( (t1-t0)%60 ))s"

    local s2ckpt=$(ls -t "outputs/$s2/checkpoints/"*.ckpt 2>/dev/null | head -1)
    [ -z "$s2ckpt" ] && { log "!! $case stage2 无 ckpt"; return 1; }

    log "=== $case stage2 2D 指标 ==="
    GRID_EVAL_OUT="outputs/$s2/grid_eval" GRID_EVAL_TIME_THRESHOLD=0.22 \
        CUDA_VISIBLE_DEVICES=$GPU "$PY" scripts/eval/stage2_grid_eval.py validate \
        --config "$STAGE2_CFG" --data.path "$data" --ckpt_path "$s2ckpt" \
        > "outputs/asoca/l1/${case}_stage2_2d.log" 2>&1
    log "=== $case 全部完成 ==="
}

for c in "${CASES[@]}"; do
    run_case "$c" || log "!! $c 流程失败，继续下一个"
done
log "worker (GPU $GPU) 结束，共 ${#CASES[@]} case"
