#!/bin/bash
# ASOCA 小规模对比：stage2 乘法 flow (lr=5e-4 默认) vs joint，LCA/RCA 都测。
# 每个数据点串行: stage2(10000, init stage1) -> stage2 grid eval -> joint(20000) -> joint grid eval。
# 用法: bash scripts/training/run_asoca_mult_vs_joint.sh <gpu> <case1> <case2> ...
set -u
cd "$(dirname "$0")/../.."

GPU="$1"; shift
CASES=("$@")
PY="${PY:-pixi run python}"
ASOCA_ROOT="${ASOCA_ROOT:-/media/F/sj/Data/dalitang_data/rot_dsa_data/flow}"
STAGE2_CFG=configs/gen_4d_output_all/flow-mlp-stage2-flow.yaml
JOINT_CFG=configs/gen_4d_output_all/flow-mlp-joint.yaml
GRID_EVAL=scripts/eval/stage2_grid_eval.py
mkdir -p outputs/asoca/l2-mult

log() { echo "[$(date +%H:%M:%S)] $*"; }

run_point() {
    local case="$1"
    local data="$ASOCA_ROOT/$case"
    local s1="outputs/asoca/l1/${case}_stage1"
    local s2="asoca/l2-mult/${case}_stage2"
    local jn="asoca/l2-mult/${case}_joint"

    local s1ckpt=$(ls -t "$s1/checkpoints/"*.ckpt 2>/dev/null | head -1)
    [ -z "$s1ckpt" ] && { log "!! $case 无 stage1 ckpt"; return 1; }

    log "=== $case stage2 乘法 flow 训练 ==="
    CUDA_VISIBLE_DEVICES=$GPU $PY main.py fit --config "$STAGE2_CFG" --data.path "$data" \
        --model.initialize_from "$s1" \
        --data.parser.init_args.spliter.init_args.end_frame 180 \
        -n "$s2" --overwrite_output > "outputs/asoca/l2-mult/${case}_stage2.log" 2>&1 \
        || { log "!! $case stage2 FAILED"; return 1; }

    local s2ckpt=$(ls -t "outputs/$s2/checkpoints/"*.ckpt 2>/dev/null | head -1)
    [ -z "$s2ckpt" ] && { log "!! $case stage2 无 ckpt"; return 1; }

    log "=== $case stage2 grid eval ==="
    GRID_EVAL_OUT="outputs/$s2/grid_eval" GRID_EVAL_TIME_THRESHOLD=0.22 \
        CUDA_VISIBLE_DEVICES=$GPU $PY $GRID_EVAL validate \
        --config "$STAGE2_CFG" --data.path "$data" --ckpt_path "$s2ckpt" \
        > "outputs/asoca/l2-mult/${case}_stage2_eval.log" 2>&1 \
        || log "!! $case stage2 eval FAILED"

    log "=== $case joint 训练 ==="
    CUDA_VISIBLE_DEVICES=$GPU $PY main.py fit --config "$JOINT_CFG" --data.path "$data" \
        -n "$jn" --overwrite_output > "outputs/asoca/l2-mult/${case}_joint.log" 2>&1 \
        || { log "!! $case joint FAILED"; return 1; }

    local jckpt=$(ls -t "outputs/$jn/checkpoints/"*.ckpt 2>/dev/null | head -1)
    [ -z "$jckpt" ] && { log "!! $case joint 无 ckpt"; return 1; }

    log "=== $case joint grid eval ==="
    GRID_EVAL_OUT="outputs/$jn/grid_eval" GRID_EVAL_TIME_THRESHOLD=0.22 \
        CUDA_VISIBLE_DEVICES=$GPU $PY $GRID_EVAL validate \
        --config "$JOINT_CFG" --data.path "$data" --ckpt_path "$jckpt" \
        > "outputs/asoca/l2-mult/${case}_joint_eval.log" 2>&1 \
        || log "!! $case joint eval FAILED"

    log "=== $case 完成 ==="
}

for c in "${CASES[@]}"; do
    run_point "$c" || log "!! $c 失败"
done
log "worker (GPU $GPU) 结束: ${CASES[*]}"
