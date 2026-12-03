#!/bin/bash
# ASOCA Normal 全量对比（幂等）：stage2 乘法 flow vs joint，覆盖 LCA/RCA。
# 每个 case 串行: stage2(10000) -> stage2 eval -> joint(20000) -> joint eval。
# 幂等：stage2 / joint 的 grid_eval/metrics.json 已存在则跳过对应部分。
# 用法: bash scripts/training/run_asoca_mult_vs_joint_idem.sh <gpu> <case1> <case2> ...
set -u
cd "$(dirname "$0")/../.."

GPU="$1"; shift
CASES=("$@")
PY="${PY:-.pixi/envs/default/bin/python}"
ASOCA_ROOT="${ASOCA_ROOT:-/media/data4/sj/Data/rot_dsa_data/flow}"
STAGE2_CFG=configs/gen_4d_output_all/flow-mlp-stage2-flow.yaml
JOINT_CFG=configs/gen_4d_output_all/flow-mlp-joint.yaml
GRID_EVAL=scripts/eval/stage2_grid_eval.py
[[ -f "$GRID_EVAL" ]] || GRID_EVAL=scripts/stage2_grid_eval.py
mkdir -p outputs/asoca/l2-mult

log() { echo "[$(date +%H:%M:%S)] $*"; }

run_stage2() {
    local c="$1"
    local data="$ASOCA_ROOT/$c" s1="outputs/asoca/l1/${c}_stage1"
    local out="asoca/l2-mult/${c}_stage2"
    if [ -f "outputs/$out/grid_eval/metrics.json" ]; then
        log "skip $c stage2（已有）"; return 0
    fi
    local s1ckpt=$(ls -t "$s1/checkpoints/"*.ckpt 2>/dev/null | head -1)
    [ -z "$s1ckpt" ] && { log "!! $c 无 stage1 ckpt"; return 1; }
    log "=== $c stage2 乘法 flow ==="
    CUDA_VISIBLE_DEVICES=$GPU $PY main.py fit --config "$STAGE2_CFG" --data.path "$data" \
        --model.initialize_from "$s1" \
        --data.parser.init_args.spliter.init_args.end_frame 180 \
        -n "$out" --overwrite_output > "outputs/asoca/l2-mult/${c}_stage2.log" 2>&1 \
        || { log "!! $c stage2 FAILED"; return 1; }
    local ck=$(ls -t "outputs/$out/checkpoints/"*.ckpt 2>/dev/null | head -1)
    [ -z "$ck" ] && { log "!! $c stage2 无 ckpt"; return 1; }
    GRID_EVAL_OUT="outputs/$out/grid_eval" GRID_EVAL_TIME_THRESHOLD=0.22 \
        CUDA_VISIBLE_DEVICES=$GPU $PY $GRID_EVAL validate \
        --config "$STAGE2_CFG" --data.path "$data" --ckpt_path "$ck" \
        > "outputs/asoca/l2-mult/${c}_stage2_eval.log" 2>&1 \
        || log "!! $c stage2 eval FAILED"
}

run_joint() {
    local c="$1"
    local data="$ASOCA_ROOT/$c"
    local out="asoca/l2-mult/${c}_joint"
    if [ -f "outputs/$out/grid_eval/metrics.json" ]; then
        log "skip $c joint（已有）"; return 0
    fi
    log "=== $c joint ==="
    CUDA_VISIBLE_DEVICES=$GPU $PY main.py fit --config "$JOINT_CFG" --data.path "$data" \
        -n "$out" --overwrite_output > "outputs/asoca/l2-mult/${c}_joint.log" 2>&1 \
        || { log "!! $c joint FAILED"; return 1; }
    local ck=$(ls -t "outputs/$out/checkpoints/"*.ckpt 2>/dev/null | head -1)
    [ -z "$ck" ] && { log "!! $c joint 无 ckpt"; return 1; }
    GRID_EVAL_OUT="outputs/$out/grid_eval" GRID_EVAL_TIME_THRESHOLD=0.22 \
        CUDA_VISIBLE_DEVICES=$GPU $PY $GRID_EVAL validate \
        --config "$JOINT_CFG" --data.path "$data" --ckpt_path "$ck" \
        > "outputs/asoca/l2-mult/${c}_joint_eval.log" 2>&1 \
        || log "!! $c joint eval FAILED"
}

for c in "${CASES[@]}"; do
    run_stage2 "$c" || log "!! $c stage2 失败"
    run_joint "$c" || log "!! $c joint 失败"
    log "=== $c 完成 ==="
done
log "worker (GPU $GPU) 结束: ${#CASES[@]} case"
