#!/bin/bash
# joint-乘法 flow 的 3 种 lr 消融（每个 case 串行跑 3 个变体）。
#   lr1e-3 : 全 1e-3
#   lr5e-4 : 全 5e-4
#   split  : flow 分支 5e-4，其余(motion/gaussian) 1e-3
# 用法: bash scripts/training/run_joint_mult_lr.sh <gpu> <case1> <case2> ...
set -u
cd "$(dirname "$0")/../.."

GPU="$1"; shift
CASES=("$@")
PY="${PY:-pixi run python}"
ASOCA_ROOT="${ASOCA_ROOT:-/media/F/sj/Data/dalitang_data/rot_dsa_data/flow}"
CFG=configs/gen_4d_output_all/flow-mlp-joint-mult.yaml
GRID_EVAL=scripts/eval/stage2_grid_eval.py
[[ -f "$GRID_EVAL" ]] || GRID_EVAL=scripts/stage2_grid_eval.py

log() { echo "[$(date +%H:%M:%S)] $*"; }

run_variant() {
    local case="$1"; local tag="$2"; shift 2
    local data="$ASOCA_ROOT/$case"
    local out="asoca/l2-mult/${case}_jointmult_${tag}"
    log "=== $case joint-mult $tag ==="
    CUDA_VISIBLE_DEVICES=$GPU $PY main.py fit --config "$CFG" --data.path "$data" \
        "$@" -n "$out" --overwrite_output \
        > "outputs/asoca/l2-mult/${case}_jointmult_${tag}.log" 2>&1 \
        || { log "!! $case $tag FAILED"; return 1; }
    local ck=$(ls -t "outputs/$out/checkpoints/"*.ckpt 2>/dev/null | head -1)
    [ -z "$ck" ] && { log "!! $case $tag 无 ckpt"; return 1; }
    GRID_EVAL_OUT="outputs/$out/grid_eval" GRID_EVAL_TIME_THRESHOLD=0.22 \
        CUDA_VISIBLE_DEVICES=$GPU $PY $GRID_EVAL validate \
        --config "$CFG" --data.path "$data" --ckpt_path "$ck" \
        > "outputs/asoca/l2-mult/${case}_jointmult_${tag}_eval.log" 2>&1 \
        || log "!! $case $tag eval FAILED"
    log "=== $case $tag 完成 ==="
}

for case in "${CASES[@]}"; do
    run_variant "$case" lr1e-3 --model.renderer.init_args.optimization_config.lr 1e-3
    run_variant "$case" lr5e-4 --model.renderer.init_args.optimization_config.lr 5e-4
    run_variant "$case" split \
        --model.renderer.init_args.optimization_config.lr 1e-3 \
        --model.renderer.init_args.optimization_config.flow_lr 5e-4
done
log "GPU $GPU 结束: ${CASES[*]}"
