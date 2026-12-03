#!/bin/bash
# example_grids 3-seed 重跑：验证两阶段 vs joint 在单例合成数据上是否稳定。
# 每个 seed 串行: stage1(20000) -> stage2(10000, init from stage1) -> joint(20000) -> grid eval。
# 用法: bash scripts/run_example_grids_reseed.sh <gpu> <seed> <seed2> ...
set -u
cd "$(dirname "$0")/../.."

GPU="$1"; shift
SEEDS=("$@")
DATA=data/example_grids
STAGE1_CFG=dev_grid_views/stage1-hashgrid_regular_and_depth_regular/best_pper4.yaml
STAGE2_CFG=configs/gen_4d_output_all/flow-mlp-stage2-flow.yaml
JOINT_CFG=configs/gen_4d_output_all/flow-mlp-joint.yaml
PY="pixi run python"

log() { echo "[$(date +%H:%M:%S)] $*"; }

run_seed() {
    local seed="$1"
    local base="outputs/dev_grid_views/example_grids_reseed/seed${seed}"
    local name="dev_grid_views/example_grids_reseed/seed${seed}"   # -n 相对 outputs/

    # stage1 幂等：已有 ckpt 则跳过训练
    local s1ckpt_pre=$(ls -t "$base/stage1/checkpoints/"*.ckpt 2>/dev/null | head -1)
    if [ -z "$s1ckpt_pre" ]; then
        log "=== seed $seed stage1 训练 ==="
        CUDA_VISIBLE_DEVICES=$GPU $PY main.py fit --config "$STAGE1_CFG" --data.path "$DATA" \
            -n "$name/stage1" --overwrite_output --seed_everything "$seed" \
            > "outputs/dev_grid_views/example_grids_reseed/seed${seed}_stage1.log" 2>&1 \
            || { log "!! seed $seed stage1 FAILED"; return 1; }
    else
        log "seed $seed stage1 已有 ckpt，跳过"
    fi

    local s1ckpt=$(ls -t "$base/stage1/checkpoints/"*.ckpt 2>/dev/null | head -1)
    [ -z "$s1ckpt" ] && { log "!! seed $seed stage1 无 ckpt"; return 1; }

    log "=== seed $seed stage2 训练 (full 180帧 + gate) ==="
    CUDA_VISIBLE_DEVICES=$GPU $PY main.py fit --config "$STAGE2_CFG" --data.path "$DATA" \
        --model.initialize_from "$base/stage1" \
        --data.parser.init_args.spliter.init_args.end_frame 180 \
        -n "$name/stage2" --overwrite_output --seed_everything "$seed" \
        > "outputs/dev_grid_views/example_grids_reseed/seed${seed}_stage2.log" 2>&1 \
        || { log "!! seed $seed stage2 FAILED"; return 1; }

    log "=== seed $seed joint 训练 ==="
    CUDA_VISIBLE_DEVICES=$GPU $PY main.py fit --config "$JOINT_CFG" --data.path "$DATA" \
        -n "$name/joint" --overwrite_output --seed_everything "$seed" \
        > "outputs/dev_grid_views/example_grids_reseed/seed${seed}_joint.log" 2>&1 \
        || { log "!! seed $seed joint FAILED"; return 1; }

    local s2ckpt=$(ls -t "$base/stage2/checkpoints/"*.ckpt 2>/dev/null | head -1)
    local jckpt=$(ls -t "$base/joint/checkpoints/"*.ckpt 2>/dev/null | head -1)

    log "=== seed $seed grid eval (stage2 / joint) ==="
    GRID_EVAL_OUT="$base/stage2_grid_eval" GRID_EVAL_TIME_THRESHOLD=0.22 \
        CUDA_VISIBLE_DEVICES=$GPU $PY scripts/eval/stage2_grid_eval.py validate \
        --config "$STAGE2_CFG" --data.path "$DATA" --ckpt_path "$s2ckpt" \
        > "outputs/dev_grid_views/example_grids_reseed/seed${seed}_stage2_eval.log" 2>&1 \
        || log "!! seed $seed stage2 eval FAILED"
    GRID_EVAL_OUT="$base/joint_grid_eval" GRID_EVAL_TIME_THRESHOLD=0.22 \
        CUDA_VISIBLE_DEVICES=$GPU $PY scripts/eval/stage2_grid_eval.py validate \
        --config "$JOINT_CFG" --data.path "$DATA" --ckpt_path "$jckpt" \
        > "outputs/dev_grid_views/example_grids_reseed/seed${seed}_joint_eval.log" 2>&1 \
        || log "!! seed $seed joint eval FAILED"

    log "=== seed $seed 完成 ==="
}

for s in "${SEEDS[@]}"; do
    run_seed "$s" || log "!! seed $s 流程失败"
done
log "worker (GPU $GPU) 结束，seeds: ${SEEDS[*]}"
