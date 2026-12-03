#!/bin/bash
# 对 joint-mult 已训练 ckpt 补跑 grid eval（幂等：已有 metrics.json 则跳过）。
# 用法: bash scripts/training/run_joint_mult_eval.sh <gpu>
set -u
cd "$(dirname "$0")/../.."

GPU="$1"
CASES="${CASES:-asoca-normal__Normal_01__LCA asoca-normal__Normal_05__RCA}"
TAGS="lr1e-3 lr5e-4 split"
PY="${PY:-pixi run python}"
ASOCA_ROOT="${ASOCA_ROOT:-/media/F/sj/Data/dalitang_data/rot_dsa_data/flow}"
CFG=configs/gen_4d_output_all/flow-mlp-joint-mult.yaml
GRID_EVAL=scripts/eval/stage2_grid_eval.py

for case in $CASES; do
    for tag in $TAGS; do
        out="asoca/l2-mult/${case}_jointmult_${tag}"
        if [ -f "outputs/$out/grid_eval/metrics.json" ]; then
            echo "skip $case $tag（已有 metrics）"; continue
        fi
        ck=$(ls -t "outputs/$out/checkpoints/"*.ckpt 2>/dev/null | head -1)
        [ -z "$ck" ] && { echo "!! $case $tag 无 ckpt"; continue; }
        echo "[$(date +%H:%M:%S)] === $case $tag eval ==="
        GRID_EVAL_OUT="outputs/$out/grid_eval" GRID_EVAL_TIME_THRESHOLD=0.22 \
            CUDA_VISIBLE_DEVICES=$GPU $PY $GRID_EVAL validate \
            --config "$CFG" --data.path "$ASOCA_ROOT/$case" --ckpt_path "$ck" \
            > "outputs/asoca/l2-mult/${case}_jointmult_${tag}_eval.log" 2>&1 \
            || echo "!! $case $tag eval FAILED"
    done
done
echo "eval 重跑结束"
