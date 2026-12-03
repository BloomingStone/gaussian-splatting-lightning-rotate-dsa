#!/bin/bash
# joint-乘法（split lr: flow 5e-4 + motion 1e-3）补充实验，补足「乘法 vs 加法」在 joint 策略下的样本。
# 幂等：已有 metrics.json 则跳过。
# 用法: bash scripts/training/run_joint_mult_split.sh <gpu> <case1> <case2> ...
set -u
cd "$(dirname "$0")/../.."

GPU="$1"; shift
CASES=("$@")
PY="${PY:-pixi run python}"
ASOCA_ROOT="${ASOCA_ROOT:-/media/F/sj/Data/dalitang_data/rot_dsa_data/flow}"
CFG=configs/gen_4d_output_all/flow-mlp-joint-mult.yaml
GRID_EVAL=scripts/eval/stage2_grid_eval.py
[[ -f "$GRID_EVAL" ]] || GRID_EVAL=scripts/stage2_grid_eval.py

for case in "${CASES[@]}"; do
    out="asoca/l2-mult/${case}_jointmult_split"
    data="$ASOCA_ROOT/$case"
    if [ -f "outputs/$out/grid_eval/metrics.json" ]; then
        echo "skip $case（已有 metrics）"; continue
    fi
    echo "[$(date +%H:%M:%S)] === $case joint-mult split ==="
    CUDA_VISIBLE_DEVICES=$GPU $PY main.py fit --config "$CFG" --data.path "$data" \
        --model.renderer.init_args.optimization_config.lr 1e-3 \
        --model.renderer.init_args.optimization_config.flow_lr 5e-4 \
        -n "$out" --overwrite_output \
        > "outputs/asoca/l2-mult/${case}_jointmult_split.log" 2>&1 \
        || { echo "!! $case 训练 FAILED"; continue; }
    ck=$(ls -t "outputs/$out/checkpoints/"*.ckpt 2>/dev/null | head -1)
    [ -z "$ck" ] && { echo "!! $case 无 ckpt"; continue; }
    GRID_EVAL_OUT="outputs/$out/grid_eval" GRID_EVAL_TIME_THRESHOLD=0.22 \
        CUDA_VISIBLE_DEVICES=$GPU $PY $GRID_EVAL validate \
        --config "$CFG" --data.path "$data" --ckpt_path "$ck" \
        > "outputs/asoca/l2-mult/${case}_jointmult_split_eval.log" 2>&1 \
        || echo "!! $case eval FAILED"
done
echo "GPU $GPU joint-mult split 结束: ${CASES[*]}"
