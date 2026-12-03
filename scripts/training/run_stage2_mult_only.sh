#!/bin/bash
# stage2-乘法补充实验（补 LCA case，坐实「乘法 vs 加法」在 stage2 策略下）。
# 幂等：已有 metrics.json 则跳过。
# 用法: bash scripts/training/run_stage2_mult_only.sh <gpu> <case1> <case2> ...
set -u
cd "$(dirname "$0")/../.."

GPU="$1"; shift
CASES=("$@")
PY="${PY:-pixi run python}"
ASOCA_ROOT="${ASOCA_ROOT:-/media/F/sj/Data/dalitang_data/rot_dsa_data/flow}"
CFG=configs/gen_4d_output_all/flow-mlp-stage2-flow.yaml
GRID_EVAL=scripts/eval/stage2_grid_eval.py
[[ -f "$GRID_EVAL" ]] || GRID_EVAL=scripts/stage2_grid_eval.py

for case in "${CASES[@]}"; do
    out="asoca/l2-mult/${case}_stage2"
    data="$ASOCA_ROOT/$case"
    s1="outputs/asoca/l1/${case}_stage1"
    if [ -f "outputs/$out/grid_eval/metrics.json" ]; then
        echo "skip $case（已有 metrics）"; continue
    fi
    s1ckpt=$(ls -t "$s1/checkpoints/"*.ckpt 2>/dev/null | head -1)
    [ -z "$s1ckpt" ] && { echo "!! $case 无 stage1 ckpt"; continue; }
    echo "[$(date +%H:%M:%S)] === $case stage2-乘法 ==="
    CUDA_VISIBLE_DEVICES=$GPU $PY main.py fit --config "$CFG" --data.path "$data" \
        --model.initialize_from "$s1" \
        --data.parser.init_args.spliter.init_args.end_frame 180 \
        -n "$out" --overwrite_output \
        > "outputs/asoca/l2-mult/${case}_stage2.log" 2>&1 \
        || { echo "!! $case 训练 FAILED"; continue; }
    ck=$(ls -t "outputs/$out/checkpoints/"*.ckpt 2>/dev/null | head -1)
    [ -z "$ck" ] && { echo "!! $case 无 ckpt"; continue; }
    GRID_EVAL_OUT="outputs/$out/grid_eval" GRID_EVAL_TIME_THRESHOLD=0.22 \
        CUDA_VISIBLE_DEVICES=$GPU $PY $GRID_EVAL validate \
        --config "$CFG" --data.path "$data" --ckpt_path "$ck" \
        > "outputs/asoca/l2-mult/${case}_stage2_eval.log" 2>&1 \
        || echo "!! $case eval FAILED"
done
echo "GPU $GPU stage2-乘法结束: ${CASES[*]}"
