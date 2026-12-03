#!/bin/bash
# Normal_05_RCA stage2 变体实验（选项C 放开 bias + LR 调整）。
# 串行跑 3 个变体，每个: stage2 训练 -> grid eval。
#   learnbias : flow_learnable_bias=true, lr 保持默认 5e-4
#   lr1e-4    : lr=1e-4（bias 仍冻结）
#   lr2.5e-4  : lr=2.5e-4（bias 仍冻结）
# 用法: bash scripts/training/run_stage2_rca_variants.sh <gpu>
set -u
cd "$(dirname "$0")/../.."

GPU="$1"
CASE="${CASE:-asoca-normal__Normal_05__RCA}"
DATA="${DATA:-/media/F/sj/Data/dalitang_data/rot_dsa_data/flow/$CASE}"
S1="outputs/asoca/l1/${CASE}_stage1"
CFG=configs/gen_4d_output_all/flow-mlp-stage2-flow.yaml
GRID_EVAL=scripts/eval/stage2_grid_eval.py
PY="${PY:-pixi run python}"

log() { echo "[$(date +%H:%M:%S)] $*"; }

run_variant() {
    local tag="$1"; shift
    local out="asoca/l2-mult/${CASE}_stage2_${tag}"
    log "=== $CASE stage2 variant $tag ==="
    CUDA_VISIBLE_DEVICES=$GPU $PY main.py fit --config "$CFG" --data.path "$DATA" \
        --model.initialize_from "$S1" \
        --data.parser.init_args.spliter.init_args.end_frame 180 \
        "$@" -n "$out" --overwrite_output \
        > "outputs/asoca/l2-mult/${CASE}_stage2_${tag}.log" 2>&1 \
        || { log "!! $tag FAILED"; return 1; }
    local ck=$(ls -t "outputs/$out/checkpoints/"*.ckpt 2>/dev/null | head -1)
    [ -z "$ck" ] && { log "!! $tag 无 ckpt"; return 1; }
    GRID_EVAL_OUT="outputs/$out/grid_eval" GRID_EVAL_TIME_THRESHOLD=0.22 \
        CUDA_VISIBLE_DEVICES=$GPU $PY $GRID_EVAL validate \
        --config "$CFG" --data.path "$DATA" --ckpt_path "$ck" \
        > "outputs/asoca/l2-mult/${CASE}_stage2_${tag}_eval.log" 2>&1 \
        || log "!! $tag eval FAILED"
    log "=== $tag 完成 ==="
}

run_variant learnbias \
    --model.renderer.init_args.deform_model_config.init_args.flow_learnable_bias true

run_variant lr1e-4 \
    --model.renderer.init_args.optimization_config.lr 1e-4

run_variant lr2.5e-4 \
    --model.renderer.init_args.optimization_config.lr 2.5e-4

log "GPU $GPU 变体实验结束: $CASE"
