#!/bin/bash
# 单阶段全帧 + LR sweep：不区分 2.1/2.2，直接全 180 帧训练，扫学习率看是否避免 m 坍缩。
# Usage: bash scripts/training/run_stage2_lr_sweep.sh <gpu> <case>
set -u
cd "$(dirname "$0")/../.."

GPU="$1"; shift
CASE="$1"; shift
LRS=("${@:-1e-3 5e-4 1e-4 5e-5 1e-5}")
PY="${PY:-.pixi/envs/default/bin/python}"
DATA_ROOT="${ASOCA_ROOT:-/media/data4/sj/Data/rot_dsa_data/flow}"
DATA="$DATA_ROOT/$CASE"
CFG=configs/gen_4d_output_all/flow-mlp-stage2-flow.yaml
S1="outputs/asoca/l1/${CASE}_stage1"
GRID_EVAL=scripts/eval/stage2_grid_eval.py
[[ -f "$GRID_EVAL" ]] || GRID_EVAL=scripts/stage2_grid_eval.py
LOG_DIR=outputs/asoca/l2-mult/lr_sweep
mkdir -p "$LOG_DIR"

log() { echo "[$(date +%H:%M:%S)] $*"; }

for LR in "${LRS[@]}"; do
    TAG="full180_lr${LR}"
    OUT="asoca/l2-mult/${CASE}_${TAG}"
    log "$CASE full-180 single-stage lr=$LR 训练"
    CUDA_VISIBLE_DEVICES="$GPU" "$PY" main.py fit \
        --config "$CFG" --data.path "$DATA" \
        --model.initialize_from "$S1" \
        --data.parser.init_args.spliter.init_args.start_frame 0 \
        --data.parser.init_args.spliter.init_args.end_frame 180 \
        --model.renderer.init_args.deform_model_config.init_args.flow_multiplicative true \
        --model.renderer.init_args.optimization_config.lr "$LR" \
        --model.metric.init_args.w_flow_gate 0.0 \
        --max_steps 10000 \
        -n "$OUT" --overwrite_output \
        > "$LOG_DIR/${CASE}_${TAG}.log" 2>&1 || { log "!! $TAG 训练失败"; continue; }

    CKPT=$(ls -t "outputs/$OUT/checkpoints/"*.ckpt 2>/dev/null | head -1)
    [ -z "$CKPT" ] && { log "!! $TAG 无 ckpt"; continue; }

    log "$TAG grid eval"
    GRID_EVAL_OUT="outputs/$OUT/grid_eval" GRID_EVAL_TIME_THRESHOLD=0.22 \
        CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$GRID_EVAL" validate \
        --config "$CFG" --data.path "$DATA" --ckpt_path "$CKPT" \
        --data.parser.init_args.spliter.init_args.start_frame 0 \
        --data.parser.init_args.spliter.init_args.end_frame 180 \
        --model.renderer.init_args.deform_model_config.init_args.flow_multiplicative true \
        --model.metric.init_args.w_flow_gate 0.0 \
        > "$LOG_DIR/${CASE}_${TAG}_eval.log" 2>&1 || log "!! $TAG eval 失败"
    log "$TAG 完成"
done
log "LR sweep 结束: ${LRS[*]}"
