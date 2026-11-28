#!/bin/bash
# 补跑 liuchaoson Normal_02_LCA 的 stage2 消融 5 变体（initialize_from 已补齐 ckpt）
set -u
cd "$(dirname "$0")/.."
PY=.pixi/envs/default/bin/python
DATA=/media/F/sj/Data/dalitang_data/rot_dsa_data/flow/asoca-normal__Normal_02__LCA
S1=outputs/asoca/l1/asoca-normal__Normal_02__LCA_stage1
STAGE2_CFG=configs/gen_4d_output_all/flow-mlp-stage2-flow.yaml
JOINT_CFG=configs/gen_4d_output_all/flow-mlp-joint.yaml
GPU=0
mkdir -p outputs/asoca/l2

run_one() {
    local name="$1" cfg="$2"; shift 2
    local extra=("$@")
    local out="asoca/l2/asoca-normal__Normal_02__LCA_${name}"
    echo "[$(date +%H:%M:%S)] $name 训练"
    CUDA_VISIBLE_DEVICES=$GPU "$PY" main.py fit --config "$cfg" --data.path "$DATA" \
        -n "$out" --overwrite_output "${extra[@]}" \
        > "outputs/asoca/l2/asoca-normal__Normal_02__LCA_${name}.log" 2>&1 || { echo "!! $name FAILED"; return 1; }
    local ckpt=$(ls -t "outputs/$out/checkpoints/"*.ckpt 2>/dev/null | head -1)
    [ -z "$ckpt" ] && { echo "!! $name 无 ckpt"; return 1; }
    echo "[$(date +%H:%M:%S)] $name 2D 指标"
    GRID_EVAL_OUT="outputs/$out/grid_eval" GRID_EVAL_TIME_THRESHOLD=0.22 \
        CUDA_VISIBLE_DEVICES=$GPU "$PY" scripts/eval/stage2_grid_eval.py validate \
        --config "$cfg" --data.path "$DATA" --ckpt_path "$ckpt" "${extra[@]}" \
        >> "outputs/asoca/l2/asoca-normal__Normal_02__LCA_${name}.log" 2>&1
    echo "[$(date +%H:%M:%S)] $name 完成"
}

run_one base "$STAGE2_CFG" --model.initialize_from "$S1"
run_one full-nogate-nosmooth "$STAGE2_CFG" --model.initialize_from "$S1" \
    --data.parser.init_args.spliter.init_args.end_frame 180 \
    --model.metric.init_args.w_flow_gate 0.0
run_one full-smooth "$STAGE2_CFG" --model.initialize_from "$S1" \
    --data.parser.init_args.spliter.init_args.end_frame 180 \
    --model.renderer.init_args.deform_model_config.init_args.flow_temporal_smooth true \
    --model.metric.init_args.w_flow_spatial_smooth 1.0 \
    --model.metric.init_args.w_flow_temporal_smooth 1.0
run_one full-smooth-nogate "$STAGE2_CFG" --model.initialize_from "$S1" \
    --data.parser.init_args.spliter.init_args.end_frame 180 \
    --model.metric.init_args.w_flow_gate 0.0 \
    --model.renderer.init_args.deform_model_config.init_args.flow_temporal_smooth true \
    --model.metric.init_args.w_flow_spatial_smooth 1.0 \
    --model.metric.init_args.w_flow_temporal_smooth 1.0
run_one joint "$JOINT_CFG"
echo "ALL DONE"
