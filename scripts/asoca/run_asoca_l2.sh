#!/bin/bash
# ASOCA L2 消融实验：normal 全量 × (stage1 消融 4 变体 + stage2 消融 3 变体)。
# 复用 L1 已跑好的 stage1 pper4（outputs/asoca/l1/<case>_stage1）与 stage2 full
# （outputs/asoca/l1/<case>_stage2）。
#
# stage1 消融（3D 指标）：
#   spike        : 无 depth_scale/conc + 原形变场(2048/非周期)
#   abl-noscale  : 无 depth_scale
#   abl-noconc   : 无 depth_conc
#   abl-nodeform : 有 depth + 原形变场(2048/非周期)
# stage2 消融（2D 指标，smooth 为负面改动，三变体均无 smooth）：
#   base      : d_density(t) + full(180帧) + 无gate（本脚本新跑）
#   base-gate : d_density(t) + full(180帧) + gate（= L1 stage2，统计时复用，不重复跑）
#   joint     : 从零联合训练 motion+flow（本脚本新跑，CLI 覆盖去掉 smooth）
#
# 用法（项目根目录）：
#   bash scripts/asoca/run_asoca_l2.sh <gpu> <case1> <case2> ...
# 环境变量：ASOCA_ROOT / PY（同 run_asoca_l1.sh）
set -u
cd "$(dirname "$0")/.."
mkdir -p outputs/asoca/l2

PY="${PY:-.pixi/envs/default/bin/python}"
ASOCA_ROOT="${ASOCA_ROOT:-/media/F/sj/Data/dalitang_data/rot_dsa_data/flow}"
STAGE1_BASE_CFG=configs/dev_grid_views/hashgrid-adaptive-smooth/flow-mlp-stage1-hashgrid-depth.yaml
STAGE2_CFG=configs/gen_4d_output_all/flow-mlp-stage2-flow.yaml
JOINT_CFG=configs/gen_4d_output_all/flow-mlp-joint.yaml

GPU="$1"; shift
CASES=("$@")

log() { echo "[$(date +%H:%M:%S)] $*"; }

SMOOTH_DEFORM=(
    --model.renderer.init_args.deform_model_config.init_args.max_resolution 128
    --model.renderer.init_args.deform_model_config.init_args.max_rotation 0.3
    --model.renderer.init_args.deform_model_config.init_args.phase_periodic true
    --model.renderer.init_args.deform_model_config.init_args.phase_multires 4
)

# ---------- stage1 消融 ----------
run_stage1_ablation() {
    local case="$1" name="$2" conc="$3" scale="$4" use_smooth="$5"
    local data="$ASOCA_ROOT/$case"
    local out="asoca/l2/${case}_${name}"
    if [ -f "outputs/$out/vol3d/metrics3d.json" ]; then
        log "   $name stage1 消融已有 3D 指标，跳过"
        return 0
    fi
    local extra=(--model.metric.init_args.w_depth_conc "$conc"
                 --model.metric.init_args.w_depth_scale "$scale"
                 --model.metric.init_args.depth_scale_tau 1.054)
    [ "$use_smooth" = "1" ] && extra+=("${SMOOTH_DEFORM[@]}")

    log "=== $case $name stage1 消融训练 ==="
    CUDA_VISIBLE_DEVICES=$GPU "$PY" main.py fit \
        --config "$STAGE1_BASE_CFG" --data.path "$data" \
        -n "$out" --overwrite_output "${extra[@]}" \
        > "outputs/asoca/l2/${case}_${name}.log" 2>&1 || { log "!! $name FAILED"; return 1; }

    local ckpt=$(ls -t "outputs/$out/checkpoints/"*.ckpt 2>/dev/null | head -1)
    [ -z "$ckpt" ] && { log "!! $name 无 ckpt"; return 1; }
    VOL3D_OUT="outputs/$out/vol3d" VOL3D_PHASE=0.0 CUDA_VISIBLE_DEVICES=$GPU \
        "$PY" scripts/eval/export_volume_3d_metrics.py validate \
        --config "$STAGE1_BASE_CFG" --data.path "$data" --ckpt_path "$ckpt" \
        "${extra[@]}" >> "outputs/asoca/l2/${case}_${name}.log" 2>&1
    log "   $name 完成"
}

# ---------- stage2 消融 ----------
run_stage2_ablation() {
    local case="$1" name="$2" cfg="$3" use_init="$4"; shift 4
    local extra=("$@")
    local data="$ASOCA_ROOT/$case"
    local s1="asoca/l1/${case}_stage1"     # 复用 L1 的 stage1 pper4
    local out="asoca/l2/${case}_${name}"
    if [ -f "outputs/$out/grid_eval/metrics.json" ]; then
        log "   $name stage2 消融已有 2D 指标，跳过"
        return 0
    fi

    local init_args=()
    [ "$use_init" = "1" ] && init_args=(--model.initialize_from "outputs/$s1")

    log "=== $case $name stage2 消融训练 ==="
    CUDA_VISIBLE_DEVICES=$GPU "$PY" main.py fit \
        --config "$cfg" --data.path "$data" \
        "${init_args[@]}" \
        -n "$out" --overwrite_output "${extra[@]}" \
        > "outputs/asoca/l2/${case}_${name}.log" 2>&1 || { log "!! $name FAILED"; return 1; }

    local ckpt=$(ls -t "outputs/$out/checkpoints/"*.ckpt 2>/dev/null | head -1)
    [ -z "$ckpt" ] && { log "!! $name 无 ckpt"; return 1; }
    GRID_EVAL_OUT="outputs/$out/grid_eval" GRID_EVAL_TIME_THRESHOLD=0.22 \
        CUDA_VISIBLE_DEVICES=$GPU "$PY" scripts/eval/stage2_grid_eval.py validate \
        --config "$cfg" --data.path "$data" --ckpt_path "$ckpt" \
        "${extra[@]}" >> "outputs/asoca/l2/${case}_${name}.log" 2>&1
    log "   $name 完成"
}

run_case() {
    local case="$1"
    # stage1 消融（6 变体：以 noconc 为新 baseline，进一步分解 scale / deform 边际贡献）
    run_stage1_ablation "$case" spike            0.0   0.0   0 || true
    run_stage1_ablation "$case" abl-noscale      0.212 0.0   1 || true
    run_stage1_ablation "$case" abl-noconc       0.0   1.851 1 || true
    run_stage1_ablation "$case" abl-nodeform     0.212 1.851 0 || true
    run_stage1_ablation "$case" noconc-noscale   0.0   0.0   1 || true
    run_stage1_ablation "$case" noconc-nodeform  0.0   1.851 0 || true

    # stage2 消融（3 变体；joint 从零训，base 从 stage1 pper4 训）
    # base      : full(180帧) + 无gate（STAGE2_CFG 默认无 smooth）
    # base-gate : full(180帧) + gate = L1 stage2，本脚本不重复跑，统计时引用 L1
    # joint     : 从零联合，CLI 覆盖去掉 smooth
    run_stage2_ablation "$case" base "$STAGE2_CFG" 1 \
        --data.parser.init_args.spliter.init_args.end_frame 180 \
        --model.metric.init_args.w_flow_gate 0.0 || true
    run_stage2_ablation "$case" joint "$JOINT_CFG" 0 \
        --model.renderer.init_args.deform_model_config.init_args.flow_temporal_smooth false \
        --model.metric.init_args.w_flow_spatial_smooth 0.0 \
        --model.metric.init_args.w_flow_temporal_smooth 0.0 || true
    log "=== $case L2 全部完成 ==="
}

for c in "${CASES[@]}"; do
    run_case "$c" || log "!! $c 流程失败"
done
log "L2 worker (GPU $GPU) 结束，共 ${#CASES[@]} case"
