#!/bin/bash
# 批量: 提取 joint + stage1 的 volume(time_s=2s, phase=0) 并计算形状/拓扑指标。
# 每个 case 输出 scripts/asoca_results/shape/<case>.json (含 stage1 与 joint 两个 name)。
# 用法: bash scripts/batch_extract_3d_compare.sh <gpu> <case1> <case2> ...
set -u
cd "$(dirname "$0")/.."
DATA=/media/data4/sj/Data/rot_dsa_data/flow
GPU="$1"; shift
PY=.pixi/envs/default/bin/python
JOINT_CFG=configs/gen_4d_output_all/flow-mlp-joint.yaml
STAGE1_CFG=dev_grid_views/stage1-hashgrid_regular_and_depth_regular/best_pper4.yaml
mkdir -p scripts/asoca_results/shape

log() { echo "[$(date +%H:%M:%S)] $*"; }

for case in "$@"; do
    data="$DATA/$case"
    jck=$(ls -t "outputs/asoca/l2/${case}_joint/checkpoints/"*.ckpt 2>/dev/null | head -1)
    sck=$(ls -t "outputs/asoca/l1/${case}_stage1/checkpoints/"*.ckpt 2>/dev/null | head -1)
    [ -z "$jck" ] && { log "!! $case 无 joint ckpt"; continue; }
    [ -z "$sck" ] && { log "!! $case 无 stage1 ckpt"; continue; }

    jvol="outputs/asoca/l2/${case}_joint/vol3d_t2s/density_time2.0s_phase0.0.nii.gz"
    svol="outputs/asoca/l1/${case}_stage1/vol3d_t2s/density_time2.0s_phase0.0.nii.gz"
    shape="scripts/asoca_results/shape/${case}_t2s.json"

    if [ ! -f "$jvol" ]; then
        log "$case joint 提取"
        EXTRACT_OUT="outputs/asoca/l2/${case}_joint/vol3d_t2s" EXTRACT_TIME_S=2.0 EXTRACT_PHASE=0.0 \
            CUDA_VISIBLE_DEVICES=$GPU "$PY" scripts/eval/stage2_extract_volume.py validate \
            --config "$JOINT_CFG" --data.path "$data" --ckpt_path "$jck" \
            > "logs/extract_${case}_joint.log" 2>&1 || log "!! $case joint 提取失败"
    fi
    if [ ! -f "$svol" ]; then
        log "$case stage1 提取"
        EXTRACT_OUT="outputs/asoca/l1/${case}_stage1/vol3d_t2s" EXTRACT_TIME_S=2.0 EXTRACT_PHASE=0.0 \
            CUDA_VISIBLE_DEVICES=$GPU "$PY" scripts/eval/stage2_extract_volume.py validate \
            --config "$STAGE1_CFG" --data.path "$data" --ckpt_path "$sck" \
            > "logs/extract_${case}_stage1.log" 2>&1 || log "!! $case stage1 提取失败"
    fi
    if [ ! -f "$shape" ]; then
        log "$case 形状指标"
        CUDA_VISIBLE_DEVICES=$GPU "$PY" scripts/eval/compute_shape_metrics.py \
            --gt "$data/coronary_label.nii.gz" \
            --vols "stage1:$svol" "joint:$jvol" \
            --thr 0.0344 --tau 1.0 2.0 --json "$shape" \
            > "logs/shape_${case}.log" 2>&1 || log "!! $case 形状指标失败"
    fi
    log "$case 完成"
done
log "worker (GPU $GPU) 结束，共 $# case"
