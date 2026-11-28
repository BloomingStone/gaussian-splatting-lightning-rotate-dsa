#!/bin/bash
# 批量补算形状拓扑指标（NSD/ASSD/w1_len/topology）
# 对每例的 L2 stage1 4 变体 + L1 stage1(如有) 调用 compute_shape_metrics.py，
# 输出 JSON 到 scripts/asoca_results/shape/<case>.json
set -u
cd /media/data3/sj/Code/GS-dev-contrast-flow
DATA=/media/data4/sj/Data/rot_dsa_data/flow
PY=.pixi/envs/default/bin/python
SHAPE_OUT=scripts/asoca_results/shape
mkdir -p "$SHAPE_OUT"

run_one() {
    local case="$1"
    local gt="$DATA/$case/coronary_label.nii.gz"
    local out="$SHAPE_OUT/$case.json"
    [ -f "$out" ] && { echo "skip $case"; return; }
    local vols=""
    local l1="outputs/asoca/l1/${case}_stage1/vol3d/density_phase0.000.nii.gz"
    [ -f "$l1" ] && vols="$vols pper4:$l1"
    for v in spike abl-noscale abl-noconc abl-nodeform; do
        local p="outputs/asoca/l2/${case}_${v}/vol3d/density_phase0.000.nii.gz"
        [ -f "$p" ] && vols="$vols ${v}:$p"
    done
    [ -z "$vols" ] && { echo "novol $case"; return; }
    "$PY" scripts/eval/compute_shape_metrics.py --gt "$gt" --vols $vols \
        --thr 0.0344 --tau 1.0 2.0 --json "$out" > "$SHAPE_OUT/$case.log" 2>&1
    echo "done $case"
}
export -f run_one
export PY SHAPE_OUT DATA

cases=$(ls "$DATA" | grep '^asoca-normal')
: > /tmp/shape_tasks.txt
for c in $cases; do echo "$c" >> /tmp/shape_tasks.txt; done
echo "任务数: $(wc -l < /tmp/shape_tasks.txt)"
cat /tmp/shape_tasks.txt | xargs -P 8 -d '\n' -n 1 bash -c 'run_one "$@"' _
echo "ALL SHAPE DONE"
