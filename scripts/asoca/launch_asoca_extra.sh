#!/bin/bash
# 补跑 stage1 新消融变体：noconc-noscale / noconc-nodeform（40 例 × 2 变体）。
# 幂等逻辑会跳过已有的 4 变体(stage1) 与 stage2，只跑 2 个新变体。
set -u
cd /media/data3/sj/Code/GS-dev-contrast-flow
export ASOCA_ROOT=/media/data4/sj/Data/rot_dsa_data/flow
L2=scripts/run_asoca_l2.sh
mkdir -p logs

nohup bash -c "
  $L2 0 \
    asoca-normal__Normal_01__LCA asoca-normal__Normal_01__RCA \
    asoca-normal__Normal_02__LCA asoca-normal__Normal_02__RCA \
    asoca-normal__Normal_03__LCA asoca-normal__Normal_03__RCA \
    asoca-normal__Normal_04__LCA asoca-normal__Normal_04__RCA \
    asoca-normal__Normal_05__LCA asoca-normal__Normal_05__RCA || true
" > logs/w_extra0.log 2>&1 < /dev/null &
echo "w_extra0 pid=$!"

nohup bash -c "
  $L2 1 \
    asoca-normal__Normal_06__LCA asoca-normal__Normal_06__RCA \
    asoca-normal__Normal_07__LCA asoca-normal__Normal_07__RCA \
    asoca-normal__Normal_08__LCA asoca-normal__Normal_08__RCA \
    asoca-normal__Normal_09__LCA asoca-normal__Normal_09__RCA \
    asoca-normal__Normal_10__LCA asoca-normal__Normal_10__RCA || true
" > logs/w_extra1.log 2>&1 < /dev/null &
echo "w_extra1 pid=$!"

nohup bash -c "
  $L2 2 \
    asoca-normal__Normal_11__LCA asoca-normal__Normal_11__RCA \
    asoca-normal__Normal_12__LCA asoca-normal__Normal_12__RCA \
    asoca-normal__Normal_13__LCA asoca-normal__Normal_13__RCA \
    asoca-normal__Normal_14__LCA asoca-normal__Normal_14__RCA \
    asoca-normal__Normal_15__LCA asoca-normal__Normal_15__RCA || true
" > logs/w_extra2.log 2>&1 < /dev/null &
echo "w_extra2 pid=$!"

nohup bash -c "
  $L2 3 \
    asoca-normal__Normal_16__LCA asoca-normal__Normal_16__RCA \
    asoca-normal__Normal_17__LCA asoca-normal__Normal_17__RCA \
    asoca-normal__Normal_18__LCA asoca-normal__Normal_18__RCA \
    asoca-normal__Normal_19__LCA asoca-normal__Normal_19__RCA \
    asoca-normal__Normal_20__LCA asoca-normal__Normal_20__RCA || true
" > logs/w_extra3.log 2>&1 < /dev/null &
echo "w_extra3 pid=$!"

echo "ALL extra workers launched"
