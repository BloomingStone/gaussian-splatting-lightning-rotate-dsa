#!/bin/bash
# dalitang 全量启动：L1 补跑 Normal_15 + L2 消融 40 例。
# GPU0 先跑 L1 Normal_15（2 case），再跑 L2 消融 Normal_01~04；
# GPU1/2/3 分片跑 L2 消融 Normal_05~20。
# L2 消融定义：stage1 4 变体(spike/noscale/noconc/nodeform) + stage2 3 变体
#   base(180帧+无gate) / base-gate(=L1 stage2 复用, 不重复跑) / joint(从零+无smooth)。
set -u
cd /media/data3/sj/Code/GS-dev-contrast-flow
export ASOCA_ROOT=/media/data4/sj/Data/rot_dsa_data/flow
mkdir -p outputs/asoca/l1 outputs/asoca/l2 logs

L1=scripts/asoca/run_asoca_l1.sh
L2=scripts/asoca/run_asoca_l2.sh

# 每个 worker 后台启动，日志写 logs/
nohup bash -c "
  $L1 0 asoca-normal__Normal_15__LCA asoca-normal__Normal_15__RCA || true
  $L2 0 \
    asoca-normal__Normal_01__LCA asoca-normal__Normal_01__RCA \
    asoca-normal__Normal_02__LCA asoca-normal__Normal_02__RCA \
    asoca-normal__Normal_03__LCA asoca-normal__Normal_03__RCA \
    asoca-normal__Normal_04__LCA asoca-normal__Normal_04__RCA || true
" > logs/w0.log 2>&1 < /dev/null &
echo "w0 started pid=$!"

nohup bash -c "
  $L2 1 \
    asoca-normal__Normal_05__LCA asoca-normal__Normal_05__RCA \
    asoca-normal__Normal_06__LCA asoca-normal__Normal_06__RCA \
    asoca-normal__Normal_07__LCA asoca-normal__Normal_07__RCA \
    asoca-normal__Normal_08__LCA asoca-normal__Normal_08__RCA \
    asoca-normal__Normal_09__LCA asoca-normal__Normal_09__RCA || true
" > logs/w1.log 2>&1 < /dev/null &
echo "w1 started pid=$!"

nohup bash -c "
  $L2 2 \
    asoca-normal__Normal_10__LCA asoca-normal__Normal_10__RCA \
    asoca-normal__Normal_11__LCA asoca-normal__Normal_11__RCA \
    asoca-normal__Normal_12__LCA asoca-normal__Normal_12__RCA \
    asoca-normal__Normal_13__LCA asoca-normal__Normal_13__RCA \
    asoca-normal__Normal_14__LCA asoca-normal__Normal_14__RCA || true
" > logs/w2.log 2>&1 < /dev/null &
echo "w2 started pid=$!"

nohup bash -c "
  $L2 3 \
    asoca-normal__Normal_15__LCA asoca-normal__Normal_15__RCA \
    asoca-normal__Normal_16__LCA asoca-normal__Normal_16__RCA \
    asoca-normal__Normal_17__LCA asoca-normal__Normal_17__RCA \
    asoca-normal__Normal_18__LCA asoca-normal__Normal_18__RCA \
    asoca-normal__Normal_19__LCA asoca-normal__Normal_19__RCA \
    asoca-normal__Normal_20__LCA asoca-normal__Normal_20__RCA || true
" > logs/w3.log 2>&1 < /dev/null &
echo "w3 started pid=$!"

echo "ALL workers launched"
