#!/usr/bin/env bash
# 构建 tiny-cuda-nn 静态库（BSD-3）到 third_party/tcnn/
#
#   bash cpp/scripts/build_tcnn.sh            # 默认 sm_75;sm_86
#   ARCHS="75" bash cpp/scripts/build_tcnn.sh # 只编 2080Ti
#
# 产物：
#   third_party/tcnn/include/                    头文件
#   third_party/tcnn/dependencies/               json / pcg32 / fmt 头
#   third_party/tcnn/lib/libtiny-cuda-nn.a       ~49MB (sm_75;sm_86)
#   third_party/tcnn/lib/libtiny-cuda-nn-resources.a
#   third_party/tcnn/lib/libfmt.a
#
# 踩坑记录（详见 docs/cpp_plan.md §1.0）：
#   - 必须 RTC=ON（默认），否则 CudaRtcKernel::set 缺符号
#   - 架构变量是 TCNN_CUDA_ARCHITECTURES，会自动探测 GPU 覆盖
#   - sparse-checkout 必须包含 dependencies，否则缺 json/pcg32
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${HERE}/third_party/tcnn"
SRC="${ROOT}/src"
ARCHS="${ARCHS:-75;86}"
REV="${REV:-68d4f0f1f81fa9085fff66077d9966c8323095bc}"
CMAKE_BIN="${CMAKE_BIN:-cmake}"

mkdir -p "${ROOT}/lib"

if [ ! -d "${SRC}/.git" ]; then
  echo "==> clone tiny-cuda-nn @ ${REV}"
  rm -rf "${SRC}"
  git clone --filter=blob:none --no-checkout https://github.com/NVlabs/tiny-cuda-nn.git "${SRC}"
  cd "${SRC}"
  # dependencies 里有 json / pcg32 等直接提交的头文件，必须一起 checkout
  git sparse-checkout init --cone
  git sparse-checkout set include src dependencies
  git checkout "${REV}"
  git submodule update --init --depth 1 dependencies/cutlass dependencies/fmt dependencies/cmrc
fi

echo "==> build (archs=${ARCHS})"
cd "${SRC}"
"${CMAKE_BIN}" -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DTCNN_BUILD_BENCHMARK=OFF \
  -DTCNN_BUILD_EXAMPLES=OFF \
  -DTCNN_BUILD_TESTS=OFF \
  -DTCNN_CUDA_ARCHITECTURES="${ARCHS}"
"${CMAKE_BIN}" --build build -j"$(nproc)"

echo "==> install to ${ROOT}"
rm -rf "${ROOT}/include" "${ROOT}/dependencies"
cp -r include "${ROOT}/include"
mkdir -p "${ROOT}/dependencies"
cp -r dependencies/json dependencies/pcg32 "${ROOT}/dependencies/"
cp -r dependencies/fmt/include/fmt "${ROOT}/dependencies/" 2>/dev/null || true
cp build/libtiny-cuda-nn.a build/libtiny-cuda-nn-resources.a "${ROOT}/lib/"
cp build/dependencies/fmt/libfmt.a "${ROOT}/lib/"

echo "==> done"
ls -lh "${ROOT}/lib/"
