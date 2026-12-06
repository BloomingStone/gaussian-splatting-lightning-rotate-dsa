# 简化构建（本机无 cmake，直接用 nvcc/g++）。
#
#   make            # 构建 build/xgs（端到端 CLI：train / extract / render / info）
#   make run-train  # 用 EXPORT_DIR 里的训练包跑一遍训练
#   make run-xgs    # info + 导出 NIfTI
#   make clean
#
# 先准备 tcnn（约 5 分钟）：
#   ARCHS="75;86" bash scripts/build_tcnn.sh

CXX      ?= g++
NVCC     ?= nvcc
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Iinclude -Ithird_party
BUILD    := build

TCNN      := third_party/tcnn
GLM       := third_party/glm
ARCH      ?= sm_75
# --expt-relaxed-constexpr 必开：glm 的矩阵运算大量依赖 constexpr；
# 缺这个 flag 时 nvcc 在 device 端会**静默算出错误结果**（协方差全为 0）。
# --use_fast_math 与 gs_ct_rasterizer 官方 setup.py 保持一致。
NVCCFLAGS := -std=c++17 -O3 --use_fast_math --expt-relaxed-constexpr \
             -Iinclude -Ithird_party -I$(GLM) \
             -I$(TCNN)/include -I$(TCNN)/dependencies -arch=$(ARCH)
TCNN_LIBS := $(TCNN)/lib/libtiny-cuda-nn.a $(TCNN)/lib/libtiny-cuda-nn-resources.a \
             $(TCNN)/lib/libfmt.a -lcudart -lcuda -lnvrtc

# fact-gs 光栅器（MIT），逐文件编成 .o 再链接
RASTER_SRC := third_party/gs_ct_rasterizer/optim_to_render.cu \
              third_party/gs_ct_rasterizer/bin_and_sort_gaussians.cu \
              third_party/gs_ct_rasterizer/rasterize.cu
VOXEL_SRC  := third_party/gs_voxelizer/optim_to_render.cu \
              third_party/gs_voxelizer/bin_and_sort_gaussians.cu \
              third_party/gs_voxelizer/voxelize.cu

# 两个后端都定义了 `__global__ get_tile_bin_edges`，同时链接必然重复定义。
# 不动 vendored 源码，只给 voxelizer 后端及其调用方（src/voxel.cu）加一个重命名宏。
VOXEL_DEFINE := -Dget_tile_bin_edges=get_tile_bin_edges_vox
$(BUILD)/third_party/gs_voxelizer/%.o: NVCCFLAGS += $(VOXEL_DEFINE)
$(BUILD)/src/voxel.o: NVCCFLAGS += $(VOXEL_DEFINE)

CU_SRC := src/deform.cu src/raster.cu src/voxel.cu src/gaussians.cu src/loss.cu \
          src/densify.cu src/depth_reg.cu $(RASTER_SRC) $(VOXEL_SRC)
CU_OBJ := $(patsubst %.cu,$(BUILD)/%.o,$(CU_SRC))

EXPORT_DIR ?= /tmp/cpp_train
STEPS      ?= 20000

.PHONY: all xgs run-train run-xgs clean

all: $(BUILD)/xgs

$(BUILD):
	mkdir -p $(BUILD)

# ---- 通用：.cu → .o ----
$(BUILD)/%.o: %.cu
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

# ---- 端到端 CLI ----
xgs: $(BUILD)/xgs
$(BUILD)/xgs: src/xgs_main.cpp src/pipeline.cu src/nifti.cpp src/model.cpp \
              src/train_pkg.cpp src/trainer.cu src/camera.cpp src/png.cpp \
              $(BUILD)/src/deform.o $(BUILD)/src/raster.o \
              $(BUILD)/src/voxel.o $(BUILD)/src/gaussians.o \
              $(BUILD)/src/densify.o $(BUILD)/src/loss.o \
              $(BUILD)/src/depth_reg.o \
              $(patsubst %.cu,$(BUILD)/%.o,$(RASTER_SRC)) \
              $(patsubst %.cu,$(BUILD)/%.o,$(VOXEL_SRC)) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $^ $(TCNN_LIBS) -lz -lstdc++ -o $@

run-train: $(BUILD)/xgs
	./$(BUILD)/xgs train --export $(EXPORT_DIR) --steps $(STEPS)

run-xgs: $(BUILD)/xgs
	./$(BUILD)/xgs info --export $(EXPORT_DIR)
	./$(BUILD)/xgs extract --export $(EXPORT_DIR) --out /tmp/xgs_out

clean:
	rm -rf $(BUILD)
