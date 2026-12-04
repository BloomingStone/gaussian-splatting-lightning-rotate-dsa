# 简化构建（本机无 cmake，直接用 g++/nvcc）。
#
#   make                 # Step 1: 读包 + 相机自检（纯 CPU）
#   make deform          # Step 2: 形变场（需要 third_party/tcnn）
#   make render          # Step 3: 投影/光栅化前向
#   make volume          # Step 4: 3D 体素化前向
#   make run / run-deform / run-render / run-volume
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

CU_SRC     := src/deform.cu src/raster.cu src/voxel.cu src/gaussians.cu src/loss.cu \
              src/densify.cu \
              $(RASTER_SRC) $(VOXEL_SRC)
CU_OBJ     := $(patsubst %.cu,$(BUILD)/%.o,$(CU_SRC))

EXPORT_DIR ?= /tmp/cpp_export

.PHONY: s11 run-s11 all run run-deform run-render run-volume run-bwd s6 run-s6 s7 run-s7 \
        s8 run-s8 clean deform render volume bwd
all: $(BUILD)/verify_package

$(BUILD):
	mkdir -p $(BUILD)

# ---- 通用：.cu → .o ----
$(BUILD)/%.o: %.cu
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

# ---- Step 1：纯 CPU ----
$(BUILD)/verify_package: src/model.cpp src/camera.cpp src/verify_package.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $^ -o $@

run: $(BUILD)/verify_package
	./$(BUILD)/verify_package $(EXPORT_DIR)

# ---- Step 2：形变场（需要 tcnn 静态库）----
deform: $(BUILD)/verify_deform
$(BUILD)/verify_deform: src/verify_deform.cpp src/model.cpp src/camera.cpp \
                        $(BUILD)/src/deform.o | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $^ $(TCNN_LIBS) -lstdc++ -o $@

run-deform: $(BUILD)/verify_deform
	./$(BUILD)/verify_deform $(EXPORT_DIR)

# ---- Step 5：形变场反向 ----
bwd: $(BUILD)/verify_deform_bwd
$(BUILD)/verify_deform_bwd: src/verify_deform_bwd.cpp src/model.cpp src/camera.cpp \
                        $(BUILD)/src/deform.o | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $^ $(TCNN_LIBS) -lstdc++ -o $@

run-bwd: $(BUILD)/verify_deform_bwd
	./$(BUILD)/verify_deform_bwd $(EXPORT_DIR)

# ---- Step 6：渲染+形变联合反向 ----
s6: $(BUILD)/verify_step6
$(BUILD)/verify_step6: src/verify_step6.cpp src/model.cpp src/camera.cpp \
                        $(BUILD)/src/deform.o $(BUILD)/src/raster.o \
                        $(BUILD)/src/gaussians.o \
                        $(patsubst %.cu,$(BUILD)/%.o,$(RASTER_SRC)) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $^ $(TCNN_LIBS) -lstdc++ -o $@

# ---- Step 7：图像损失 ----
s7: $(BUILD)/verify_loss
$(BUILD)/verify_loss: src/verify_loss.cpp src/model.cpp src/camera.cpp \
                        $(BUILD)/src/deform.o $(BUILD)/src/raster.o \
                        $(BUILD)/src/gaussians.o $(BUILD)/src/loss.o \
                        $(patsubst %.cu,$(BUILD)/%.o,$(RASTER_SRC)) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $^ $(TCNN_LIBS) -lstdc++ -o $@

run-s7: $(BUILD)/verify_loss
	./$(BUILD)/verify_loss $(EXPORT_DIR)
	./$(BUILD)/verify_loss $(EXPORT_DIR) l2

run-s6: $(BUILD)/verify_step6
	./$(BUILD)/verify_step6 $(EXPORT_DIR)
	./$(BUILD)/verify_step6 $(EXPORT_DIR) mult

# ---- Step 8：densify / prune / density reset ----
s8: $(BUILD)/verify_densify
$(BUILD)/verify_densify: src/verify_densify.cpp src/model.cpp src/camera.cpp \
                        $(BUILD)/src/densify.o | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $^ -lstdc++ -o $@

run-s8: $(BUILD)/verify_densify
	./$(BUILD)/verify_densify $(EXPORT_DIR)

# ---- Step 9：端到端 CLI（体素化 + 渲染 + NIfTI）----
xgs: $(BUILD)/xgs
$(BUILD)/xgs: src/xgs_main.cpp src/pipeline.cu src/nifti.cpp src/model.cpp \
              src/train_pkg.cpp src/trainer.cu \
              src/camera.cpp $(BUILD)/src/deform.o $(BUILD)/src/raster.o \
              $(BUILD)/src/voxel.o $(BUILD)/src/gaussians.o \
              $(BUILD)/src/densify.o $(BUILD)/src/loss.o \
              $(BUILD)/src/depth_reg.o \
              $(patsubst %.cu,$(BUILD)/%.o,$(RASTER_SRC)) \
              $(patsubst %.cu,$(BUILD)/%.o,$(VOXEL_SRC)) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $^ $(TCNN_LIBS) -lz -lstdc++ -o $@

# ---- Step 11：沿射线深度正则 ----
s11: $(BUILD)/verify_depth
$(BUILD)/verify_depth: src/verify_depth.cpp $(BUILD)/src/depth_reg.o | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $^ -lstdc++ -o $@

run-xgs: $(BUILD)/xgs
	./$(BUILD)/xgs info --export $(EXPORT_DIR)
	./$(BUILD)/xgs extract --export $(EXPORT_DIR) --out /tmp/xgs_out

# ---- Step 3：投影 + 光栅化前向 ----
render: $(BUILD)/verify_render
$(BUILD)/verify_render: src/verify_render.cpp src/model.cpp src/camera.cpp \
                        $(BUILD)/src/deform.o $(BUILD)/src/raster.o \
                        $(BUILD)/src/gaussians.o \
                        $(patsubst %.cu,$(BUILD)/%.o,$(RASTER_SRC)) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $^ $(TCNN_LIBS) -lstdc++ -o $@

run-render: $(BUILD)/verify_render
	./$(BUILD)/verify_render $(EXPORT_DIR)

# ---- Step 4：3D 体素化前向 ----
volume: $(BUILD)/verify_volume
$(BUILD)/verify_volume: src/verify_volume.cpp src/model.cpp src/camera.cpp \
                        $(BUILD)/src/deform.o $(BUILD)/src/voxel.o \
                        $(BUILD)/src/gaussians.o \
                        $(patsubst %.cu,$(BUILD)/%.o,$(VOXEL_SRC)) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $^ $(TCNN_LIBS) -lstdc++ -o $@

run-volume: $(BUILD)/verify_volume
	./$(BUILD)/verify_volume $(EXPORT_DIR)

clean:
	rm -rf $(BUILD)
