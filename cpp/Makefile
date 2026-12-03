# 简化构建（本机无 cmake，直接用 g++/nvcc）。
#
#   make                 # Step 1: 读包 + 相机自检（纯 CPU）
#   make deform          # Step 2: 形变场（需要 third_party/tcnn）
#   make run             # 跑 Step 1
#   make run-deform      # 跑 Step 2
#   make clean
#
# 先准备 tcnn（约 5 分钟）：
#   ARCHS="75;86" bash scripts/build_tcnn.sh

CXX      ?= g++
NVCC     ?= nvcc
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Iinclude -Ithird_party
BUILD    := build

TCNN      := third_party/tcnn
ARCH      ?= sm_75
NVCCFLAGS := -std=c++17 -O2 -Iinclude -Ithird_party -I$(TCNN)/include \
             -I$(TCNN)/dependencies -arch=$(ARCH)
TCNN_LIBS := $(TCNN)/lib/libtiny-cuda-nn.a $(TCNN)/lib/libtiny-cuda-nn-resources.a \
             $(TCNN)/lib/libfmt.a -lcudart -lcuda -lnvrtc

EXPORT_DIR ?= /tmp/cpp_export

.PHONY: all run run-deform clean deform
all: $(BUILD)/verify_package

$(BUILD):
	mkdir -p $(BUILD)

# ---- Step 1：纯 CPU ----
$(BUILD)/verify_package: src/model.cpp src/camera.cpp src/verify_package.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $^ -o $@

run: $(BUILD)/verify_package
	./$(BUILD)/verify_package $(EXPORT_DIR)

# ---- Step 2：形变场（需要 tcnn 静态库）----
deform: $(BUILD)/verify_deform
$(BUILD)/verify_deform: src/verify_deform.cpp src/deform.cu src/model.cpp | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $^ $(TCNN_LIBS) -lstdc++ -o $@

run-deform: $(BUILD)/verify_deform
	./$(BUILD)/verify_deform $(EXPORT_DIR)

clean:
	rm -rf $(BUILD)
