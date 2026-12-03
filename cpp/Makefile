# 简化构建（本机无 cmake，直接用 g++/nvcc）。
#
#   make                 # 构建 Step 1（读包 + 相机自检，纯 CPU）
#   make run             # 构建并跑自检
#   make clean
#
# 后续需要 CUDA / libtorch 的目标请用 CMakeLists.txt（cmake -DWITH_TORCH=ON）。

CXX      ?= g++
NVCC     ?= nvcc
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Iinclude -Ithird_party
LDFLAGS  ?=

BUILD := build

STEP1_SRC := src/model.cpp src/camera.cpp src/verify_package.cpp
STEP1_BIN := $(BUILD)/verify_package

.PHONY: all run clean
all: $(STEP1_BIN)

$(BUILD):
	mkdir -p $(BUILD)

$(STEP1_BIN): $(STEP1_SRC) | $(BUILD)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

EXPORT_DIR ?= ../export/cpp_stage1
run: $(STEP1_BIN)
	./$(STEP1_BIN) $(EXPORT_DIR)

clean:
	rm -rf $(BUILD)
