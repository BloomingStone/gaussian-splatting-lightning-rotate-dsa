cmake_minimum_required(VERSION 3.20)
project(xray_gs_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# ---------------------------------------------------------------------------
# Step 1：读模型包 + 相机数学自检（纯 CPU，不依赖 libtorch / CUDA）
# ---------------------------------------------------------------------------
add_executable(verify_package
  src/model.cpp
  src/camera.cpp
  src/verify_package.cpp
)
target_include_directories(verify_package PRIVATE include third_party)
target_compile_options(verify_package PRIVATE -O2 -Wall -Wextra)

# ---------------------------------------------------------------------------
# 后续步骤（可选）：需要 libtorch + CUDA
#   cmake -DWITH_TORCH=ON -DCMAKE_PREFIX_PATH=<site-packages/torch/share/cmake/Torch>
# ---------------------------------------------------------------------------
option(WITH_TORCH "Build targets that depend on libtorch" OFF)
if(WITH_TORCH)
  find_package(Torch REQUIRED)
  message(STATUS "Found Torch: ${TORCH_LIBRARIES}")
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)

  add_executable(verify_deform
    src/model.cpp
    src/camera.cpp
    src/torch_bridge.cpp
    src/verify_deform.cpp
  )
  target_include_directories(verify_deform PRIVATE include third_party)
  target_link_libraries(verify_deform PRIVATE ${TORCH_LIBRARIES})
  target_compile_options(verify_deform PRIVATE -O2)
endif()
