// 相机：与 Python `xray_gs/data/cameras.py::Cameras.build` 的约定一致。
//
// 关键约定（容易写错）：
//   - `world_to_camera` / `full_projection` 在包里是**转置存储**（列主序），
//     因为底层光栅器按列主序读取。
//   - `R` 是标准 row-major 的 world→camera 旋转，`T` 是 world→camera 平移，
//     即 p_cam = R * p_world + T。
//   - `camera_center = -Rᵀ · T`（世界坐标下相机位置）。
#pragma once

#include <cstdint>

#include <nlohmann/json.hpp>

namespace xgs {

struct Camera {
    int64_t idx = 0;
    double R[9] = {0};        // row-major 3x3, world->camera
    double T[3] = {0};        // world->camera 平移
    double fx = 0, fy = 0, cx = 0, cy = 0;
    double width = 0, height = 0, znear = 0.01, zfar = 1e5;
    double time = 0, phase = 0;

    // 导出包里直接给出的量（用于自检）
    double world_to_camera[16] = {0};   // 转置存储
    double full_projection[16] = {0};   // 转置存储
    double camera_center[3] = {0};

    static Camera from_json(const nlohmann::json& j);

    /// 由 R/T 构造标准 row-major 的 w2c = [R | T; 0 0 0 1]。
    void w2c_row_major(double out[16]) const;

    /// 由 R/T 推出的相机中心（应与包里的 camera_center 一致）。
    void center_derived(double out[3]) const;

    /// fov（弧度）
    double fov_x() const;
    double fov_y() const;
};

}  // namespace xgs
