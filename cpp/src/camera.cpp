#include "xray_gs/camera.h"

#include <cmath>
#include <stdexcept>

namespace xgs {

Camera Camera::from_json(const nlohmann::json& j) {
    Camera c;
    c.idx = j.at("idx").get<int64_t>();
    c.fx = j.at("fx").get<double>();
    c.fy = j.at("fy").get<double>();
    c.cx = j.at("cx").get<double>();
    c.cy = j.at("cy").get<double>();
    c.width = j.at("width").get<double>();
    c.height = j.at("height").get<double>();
    c.znear = j.at("znear").get<double>();
    c.zfar = j.at("zfar").get<double>();
    c.time = j.at("time").get<double>();
    c.phase = j.at("phase").get<double>();

    const auto& Rj = j.at("R");
    const auto& Tj = j.at("T");
    if (Rj.size() != 9 || Tj.size() != 3) throw std::runtime_error("相机 R/T 维度错误");
    for (int i = 0; i < 9; ++i) c.R[i] = Rj[i].get<double>();
    for (int i = 0; i < 3; ++i) c.T[i] = Tj[i].get<double>();

    const auto& W = j.at("world_to_camera");
    const auto& P = j.at("full_projection");
    const auto& C = j.at("camera_center");
    if (W.size() != 16 || P.size() != 16 || C.size() != 3) {
        throw std::runtime_error("相机矩阵维度错误");
    }
    for (int i = 0; i < 16; ++i) {
        c.world_to_camera[i] = W[i].get<double>();
        c.full_projection[i] = P[i].get<double>();
    }
    for (int i = 0; i < 3; ++i) c.camera_center[i] = C[i].get<double>();
    return c;
}

void Camera::w2c_row_major(double out[16]) const {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) out[r * 4 + c] = R[r * 3 + c];
        out[r * 4 + 3] = T[r];
    }
    out[12] = out[13] = out[14] = 0.0;
    out[15] = 1.0;
}

void Camera::center_derived(double out[3]) const {
    // c = -Rᵀ · T
    for (int i = 0; i < 3; ++i) {
        out[i] = -(R[0 * 3 + i] * T[0] + R[1 * 3 + i] * T[1] + R[2 * 3 + i] * T[2]);
    }
}

double Camera::fov_x() const { return 2.0 * std::atan((width * 0.5) / fx); }
double Camera::fov_y() const { return 2.0 * std::atan((height * 0.5) / fy); }

}  // namespace xgs
