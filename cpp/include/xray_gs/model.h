// 模型包读取：model.json + tensors.bin。
//
// 对应 Python 侧 `xray_gs/export_model.py` 的导出格式（xray-gs-model/1）。
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

namespace xgs {

/// 指向 tensors.bin 中某段 float32 数据的视图。
struct TensorView {
    const float* data = nullptr;
    std::vector<int64_t> shape;

    int64_t numel() const {
        if (shape.empty()) return 0;
        int64_t n = 1;
        for (auto s : shape) n *= s;
        return n;
    }
};

/// 一个已加载的模型包。`tensors.bin` 全量读入内存，TensorView 指向其中的片段。
class ModelPackage {
public:
    /// 从导出目录加载（读 model.json + tensors.bin）。
    static ModelPackage load(const std::string& dir);

    const nlohmann::json& json() const { return json_; }
    /// model.json 的原始文本（给需要「无 json 依赖」接口的模块用）。
    const std::string& json_text() const { return json_text_; }
    const TensorView& tensor(const std::string& name) const;
    bool has_tensor(const std::string& name) const {
        return views_.find(name) != views_.end();
    }

    int64_t n_gaussians() const;

private:
    nlohmann::json json_;
    std::string json_text_;                              // model.json 原文
    std::vector<float> bin_;                             // tensors.bin 全量
    std::unordered_map<std::string, TensorView> views_;
};

}  // namespace xgs
