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

/// model.json 中 `tensors_bin.tensors` 的**声明顺序**名字列表。
std::vector<std::string> tensor_names(const std::string& json_text);

/// 以 `json_text` 为模板重写 `<dir>/model.json` + `<dir>/tensors.bin`。
///
/// - `src_bin`：原 tensors.bin 全量，`overrides` 里没有的张量按原偏移原样拷贝；
/// - `overrides`：张量名 → 新数据（长度可不同，会自动按「尾部维度不变」重算首维）；
/// - `n_gaussians`：写进 `gaussians.n`。
void save_model(const std::string& dir, const std::string& json_text,
                const std::vector<float>& src_bin, int64_t n_gaussians,
                const std::unordered_map<std::string, std::vector<float>>&
                    overrides);

}  // namespace xgs
