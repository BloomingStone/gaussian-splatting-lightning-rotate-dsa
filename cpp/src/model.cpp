#include "xray_gs/model.h"

#include <fstream>
#include <stdexcept>
#include <unordered_map>

namespace xgs {

namespace {

std::string read_text(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("无法打开 " + path);
    return std::string((std::istreambuf_iterator<char>(f)),
                       std::istreambuf_iterator<char>());
}

}  // namespace

ModelPackage ModelPackage::load(const std::string& dir) {
    ModelPackage pkg;
    pkg.json_text_ = read_text(dir + "/model.json");
    pkg.json_ = nlohmann::json::parse(pkg.json_text_);

    const std::string fmt = pkg.json_.value("format", "");
    if (fmt.rfind("xray-gs-model/", 0) != 0) {
        throw std::runtime_error("model.json format 不匹配: " + fmt);
    }

    // tensors.bin 全量读入
    const auto& tb = pkg.json_.at("tensors_bin");
    const std::string bin_path = dir + "/" + tb.at("file").get<std::string>();
    std::ifstream f(bin_path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("无法打开 " + bin_path);
    const std::streamsize nbytes = f.tellg();
    f.seekg(0);
    pkg.bin_.resize(static_cast<size_t>(nbytes) / sizeof(float));
    f.read(reinterpret_cast<char*>(pkg.bin_.data()), nbytes);

    const auto& tensors = tb.at("tensors");
    const int64_t bin_n = static_cast<int64_t>(pkg.bin_.size());
    for (auto it = tensors.begin(); it != tensors.end(); ++it) {
        TensorView v;
        const int64_t off_bytes = it.value().at("offset").get<int64_t>();
        for (auto& s : it.value().at("shape")) v.shape.push_back(s.get<int64_t>());
        const int64_t off = off_bytes / static_cast<int64_t>(sizeof(float));
        v.data = pkg.bin_.data() + off;
        if (off + v.numel() > bin_n) {
            throw std::runtime_error("张量越界: " + it.key());
        }
        pkg.views_.emplace(it.key(), std::move(v));
    }
    return pkg;
}

const TensorView& ModelPackage::tensor(const std::string& name) const {
    auto it = views_.find(name);
    if (it == views_.end()) throw std::runtime_error("找不到张量 " + name);
    return it->second;
}

std::vector<std::string> tensor_names(const std::string& json_text) {
    const auto j = nlohmann::json::parse(json_text);
    std::vector<std::string> out;
    for (auto it = j.at("tensors_bin").at("tensors").begin();
         it != j.at("tensors_bin").at("tensors").end(); ++it) {
        out.push_back(it.key());
    }
    return out;
}

void save_model(const std::string& dir, const std::string& json_text,
                const std::vector<float>& src_bin, int64_t n_gaussians,
                const std::unordered_map<std::string, std::vector<float>>&
                    overrides) {
    auto j = nlohmann::ordered_json::parse(json_text);
    if (j.contains("gaussians") && j["gaussians"].contains("n")) {
        j["gaussians"]["n"] = n_gaussians;
    }
    auto& tb = j["tensors_bin"];
    tb["file"] = "tensors.bin";
    const auto& old = j["tensors_bin"]["tensors"];

    nlohmann::ordered_json tensors = nlohmann::ordered_json::object();
    std::vector<float> bin;
    for (auto it = old.begin(); it != old.end(); ++it) {
        std::vector<int64_t> shape;
        for (auto& s : it.value().at("shape")) shape.push_back(s.get<int64_t>());

        std::vector<float> data;
        auto f = overrides.find(it.key());
        if (f != overrides.end()) {
            data = f->second;
            // 尾部维度不变，首维按新长度重算
            int64_t tail = 1;
            for (size_t k = 1; k < shape.size(); ++k) tail *= shape[k];
            if (tail <= 0) tail = 1;
            if (!shape.empty()) {
                shape[0] = static_cast<int64_t>(data.size()) / tail;
            } else {
                shape = {static_cast<int64_t>(data.size())};
            }
        } else {
            // 沿用原 bin 的对应片段
            const int64_t off = it.value().at("offset").get<int64_t>() /
                                static_cast<int64_t>(sizeof(float));
            int64_t numel = 1;
            for (auto s : shape) numel *= s;
            const int64_t avail = static_cast<int64_t>(src_bin.size()) - off;
            if (off < 0 || numel > avail) {
                throw std::runtime_error("原张量越界: " + it.key());
            }
            data.assign(src_bin.begin() + off, src_bin.begin() + off + numel);
        }
        tensors[it.key()] = {
            {"shape", shape},
            {"offset", static_cast<int64_t>(bin.size()) * 4},
            {"nbytes", static_cast<int64_t>(data.size()) * 4},
        };
        bin.insert(bin.end(), data.begin(), data.end());
    }
    tb["tensors"] = tensors;
    tb["nbytes"] = static_cast<int64_t>(bin.size()) * 4;
    tb["dtype"] = "float32";

    {
        std::ofstream f(dir + "/model.json", std::ios::binary);
        if (!f) throw std::runtime_error("无法写入 " + dir + "/model.json");
        const std::string txt = j.dump(2);
        f.write(txt.data(), static_cast<std::streamsize>(txt.size()));
    }
    {
        std::ofstream f(dir + "/tensors.bin", std::ios::binary);
        if (!f) throw std::runtime_error("无法写入 " + dir + "/tensors.bin");
        f.write(reinterpret_cast<const char*>(bin.data()),
                static_cast<std::streamsize>(bin.size() * 4));
    }
}

int64_t ModelPackage::n_gaussians() const {
    return json_.at("gaussians").at("n").get<int64_t>();
}

}  // namespace xgs
