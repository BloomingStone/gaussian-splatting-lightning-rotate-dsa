#include "xray_gs/model.h"

#include <fstream>
#include <stdexcept>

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

int64_t ModelPackage::n_gaussians() const {
    return json_.at("gaussians").at("n").get<int64_t>();
}

}  // namespace xgs
