#include "xray_gs/png.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

#include <zlib.h>

namespace xgs {
namespace {

void be32(unsigned char* p, unsigned v) {
    p[0] = (unsigned char)(v >> 24);
    p[1] = (unsigned char)(v >> 16);
    p[2] = (unsigned char)(v >> 8);
    p[3] = (unsigned char)v;
}

void write_chunk(std::FILE* f, const char* type, const unsigned char* data,
                 unsigned len) {
    unsigned char head[8];
    be32(head, len);
    std::memcpy(head + 4, type, 4);
    std::fwrite(head, 1, 8, f);
    if (len && data) std::fwrite(data, 1, len, f);

    uLong c = crc32(0, reinterpret_cast<const Bytef*>(type), 4);
    if (len && data) c = crc32(c, data, len);
    unsigned char cb[4];
    be32(cb, static_cast<unsigned>(c));
    std::fwrite(cb, 1, 4, f);
}

}  // namespace

bool write_png_gray8(const std::string& path, const unsigned char* px, int h, int w) {
    if (!px || h <= 0 || w <= 0) return false;

    // 每行加 filter 字节（0 = None）
    std::vector<unsigned char> raw(static_cast<size_t>(h) * (static_cast<size_t>(w) + 1));
    for (int y = 0; y < h; ++y) {
        unsigned char* d = raw.data() + static_cast<size_t>(y) * (w + 1);
        d[0] = 0;
        std::memcpy(d + 1, px + static_cast<size_t>(y) * w, static_cast<size_t>(w));
    }

    uLongf cap = compressBound(static_cast<uLong>(raw.size()));
    std::vector<unsigned char> comp(cap);
    // level 1：这是给人看的预览图，体积不是问题；level 6 在 512x512 上要
    // ~13 ms/张，level 1 只要 ~1 ms。
    if (compress2(comp.data(), &cap, raw.data(), static_cast<uLong>(raw.size()), 1) !=
        Z_OK) {
        return false;
    }
    comp.resize(cap);

    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;

    static const unsigned char kSig[8] = {0x89, 'P',  'N',  'G',
                                          0x0d, 0x0a, 0x1a, 0x0a};
    std::fwrite(kSig, 1, 8, f);

    unsigned char ihdr[13];
    be32(ihdr, static_cast<unsigned>(w));
    be32(ihdr + 4, static_cast<unsigned>(h));
    ihdr[8] = 8;   // bit depth
    ihdr[9] = 0;   // color type: 灰度
    ihdr[10] = 0;  // compression
    ihdr[11] = 0;  // filter
    ihdr[12] = 0;  // interlace
    write_chunk(f, "IHDR", ihdr, 13);
    write_chunk(f, "IDAT", comp.data(), static_cast<unsigned>(comp.size()));
    write_chunk(f, "IEND", nullptr, 0);

    const bool ok = (std::ferror(f) == 0);
    std::fclose(f);
    return ok;
}

bool write_png_gray_f32(const std::string& path, const float* gray, int h, int w) {
    if (!gray || h <= 0 || w <= 0) return false;
    const size_t n = static_cast<size_t>(h) * w;
    float lo = 1e30f, hi = -1e30f;
    for (size_t i = 0; i < n; ++i) {
        lo = std::min(lo, gray[i]);
        hi = std::max(hi, gray[i]);
    }
    const float inv = (hi - lo) > 1e-12f ? 1.f / (hi - lo) : 0.f;
    std::vector<unsigned char> px(n);
    for (size_t i = 0; i < n; ++i) {
        const float v = 255.f * (gray[i] - lo) * inv;
        px[i] = static_cast<unsigned char>(v < 0.f ? 0.f : (v > 255.f ? 255.f : v));
    }
    return write_png_gray8(path, px.data(), h, w);
}

}  // namespace xgs
