// 最小 PNG 写出（8bit 灰度），只依赖 zlib。
//
// PNG = 8 字节签名 + IHDR + IDAT(zlib 流) + IEND，
// 每行前面加一个 filter 字节（这里固定 0 = None），再整体 deflate。
#pragma once

#include <string>

namespace xgs {

/// 写 8bit 灰度 PNG。`px` 为 h 行 w 列的连续数据（行优先、无 padding）。
bool write_png_gray8(const std::string& path, const unsigned char* px, int h, int w);

/// 把 float 灰度按**逐图 min-max** 归一化后写 PNG（用于肉眼查看；
/// 绝对强度会丢失，定量请用 float32 落盘）。
bool write_png_gray_f32(const std::string& path, const float* gray, int h, int w);

}  // namespace xgs
