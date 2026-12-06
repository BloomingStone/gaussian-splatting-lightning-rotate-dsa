// NIfTI-1 写出实现（348 字节头 + 4 字节扩展标志 + 数据）。
#include "xray_gs/nifti.h"

#include <cmath>
#include <cstdio>
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include <zlib.h>

namespace xgs {
namespace {

// ---- 小工具：按偏移往 header 里塞值（NIfTI 是小端）----
inline void put_i16(unsigned char* h, int off, int16_t v) {
    std::memcpy(h + off, &v, 2);
}
inline void put_i32(unsigned char* h, int off, int32_t v) {
    std::memcpy(h + off, &v, 4);
}
inline void put_f32(unsigned char* h, int off, float v) {
    std::memcpy(h + off, &v, 4);
}

/// 组 348 字节 NIfTI-1 头。
void build_header(unsigned char h[348], const int shape[3], const double affine[16],
                  bool as_uint8) {
    std::memset(h, 0, 348);

    put_i32(h, 0, 348);            // sizeof_hdr
    h[38] = 'r';                   // regular
    // dim[0]=3, dim[1..3]=shape, 其余 1
    put_i16(h, 40, 3);
    put_i16(h, 42, (int16_t)shape[0]);
    put_i16(h, 44, (int16_t)shape[1]);
    put_i16(h, 46, (int16_t)shape[2]);
    for (int i = 4; i < 8; ++i) put_i16(h, 40 + 2 * i, 1);

    put_i16(h, 70, as_uint8 ? 2 : 16);   // datatype: DT_UINT8 / DT_FLOAT32
    put_i16(h, 72, as_uint8 ? 8 : 32);   // bitpix

    // pixdim：qfac + 体素物理尺寸（由仿射列范数推）
    put_f32(h, 76 + 0, 1.0f);
    for (int c = 0; c < 3; ++c) {
        const double s = std::sqrt(affine[0 * 4 + c] * affine[0 * 4 + c] +
                                   affine[1 * 4 + c] * affine[1 * 4 + c] +
                                   affine[2 * 4 + c] * affine[2 * 4 + c]);
        put_f32(h, 76 + 4 * (c + 1), (float)s);
    }

    put_f32(h, 108, 352.0f);   // vox_offset：348 头 + 4 扩展标志
    put_f32(h, 112, 1.0f);     // scl_slope（不缩放）
    put_f32(h, 116, 0.0f);     // scl_inter
    h[123] = 2 | 8;            // xyzt_units: mm(2) | sec(8)

    h[148] = 'x';              // descrip 开头写个标记，方便排查
    std::snprintf(reinterpret_cast<char*>(h) + 148, 80,
                  "xray_gs cpp port (fact-gs + tcnn)");

    // 只写 sform，不写 qform（与 nibabel 给显式 affine 时的做法一致）
    put_i16(h, 252, 0);        // qform_code
    put_i16(h, 254, 1);        // sform_code = NIFTI_XFORM_SCANNER_ANAT
    // srow_x/y/z = affine 的前三行
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) {
            put_f32(h, 280 + r * 16 + c * 4, (float)affine[r * 4 + c]);
        }
    }
    std::memcpy(h + 344, "n+1\0", 4);   // magic
}

bool write_gz(const std::string& path, const std::vector<unsigned char>& bytes) {
    // level 1：nibabel 写 .nii.gz 用的就是 compresslevel=1，这里对齐。
    // 实测 512x512x224 的 float32 体积，level 6 要 12 s，level 1 只要 ~3 s，
    // 文件大约大 10%（对这种体数据完全可接受）。
    gzFile f = gzopen(path.c_str(), "wb1");
    if (!f) return false;
    const size_t written = gzwrite(f, bytes.data(), (unsigned)bytes.size());
    const int rc = gzclose(f);
    return written == bytes.size() && rc == Z_OK;
}

}  // namespace

bool write_nifti(const std::string& path, const void* data, const int shape[3],
                 const double affine[16], bool as_uint8) {
    const int nx = shape[0], ny = shape[1], nz = shape[2];
    const size_t nvox = (size_t)nx * (size_t)ny * (size_t)nz;
    const size_t esz = as_uint8 ? 1 : 4;

    std::vector<unsigned char> out(352, 0);
    build_header(out.data(), shape, affine, as_uint8);
    // 348..351 的 4 字节扩展标志保持 0（无扩展）
    out.resize(352 + nvox * esz);

    // NIfTI-1 的数据排列是 **dim[1] 变化最快**（列主序 / Fortran order），
    // 而调用方给的是 C 连续的 [i][j][k]（k 最快）。直接 memcpy 会导致
    // 读回来的体数据是转置的（nibabel 会把它当成 F 连续数组）。
    // 这里按 (k, j, i) 重排一次。
    //
    // 注意必须**分块**：内层直接跨步访问的话，步长是 ny*nz 个元素
    // （512*224*4 = 448 KB），每个元素都是一次 cache miss —— 512x512x224 的
    // float32 体积实测要 ~10 s。按 32x32 分块后两个方向都在 cache 里，
    // 同一份数据只要 ~0.5 s。
    constexpr int kTile = 32;
    const size_t srow = (size_t)ny * nz;   // src 的 i 方向步长（元素）

    unsigned char* dst = out.data() + 352;
    if (as_uint8) {
        const unsigned char* src = static_cast<const unsigned char*>(data);
        for (int j = 0; j < ny; ++j) {
            unsigned char* dbase = dst + (size_t)j * nx;          // (k,j,*) 的 j 行
            const unsigned char* sbase = src + (size_t)j * nz;    // (i,j,*) 的 j 行
            for (int k0 = 0; k0 < nz; k0 += kTile) {
                const int k1 = std::min(k0 + kTile, nz);
                for (int i0 = 0; i0 < nx; i0 += kTile) {
                    const int i1 = std::min(i0 + kTile, nx);
                    for (int k = k0; k < k1; ++k) {
                        unsigned char* drow = dbase + (size_t)k * ny * nx;
                        for (int i = i0; i < i1; ++i) {
                            drow[i] = sbase[(size_t)i * srow + k];
                        }
                    }
                }
            }
        }
    } else {
        const float* src = static_cast<const float*>(data);
        for (int j = 0; j < ny; ++j) {
            float* dbase = reinterpret_cast<float*>(dst) + (size_t)j * nx;
            const float* sbase = src + (size_t)j * nz;
            for (int k0 = 0; k0 < nz; k0 += kTile) {
                const int k1 = std::min(k0 + kTile, nz);
                for (int i0 = 0; i0 < nx; i0 += kTile) {
                    const int i1 = std::min(i0 + kTile, nx);
                    for (int k = k0; k < k1; ++k) {
                        float* drow = dbase + (size_t)k * ny * nx;
                        for (int i = i0; i < i1; ++i) {
                            drow[i] = sbase[(size_t)i * srow + k];
                        }
                    }
                }
            }
        }
    }

    const bool gz = path.size() > 7 && path.compare(path.size() - 7, 7, ".nii.gz") == 0;
    if (gz) return write_gz(path, out);

    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const size_t w = std::fwrite(out.data(), 1, out.size(), f);
    std::fclose(f);
    return w == out.size();
}

}  // namespace xgs
