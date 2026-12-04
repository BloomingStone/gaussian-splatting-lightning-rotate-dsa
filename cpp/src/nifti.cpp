// NIfTI-1 写出实现（348 字节头 + 4 字节扩展标志 + 数据）。
#include "xray_gs/nifti.h"

#include <cmath>
#include <cstdio>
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
    gzFile f = gzopen(path.c_str(), "wb");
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
    unsigned char* dst = out.data() + 352;
    if (as_uint8) {
        const unsigned char* src = static_cast<const unsigned char*>(data);
        size_t d = 0;
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    dst[d++] = src[((size_t)i * ny + j) * nz + k];
                }
            }
        }
    } else {
        const float* src = static_cast<const float*>(data);
        size_t d = 0;
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    std::memcpy(dst + d * 4,
                                &src[((size_t)i * ny + j) * nz + k], 4);
                    ++d;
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
