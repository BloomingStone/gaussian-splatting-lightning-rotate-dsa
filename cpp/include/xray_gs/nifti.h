// 最小 NIfTI-1 写出（单文件 .nii / .nii.gz），对齐 nibabel
// `Nifti1Image(vol, affine=affine)` 的产物。
//
// 只支持 float32 与 uint8（本项目导出 density 与二值 label 用得到），
// 数据顺序按 x 最快（C 连续），与 nibabel 写 numpy 数组一致。
#pragma once

#include <cstdint>
#include <string>

namespace xgs {

/// 写出 NIfTI-1。
///
/// @param path    以 `.nii.gz` 结尾时自动 gzip，否则写裸 `.nii`
/// @param data    体素数据，顺序 [i][j][k]（i 变化最快）
/// @param shape   (nx, ny, nz)
/// @param affine  4x4 **行主序** voxel→world（= centering_affine）
/// @param as_uint8 true 时 datatype=DT_UINT8（二值 label），false 时 DT_FLOAT32
/// @return 成功返回 true
bool write_nifti(const std::string& path, const void* data, const int shape[3],
                 const double affine[16], bool as_uint8);

}  // namespace xgs
