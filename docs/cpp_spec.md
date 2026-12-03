# C++ 端口实现规范

本文件是 `xray_gs` → C++ 的**实现契约**。按此实现即可复现 Python 侧的全部数值；
每个环节都有对应的 golden 文件可逐值对齐。

配套产物由以下命令生成：

```bash
python -m xray_gs export-model --config configs/xray_gs/stage1.yaml \
    --ckpt <ckpt> --out-dir export/cpp_stage1 --verify
```

```
export/cpp_stage1/
├── model.json      结构 + 元数据（相机 / volume / AABB / tcnn 配置）
├── tensors.bin     float32 平铺，model.json 记录每个张量的 offset/shape
└── golden/
    ├── deform.npz        形变场对齐目标（4096 点）
    ├── render.npz        3 个相机的渲染图
    └── volume_t0.500_p0.000.npy   密度体对齐目标
```

`--verify` 会用**与 C++ 完全相同的加载路径**（读 json → 按 config 建 tcnn → 拷 params →
手拼前向）重算一遍，当前 4 个输出的 `max|diff| = 0.0`。

---

## 1. 输入包

### `tensors.bin`

一整块 float32。`model.json` 的 `tensors_bin.tensors[name]` 给出
`{shape, offset, nbytes}`，其中 `offset` 是**字节**偏移：

```cpp
const float* ptr = reinterpret_cast<const float*>(buf + offset);
```

### 张量清单（典型 stage1，21 个 / ~45 MB）

| name | shape | 说明 |
|---|---|---|
| `gaussians.means` | `[N,3]` | 世界坐标（mm） |
| `gaussians.density` | `[N,1]` | **已激活**的密度（Softplus(10) 之后），渲染直接用 |
| `gaussians.scales` | `[N,3]` | **已激活**的尺度（Softplus），渲染直接用 |
| `gaussians.rotations` | `[N,4]` | 单位四元数，`wxyz` 顺序 |
| `deform.embed_fn` | `[10729536]` | HashGrid 编码参数表 |
| `deform.embed_t_fn.freq_bands` | `[6]` | 时间编码频率 |
| `deform.embed_phase_fn.freq_bands` | `[4]` | 相位编码频率 |
| `deform.combine_mlp.skip_layers.{0..3}` | tcnn params | flow / motion 组合网络 |
| `deform.combine_mlp.out_layer` | tcnn params | |
| `deform.combine_phase_mlp.*` | tcnn params | motion 分支（`t_phase_combined=false`） |
| `deform.xyz_warp` | tcnn params | → `d_xyz` |
| `deform.scaling_warp.0` | tcnn params | → `d_scaling` |
| `deform.axial_angle_warp.0` | tcnn params | → 轴角 |
| `deform.density_warp.0` | tcnn params | → `d_density` |

> **不需要**理解 tcnn 的内部参数布局。已验证：同 `config` 新建 tcnn 对象后整块
> `memcpy` params，输出与原网络逐位一致（含 HashGrid 编码器）。

---

## 2. 形变场前向

### 2.1 空间编码（HashGrid）

```
x_norm = clamp((xyz - (-150)) / 300, 0, 1)     // scene_min/scene_max
x_emb  = HashGrid(x_norm)                       // 52 = n_levels(13) * n_features(4)
```

C++ 用 tiny-cudann 的 `tcnn::create_encoding(3, config)` + `set_params`。

### 2.2 时间 / 相位编码（纯数学，用导出的 freq_bands）

```
// 位置编码（t）
t_emb = [t, sin(t*f0), cos(t*f0), sin(t*f1), cos(t*f1), ...]   // 13 = 1 + 2*6
// 相位编码（周期，phase 可以是任意实数）
p = fmod(phase, 1.0)
p_emb = [sin(p*g0), cos(p*g0), sin(p*g1), cos(p*g1), ...]      // 8 = 2*4
```

其中 `f_k` / `g_k` 直接读 `freq_bands` 张量，**不要自己重算**
（`g_k = 2^linspace(0, n, n) * 2π/T`，上界是 `n` 而非 `n-1`，容易写错）。

### 2.3 skip-MLP（`kind: "skip_mlp"`）

```cpp
h = concat(x_emb, t_emb);          // 65
x_in = h;
for (auto& blk : blocks) {         // 4 个 tcnn 网络
    h = blk(h);                    // (65→128), (193→128), (193→128), (193→128)
    h = concat(x_in, h);           // 193
}
h = out_layer(h);                  // 193 → 128
```

`t_phase_combined = false` 时：

```cpp
h_flow = skip_mlp(combine_mlp,       concat(x_emb, t_emb));    // 65 → 128
h_mov  = skip_mlp(combine_phase_mlp, concat(x_emb, p_emb));    // 60 → 128
```

### 2.4 各分支输出

```cpp
d_xyz     = xyz_warp(h_mov);                                  // 128 → 3，线性
d_scaling = scaling_warp(h_mov);      // 128→3 → tanh → a*x+b, a=0.75, b=0.25（d_scaling_min=-0.5）
axial     = axial_angle_warp(h_mov);  // 128 → 3 → tanh
d_density = density_warp(h_flow);     // 128→1 → sigmoid(x + bias)  （乘法 flow）
//                                    // 或 128→1 → x * 0.001       （加法 flow）
```

### 2.5 轴角 → 四元数（**注意 fp32**）

tcnn 的输出是 fp16。原实现是 `axial_angle_warp(h).float()` 之后才算，
**必须先在 fp32 下展开**，否则 `max|diff| ≈ 2.6e-4`：

```cpp
auto a = to_float32(axial);                                 // (N,3)
float omega = sqrt(dot(a,a) + 1e-10f);
if (max_rotation) {                       // 0.3
    float clamped = tanh(omega / max_rotation) * max_rotation;
    a *= clamped / (omega + 1e-10f);
    omega = clamped;
}
float qw = cos(omega / 2);
vec3  qv = a / 2 * sinc(omega / (2*M_PI));    // sinc(x) = sin(πx)/(πx)
quat  q  = normalize(vec4(qw, qv));
```

### 2.6 作用到高斯

```cpp
means   = means + d_xyz;
scales  = scales * (1 + d_scaling);
rot     = normalize(quat_mul(rot, q));        // q_new * q_old（Hamilton，wxyz）
density = flow_multiplicative ? density * d_density : density + d_density;
```

`quat_mul(q0, q1)` 在本项目里定义为 **`q1 * q0`**（见 `core/deform.py::quat_multiply`），
实现时注意乘法顺序。

---

## 3. 相机

`model.json.cameras[]` 直接给出全部 180 个相机的 `R`（3×3，world→camera）、
`T`（3）、`fx/fy/cx/cy/width/height/znear/zfar/time/phase`，以及用于自检的
`world_to_camera`（4×4）、`full_projection`（4×4）、`camera_center`（3）。

**注意** `world_to_camera` 是**转置存储**（列主序），与光栅器约定一致；
自己乘向量时先 `transpose`。

---

## 4. 渲染（X 射线光栅化）

底层依赖 `xray_gaussian_rasterization_voxelization` 的 `GaussianRasterizer`：

```cpp
settings = {
  image_height, image_width,
  tanfovx = tan(fov_x/2), tanfovy = tan(fov_y/2),
  scale_modifier = 1.0,
  viewmatrix   = camera.world_to_camera,     // 转置形式
  projmatrix   = camera.full_projection,
  campos       = camera.camera_center,
  prefiltered  = false, mode = 1 (cone beam),
};
log_i, radii = rasterizer(means, 2D_dummy, density, scales, rotations);
gray = exp(-clamp(log_i, 1e-3, 14.0));       // 关键物理：Beer-Lambert + 上下限
```

`log_i` 是 `log(I0/I)`；`clamp(…, 1e-3, 14)` 防止全透/全阻导致数值问题。
输出 `(1,H,W)`，与 golden 的 `render.npz` 逐像素对比。

> 若自研光栅器：每个高斯投影为 2D 协方差，按深度排序后做 alpha 累积，
> 得到沿视线的密度积分；锥束模式下每条射线方向随像素变化。

---

## 5. 体素化与导出

```cpp
shape  = volume.size;              // [512,512,224]
affine = volume.centering_affine;  // 4x4，体素→世界

A = affine[:3,:3];
spacing = {norm(A.col(0)), norm(A.col(1)), norm(A.col(2))};
sVoxel  = spacing * shape;
center  = affine[:3,3] + 0.5 * A * shape;

vol = voxelizer(means, density, scales, rotations, shape, sVoxel, center);

// —— 关键：按 affine 做轴置换 + 翻转，才能对齐 NIfTI ——
D    = A / spacing;                     // 方向矩阵
perm = argmax_abs_col(D);               // 体素轴 ← 世界轴
signs = sign(D[perm[k]][k]);
vol = transpose(vol, perm);
for k: if (signs[k] < 0) vol = flip(vol, axis=k);
```

导出 NIfTI 时用 `affine` 作为 affine 矩阵，`float32` 数据。

---

## 6. 验证清单

| 阶段 | 对比对象 | 通过标准 |
|---|---|---|
| 编码 + tcnn 加载 | `golden/deform.npz` 的 `d_xyz`/`d_scaling`/`d_rotation`/`d_density` | `max|diff| < 1e-4`（Python 侧现为 0.0） |
| 渲染 | `golden/render.npz` 的 3 张图 | `PSNR > 60 dB` 或 `max|diff| < 1e-3` |
| 体素化 | `golden/volume_t0.500_p0.000.npy` | 相对误差 < 1e-4 |
| 端到端 | 3D 指标（可选） | dice/cldice 与 Python 差 < 0.1% |

---

## 7. 建议的实现顺序

1. **读包 + 相机**（半天）：`model.json` 解析、`tensors.bin` 映射、相机矩阵自检
   （用 `world_to_camera` / `camera_center` 对齐）。
2. **形变场**（1–2 天）：接 tiny-cudann C++ API + 三个编码 + skip-MLP + 四元数。
   → 对齐 `golden/deform.npz`，这一步过了等于模型侧全通。
3. **体素化**（2–3 天）：自研 CUDA 核（每个高斯写入覆盖的体素，累加密度后按
   Beer-Lambert 转成密度体）→ 对齐 `golden/volume_*.npy`。
4. **渲染光栅化**（3–5 天）：自研锥束投影 + 沿视线积分 → 对齐 `golden/render.npz`。
5. **NIfTI 写出 + CLI 打包 exe**。

依赖建议：

- 图省事：`libtorch` + `tiny-cudann` C++，打包 ~1.5–2 GB；
- 求轻量：只引 `tiny-cudann`（或自己实现 hashgrid+MLP），打包 < 200 MB。
