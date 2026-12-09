# xray_gs C++（torch-free 实现）

Python `xray_gs` 的纯 C++/CUDA 重写：**从零训练** X-ray 4D Gaussian，
输出 3D 密度体（NIfTI）与 2D 投影（PNG / float32）。

不依赖 PyTorch；形变场（tiny-cuda-nn）、光栅化、体素化、反向传播、densify、
Adam 全部自研或 vendored 源码编译。

## 快速开始

```bash
cd cpp

# 1) 首次编译 tiny-cuda-nn 静态库（约 5 min）
bash scripts/build_tcnn.sh

# 2) 编译（g++ 12.3 / nvcc 12.4，目标 sm_75）
make                      # -> build/xgs

# 3) 从 Python 侧导出一个「从零初始化」的训练包
python tools/py_step10_train_pkg.py \
    --config ../configs/xray_gs/stage1.yaml \
    --steps 20000 --out /tmp/cpp_full --no-train

# 4) 训练（结束后自动把模型写到 <export>/trained/）
./build/xgs train --export /tmp/cpp_full --steps 20000

# 5) 导出结果
./build/xgs extract --export /tmp/cpp_full/trained --out /tmp/xgs_out   # 3D NIfTI
./build/xgs render  --export /tmp/cpp_full/trained --out /tmp/xgs_out --cam all
```

`make run-train` 是 3+4 的快捷方式（`EXPORT_DIR` / `STEPS` 可覆盖）。

### XA DICOM / RAW 输入

C++ 训练包导出器复用 Python 数据加载器。设置 `data.data_dir` 指向含
`rotate_dsa.dcm` 的序列目录。使用同目录 RAW 时设置 `data.read_raw: true`，
也可以用 `data.raw_path` 指定文件。导出器读取 DICOM 头并把按 PNG 方式预处理、
按 `XA_IMAGE_MODE` 定向的 RAW 灰度写入 `gt_cams.bin`，由 C++ 直接用于训练。

复测时可加 `--reference-volume data/generated_test_data/final_test_data/LCA`，
让初始高斯采样范围和 NIfTI 导出网格与该 PNG 数据一致。投影相机仍取自 XA DICOM。
`--no-train --keep-ast` 让 C++ 自行生成 AST 抖动和深度正则采样。

### stage2（造影剂流动，乘法 flow）

stage1 收敛后，冻结高斯和 motion 分支，只用 stage1 的模型包初始化再训 flow：

```bash
# 1) 导出 stage2 包：model.json 要按 stage2 配置重新生成（带上 enable_flow
#    和 flow_gate.bias=4.0），只把张量数值从 stage1 包迁过来
python tools/py_step10_train_pkg.py --config ../configs/xray_gs/stage2_flow_grids.yaml \
    --steps 10000 --out /tmp/cpp_s2 --no-train \
    --deform-init    ../outputs/cpp_xray_gs_stage1/model \
    --gaussians-from ../outputs/cpp_xray_gs_stage1/model
rm -f /tmp/cpp_s2/{ast_noise,depth_perms,py_loss}.bin

# 2) 训练
./build/xgs train --export /tmp/cpp_s2 --steps 10000

# 3) 不同时刻的密度体（看流动）
./build/xgs extract --export /tmp/cpp_s2/trained --out /tmp/s2 --time 0.05 --phase 0.05
./build/xgs extract --export /tmp/cpp_s2/trained --out /tmp/s2 --time 0.95 --phase 0.95
```

> `--weights-dir` 是「整包照搬」（同 stage 续训），`--deform-init` 是
> 「json 按当前配置生成、只搬张量数值」（跨 stage）—— 用错会导致 C++ 建不出
> flow 分支。

### CLI

```
xgs info     --export DIR                                     # 打印包内容
xgs export   --export DIR --config FILE.json [--out DIR]      # 配置驱动的批量导出
xgs extract  --export DIR --out DIR  [--time T] [--phase P] [--threshold X]
xgs render   --export DIR --out DIR  [--cam N|all] [--time T] [--phase P] [--raw]
xgs volume   --export DIR --out FILE [--time T] [--phase P]      # 裸 float32
xgs train    --export TRAIN_DIR [--steps N]
```

`--time` / `--phase` 传负数时用相机自己的时刻（4D 序列每个投影时刻不同，
统一用包的 `eval.time` 会让除首帧外的相机 PSNR 从 66 dB 掉到 36~42 dB）。

### 导出项由配置决定

日常用得最多的是 `export`：一份 JSON 决定「导什么、导哪些时刻」——

```json
{
  "out": "outputs/cpp_xray_gs_stage2",
  "items": ["png2d", "volume3d", "label3d"],
  "time":  [0.05, 0.5, 0.95],
  "phase": [0.05, 0.5, 0.95],
  "cams": "all",
  "threshold": 0.0344
}
```

```bash
xgs export --export <model_dir> --config configs/xray_gs/export_stage2_flow.json
```

| 字段 | 说明 |
|---|---|
| `items` | `png2d`（8bit PNG）/ `raw2d`（float32 `.bin`，做 PSNR 用）/ `volume3d` / `label3d`；默认前 3 个 |
| `time` / `phase` | 列表。**个数相等就一一对应**；其中一个只有 1 个就广播；都不给则用相机自身时刻（2D）/ 包的 `eval` 时刻（3D） |
| `cams` | `"all"` 或 `[0, 45, 90]` |
| `threshold` | `label3d` 的密度阈值，默认 0.0344 |
| `compress` | 3D 是否 gzip，默认 `true`（`.nii.gz`）。设 `false` 写 `.nii`，体积大 15% 但**快 6-7 倍** |
| `out` | 可用 `--out` 覆盖；**相对路径以当前工作目录为准** |

输出固定分到两个子目录：`<out>/render/`（2D）与 `<out>/volume/`（3D）。

## 性能（单卡 2080Ti，stage1 / 10000 高斯 / 512×512）

同口径下 C++ 与 PyTorch 实现对比（都用前 10 步预热后取 1990 步平均）：

| 项目 | C++ | Python | 倍数 |
|---|---|---|---|
| 训练 setup（读数据 + 建模型） | **0.45 s** | 3.31 s | 7.4× |
| 训练稳态 | **22.5 ms/step** | 50.8 ms/step | **2.3×** |
| 20000 步总计 | ~7.5 min | ~17 min | |
| 3D 体积纯计算 | 0.43 s | 0.82 s | 1.9× |
| 3D 体积端到端（`.nii.gz`） | 11.1 s | 11.9 s | ≈持平 |
| 3D 体积端到端（`.nii`） | **1.6 s** | — | |
| 2D 渲染 / 相机 | ~9 ms（含 raw 落盘） | 6.3 ms | ≈持平 |
| 180 相机导出 PNG | 2.7 s | — | |

几个和直觉不同的地方：

- **`.nii.gz` 两边一样慢**。瓶颈是 deflate 对不可压 float32 体数据的吞吐
  （实测 ~24 MB/s，235 MB 要 ~10 s；level 1 和 level 6 几乎一样）。所以 3D 导出
  想要快就设 `"compress": false` 写 `.nii`。
- **2D 单相机渲染 C++ 并不比 PyTorch 快**。两边都是 tcnn + 光栅化，主要开销
  一样；C++ 的优势在「省掉 autograd 与 python 开销」，所以体现在训练步上。
  批量导出时 C++ 不用反复建计算图，180 张 PNG 总共 2.7 s。
- 对照口径：`cpp/tools/bench_python.py`（训练）与 `cpp/tools/bench_export.py`
  （导出）就是上面 Python 列的数据来源。

## 结果在哪

| 内容 | 路径 | 说明 |
|---|---|---|
| 训练好的模型包 | `<export>/trained/model.json` + `tensors.bin` | `train` 结束自动写，可直接喂 `extract` / `render` |
| 3D 密度体 | `<out>/volume/density_t{T}_p{P}.nii.gz` | float32；spacing 取自仿射 |
| 3D 分割 label | `<out>/volume/label_t{T}_p{P}.nii.gz` | `density > 0.0344` 的二值掩膜 |
| 2D 投影（人眼看） | `<out>/render/render_cam{NNNN}_t{T}_p{P}.png` | 8bit 灰度，**逐图 min-max 归一化** |
| 2D 投影（做定量） | 同上，`items` 加 `raw2d` → `*.bin` | float32 原始灰度，算 PSNR/L1 必须用这个 |
| 逐 step loss | `<export>/cpp_loss.bin` | float32，每步 `loss, gray, ssim` |

> **PNG 不能用来算 PSNR**：为了让图好看，写 PNG 时对每张图单独做了 min-max
> 归一化，绝对强度被丢掉了。定量请用 `raw2d`。

现成的结果可以直接去看，两个目录结构一样：

```
outputs/cpp_xray_gs_stage1/   # stage1：静态 3D 重建
outputs/cpp_xray_gs_stage2/   # stage2：造影剂流动（volume/mip_strip.png 最直观）
├── model/     # 训练好的模型包（可再喂 extract/render）
├── volume/    # density / label NIfTI + 三视图 MIP png
├── render/    # 逐相机 PNG + grid 拼图
├── train.log
└── README.md  # 这个 case 的具体数字与看图指引
```

## 架构

```
              model.json + tensors.bin            train.json + *.bin
                      │                                  │
                 ModelPackage                       TrainPackage
                      │                                  │
        ┌─────────────┴──────────┐                       │
        │                        │                       │
     Deform                   Gaussians                  │
  (hashgrid+MLP)          (means/scales/rot/ρ)           │
        │                        │                       │
        │  d_xyz, d_scaling,     │                       │
        │  d_rotation, d_density │                       │
        ▼                        ▼                       ▼
    ┌───────────────────────────────────────────────────────────┐
    │  forward : raster (2D log I)  │  voxel (3D density)        │
    │  loss    : L1 + SSIM + depth_scale + depth_conc            │
    │  backward: raster_bwd → activation chain → deform_bwd      │
    │  update  : densify/prune → Adam(gaussians) → Adam(deform)  │
    └───────────────────────────────────────────────────────────┘
                                 │
                    ┌────────────┴────────────┐
                    ▼                         ▼
             NIfTI / float32 volume      PNG / float32 image
```

| 模块 | 文件 | 职责 |
|---|---|---|
| 读/写包 | `src/model.cpp`, `src/train_pkg.cpp`, `src/camera.cpp` | `model.json` / `train.json` 解析、相机约定、`save_model` 回写 |
| 形变场 | `src/deform.cu` | tcnn hashgrid + skip-MLP 前向 / 反向 / Adam / freeze |
| 光栅化 | `src/raster.cu` + `third_party/gs_ct_rasterizer` | 2D X-ray 投影 `log_i` 及反向 |
| 体素化 | `src/voxel.cu` + `third_party/gs_voxelizer` | 3D 密度体及反向 |
| 高斯 | `src/gaussians.cu` | 激活链（softplus / 四元数归一化 / `MU_WATER`）、`apply_deform` |
| densify | `src/densify.cu` | 梯度统计、clone / split / prune、Adam 状态重排 |
| 损失 | `src/loss.cu` | L1 + SSIM（double 累加） |
| 深度正则 | `src/depth_reg.cu` | 沿射线 `depth_scale` / `depth_conc` |
| 训练循环 | `src/trainer.cu` | 调度、AST 抖动、freeze、训练后导出 |
| CLI | `src/xgs_main.cpp`, `src/pipeline.cu`, `src/nifti.cpp` | `info / extract / render / volume / train` |

关键设计取舍：

- **后端来自 fact-gs（MIT），vendored 不改源码**。两个后端都定义了
  `get_tile_bin_edges`，靠编译期重命名 `-Dget_tile_bin_edges=get_tile_bin_edges_vox`
  共存于同一个可执行文件（只作用于 voxelizer 相关 object）。
- **tcnn 自带 nlohmann 3.10，本工程用 3.11.3**，所以 `Deform` 的公开接口
  只收 `std::string`，json 类型不出现在公开头里。
- 全部 `.cu` 逐个 `-c` 成 `.o` 再链接（nvcc 一次只吃一个文件，本机没有 cmake）。

调试开关（环境变量）：`XGS_DUMP_DIR`（训练前后形变输出/参数转储）、
`XGS_DUMP_GRAD=N`（第 N 步梯度转储后退出）、`XGS_TRACE`（逐步打印中间量）。

## 文档

| 文档 | 内容 |
|---|---|
| [`doc/architecture.md`](doc/architecture.md) | 坐标系、形变场数学、密度的两条分支、tcnn HashGrid 规格 |
| [`doc/validation.md`](doc/validation.md) | 与 PyTorch 逐项对齐记录（Step 1–11、AST、freeze、端到端） |
| [`doc/gotchas.md`](doc/gotchas.md) | 所有踩过的坑（修好之后看起来「本来就应该这样」的那些） |
| [`../docs/cpp_spec.md`](../docs/cpp_spec.md) | 实现契约 |
| [`../docs/cpp_plan.md`](../docs/cpp_plan.md) | 完整计划与风险清单 |

## 未实现

`w_d_density` / flow gate / flow 空间·时间平滑。这几项在两个 stage 配置里
**权重全是 0**（`flow_temporal_smooth: false`），实际训练不生效。

## 许可

- `third_party/gs_ct_rasterizer` / `gs_voxelizer`：fact-gs，MIT
- tiny-cuda-nn：BSD-3
- 光栅化 / 体素化反传部分参考 gsplat（Apache-2.0）
