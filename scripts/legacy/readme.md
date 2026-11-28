# legacy/ — 过时 / 一次性脚本

本目录保留已不再使用或用途不明确的脚本，备查。

- `train_all.py` / `train_all.nu` — 早期批量 ASOCA 训练 runner（基于旧 `rotate_xray_3dgr` config），已被 `asoca/run_asoca_l*.sh` 取代。
- `check_odl_forward_proj.py` — ODL 前向投影验证（label nii → ODL 前向投影）。
- `gen_odl_init_for_r2g.py` — 为 r2_gaussian 生成基于 ODL FDK 的初始化点云。
- `gen_random_init_for_r2g.py` — 为 r2_gaussian 生成随机初始化点云。
- `collect_init_points_results.py` — 汇总对比 init-points 实验（10K/20K/5K）结果。
- `quantify_gaussian_overlap.py` — 量化高斯点云重叠率、各向异性和 3D 毛刺。
- `prune_overlap_gaussians.py` — 训练后冗余高斯剪枝（后处理诊断）。
- `stage1_analyze_deform.py` — 分析 stage1 形变场以定位针状/spike 伪影成因。
- `merge_tensorboards.py` — 聚合 TensorBoard 标量日志并汇总最终指标。
