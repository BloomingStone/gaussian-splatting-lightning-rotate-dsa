"""导出 C++ 推理所需的模型契约 + 数值 golden。

输出目录结构::

    model.json     结构描述（含 tcnn 网络配置）+ 元数据（相机 / volume / AABB）
    tensors.bin    float32 张量平铺；model.json 里记录每个张量的 offset / shape
    golden/        数值对齐目标（volume / render / deform），可选

**C++ 侧加载流程**（与 :func:`verify_export` 完全一致）：

1. 读 ``model.json`` + ``tensors.bin``；
2. 对每个 ``kind == "tcnn"`` 条目：用 ``item.config`` 建 tcnn 对象，
   再把对应张量整块拷入 ``params``（已实测跨实例逐位一致，无需理解内部布局）；
3. 按 ``deform`` 描述拼出形变场前向；
4. 相机直接用导出的 ``R`` / ``T`` / 内参。

用法::

    python -m xray_gs export-model --config configs/xray_gs/stage1.yaml \\
        --ckpt <ckpt> --out-dir export/cpp_stage1
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

FORMAT = "xray-gs-model/1"


# ---------------------------------------------------------------------------
# 张量打包
# ---------------------------------------------------------------------------
class _TensorWriter:
    """把所有张量写成单个 float32 平铺文件，并在 meta 里记录 offset。"""

    def __init__(self) -> None:
        self._chunks: list[np.ndarray] = []
        self._offset = 0
        self.meta: dict[str, dict[str, Any]] = {}

    def add(self, name: str, t: torch.Tensor) -> str:
        arr = t.detach().to(torch.float32).cpu().contiguous().numpy().reshape(-1)
        self.meta[name] = {
            "shape": list(t.shape),
            "offset": self._offset,
            "nbytes": int(arr.nbytes),
        }
        self._chunks.append(arr)
        self._offset += arr.nbytes
        return name

    def save(self, path: Path) -> int:
        if not self._chunks:
            path.write_bytes(b"")
            return 0
        np.concatenate(self._chunks).astype(np.float32).tofile(path)
        return self._offset


# ---------------------------------------------------------------------------
# 模块描述
# ---------------------------------------------------------------------------
def _is_tcnn(module: torch.nn.Module) -> bool:
    return hasattr(module, "n_input_dims") and (
        hasattr(module, "network_config") or hasattr(module, "encoding_config"))


def _describe_tcnn(module: torch.nn.Module, name: str, tw: _TensorWriter) -> dict:
    enc = hasattr(module, "encoding_config")
    params = getattr(module, "params")
    tw.add(name, params)
    return {
        "kind": "tcnn",
        "role": "encoding" if enc else "network",
        "n_input_dims": int(module.n_input_dims),
        "n_output_dims": int(module.n_output_dims),
        "config": getattr(module, "encoding_config" if enc else "network_config"),
        "tensor": name,
        "num_params": int(params.numel()),
    }


def _describe_act(module: torch.nn.Module) -> Optional[dict]:
    if isinstance(module, torch.nn.Tanh):
        return {"kind": "activation", "name": "tanh"}
    if isinstance(module, torch.nn.ReLU):
        return {"kind": "activation", "name": "relu"}
    if isinstance(module, torch.nn.Sigmoid):
        return {"kind": "activation", "name": "sigmoid"}
    return None


def _describe_sequential(module: torch.nn.Module, prefix: str,
                         tw: _TensorWriter) -> dict:
    """``xyz_warp`` / ``scaling_warp`` / ``density_warp`` 这类小链。

    既可能是单个 tcnn Network（``xyz_warp = get_linear(...)``），
    也可能是 Sequential（``scaling_warp = [linear, Tanh, ScaleShift]``）。
    """
    from .core.deform import D_DENSITY_SCALE, FlowGate, Scale, ScaleShift

    is_seq = isinstance(module, torch.nn.Sequential)
    children = list(module) if is_seq else [module]
    steps: list[dict] = []
    for i, child in enumerate(children):
        nm = f"{prefix}.{i}" if is_seq else prefix
        if _is_tcnn(child):
            steps.append(_describe_tcnn(child, nm, tw))
        elif (act := _describe_act(child)) is not None:
            steps.append(act)
        elif isinstance(child, Scale):
            steps.append({"kind": "scale", "s": child.s})
        elif isinstance(child, ScaleShift):
            steps.append({"kind": "scale_shift", "a": child.a, "b": child.b})
        elif isinstance(child, FlowGate):
            steps.append({
                "kind": "flow_gate",
                "learnable_bias": isinstance(child.bias, torch.nn.Parameter),
                "bias": float(child.bias.detach().cpu()),
                "tensor": tw.add(nm + ".bias", child.bias.detach().reshape(1)),
            })
        else:
            raise TypeError(f"无法描述 {nm}: {type(child)}")
    return {"kind": "sequential", "steps": steps, "d_density_scale": D_DENSITY_SCALE}


def _describe_skip_mlp(module, prefix: str, tw: _TensorWriter) -> dict:
    """``core.network.MLP``：每层后把输入原样拼回去的 skip-MLP。"""
    blocks = [
        _describe_tcnn(layer, f"{prefix}.skip_layers.{i}", tw)
        for i, layer in enumerate(module.skip_layers)
    ]
    out = _describe_tcnn(module.out_layer, f"{prefix}.out_layer", tw)
    return {"kind": "skip_mlp", "blocks": blocks, "out_layer": out}


def _describe_embedding(module, prefix: str, tw: _TensorWriter) -> dict:
    """位置 / 相位编码（纯数学，freq_bands 一并导出避免 C++ 重算）。"""
    from .core.encodings import PhaseEncoding, VectorPositionalEncoding

    bands = tw.add(prefix + ".freq_bands", module.freq_bands.reshape(-1))
    if isinstance(module, PhaseEncoding):
        return {
            "kind": "phase_encoding",
            "T": float(module.T),
            "n_frequencies": int(module.n_frequencies),
            "include_input": bool(module.include_input),
            "n_output_dims": int(module.output_channels),
            "freq_bands": bands,
        }
    if isinstance(module, VectorPositionalEncoding):
        return {
            "kind": "positional_encoding",
            "n_frequencies": int(module.n_frequencies),
            "input_channels": int(module.input_channels),
            "n_output_dims": int(module.output_channels),
            "freq_bands": bands,
        }
    raise TypeError(f"未知编码 {prefix}: {type(module)}")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def _export_deform(deform, tw: _TensorWriter) -> dict:
    from .core.deform import HashGridDeform

    assert isinstance(deform, HashGridDeform)
    cfg = deform.cfg
    d: dict[str, Any] = {
        "enable_flow": bool(cfg.enable_flow),
        "flow_multiplicative": bool(cfg.flow_multiplicative),
        "t_phase_combined": bool(cfg.t_phase_combined),
        "max_rotation": float(cfg.max_rotation),
        "d_scaling_min": float(cfg.d_scaling_min),
        "scene_min": -150.0,
        "scene_max": 150.0,
        # tcnn 输出为 fp16；原实现先在 fp32 下算轴向角/四元数，C++ 须照做
        "axial_cast_float32": True,
        "embed_fn": _describe_tcnn(deform.embed_fn.encoder, "deform.embed_fn", tw),
        "embed_t_fn": _describe_embedding(deform.embed_t_fn, "deform.embed_t_fn", tw),
        "combine_mlp": _describe_skip_mlp(deform.combine_mlp, "deform.combine_mlp", tw),
        "xyz_warp": _describe_sequential(deform.xyz_warp, "deform.xyz_warp", tw),
        "scaling_warp": _describe_sequential(deform.scaling_warp, "deform.scaling_warp", tw),
        "axial_angle_warp": _describe_sequential(
            deform.axial_angle_warp, "deform.axial_angle_warp", tw),
        "density_warp": _describe_sequential(
            deform.density_warp, "deform.density_warp", tw),
    }
    if deform.combine_phase_mlp is not None:
        d["combine_phase_mlp"] = _describe_skip_mlp(
            deform.combine_phase_mlp, "deform.combine_phase_mlp", tw)
        d["embed_phase_fn"] = _describe_embedding(
            deform.embed_phase_fn, "deform.embed_phase_fn", tw)
    else:
        d["combine_phase_mlp"] = None
        d["embed_phase_fn"] = None
    return d


def _export_cameras(meta, tw: _TensorWriter) -> list[dict]:
    from .data.cameras import build_cameras

    cams = build_cameras(meta)
    out = []
    for i in range(len(cams)):
        c = cams[i]
        out.append({
            "idx": int(c.idx.item()),
            "R": [float(x) for x in c.R.reshape(-1)],
            "T": [float(x) for x in c.T.reshape(-1)],
            "fx": float(c.fx.item()), "fy": float(c.fy.item()),
            "cx": float(c.cx.item()), "cy": float(c.cy.item()),
            "width": float(c.width.item()), "height": float(c.height.item()),
            "znear": float(c.znear.item()), "zfar": float(c.zfar.item()),
            "time": float(c.time.item()), "phase": float(c.phase.item()),
            # 供 C++ 自检
            "world_to_camera": [float(x) for x in c.world_to_camera.reshape(-1)],
            "full_projection": [float(x) for x in c.full_projection.reshape(-1)],
            "camera_center": [float(x) for x in c.camera_center.reshape(-1)],
        })
    return out


def export_model(trainer, out_dir: str, with_golden: bool = True,
                 time_s: float = 0.5, phase: float = 0.0,
                 n_render_cams: int = 3) -> dict[str, str]:
    """把 Trainer 的模型导出成 C++ 可读的包，返回各文件路径。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tw = _TensorWriter()

    # --- 高斯 ---
    g = trainer.gaussians
    gaussians = {
        "n": int(g.n_gaussians),
        "tensors": {
            "means": tw.add("gaussians.means", g.get_means()),
            "density": tw.add("gaussians.density", g.get_density()),
            "scales": tw.add("gaussians.scales", g.get_scales()),
            "rotations": tw.add("gaussians.rotations", g.get_rotations()),
        },
        # 渲染时密度按 Softplus(10) 激活前的值保存（get_density 已含激活），
        # C++ 直接用 density 即可；scale_activation 仅用于 densify，推理不需要。
    }

    meta = trainer.meta
    model: dict[str, Any] = {
        "format": FORMAT,
        "gaussians": gaussians,
        "deform": _export_deform(trainer.deform, tw),
        "cameras": _export_cameras(meta, tw),
        "volume": {
            "size": [int(v) for v in meta.volume_size],
            "centering_affine": [float(x) for x in meta.centering_affine.reshape(-1)],
        },
        "aabb": None,
        # golden 对齐用的评估时刻（C++ 自检直接读，避免两边硬编码）
        "eval": {"time": float(time_s), "phase": float(phase)},
        "train_config": {
            "flow_multiplicative": bool(trainer.cfg.deform.flow_multiplicative),
            "enable_flow": bool(trainer.cfg.deform.enable_flow),
        },
    }

    if meta.label_3d_info is not None:
        aabb = meta.label_3d_info.aabb
        idx = np.argwhere(aabb)
        if len(idx):
            model["aabb"] = {
                "min": [int(x) for x in idx.min(0)],
                "max": [int(x) for x in idx.max(0)],
            }

    nbytes = tw.save(out / "tensors.bin")
    model["tensors_bin"] = {"file": "tensors.bin", "nbytes": nbytes,
                            "dtype": "float32", "tensors": tw.meta}
    (out / "model.json").write_text(
        json.dumps(model, indent=2, ensure_ascii=False), encoding="utf-8")

    paths = {"model": str(out / "model.json"), "tensors": str(out / "tensors.bin")}
    print(f"[export] {out/'model.json'}  ({nbytes/1e6:.1f} MB tensors)", flush=True)

    if with_golden:
        paths.update(_write_golden(trainer, out / "golden", time_s, phase, n_render_cams))
    return paths


def _dump_raw(gdir: Path, arrays: dict[str, np.ndarray]) -> dict[str, str]:
    """把 golden 数组额外落成裸 float32 bin，方便 C++ 直接读（免去 npz 解析）。

    写入 ``gdir/raw/<key>.bin`` + ``gdir/raw/shapes.json``（记录各数组形状）。
    """
    rdir = gdir / "raw"
    rdir.mkdir(parents=True, exist_ok=True)
    shapes: dict[str, list[int]] = {}
    for k, v in arrays.items():
        a = np.ascontiguousarray(v, dtype=np.float32)
        a.tofile(rdir / f"{k}.bin")
        shapes[k] = list(a.shape)
    (rdir / "shapes.json").write_text(json.dumps(shapes, indent=1), encoding="utf-8")
    return {"golden_raw_dir": str(rdir)}


@torch.no_grad()
def _write_golden(trainer, gdir: Path, time_s: float, phase: float,
                  n_render_cams: int) -> dict[str, str]:
    """写数值对齐目标：density volume / 渲染图 / 形变场输出。"""
    from .core.deform import apply_deform
    from .core.renderer import render
    from .data.cameras import build_cameras

    gdir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    # --- 1. deform 输出（一批点）---
    n = trainer.gaussians.n_gaussians
    gen = torch.Generator(device="cpu").manual_seed(2024)
    xyz = (torch.rand(min(n, 4096), 3, generator=gen) * 300 - 150).to(trainer.device)
    t = torch.full((xyz.shape[0], 1), time_s, device=trainer.device)
    ph = torch.full((xyz.shape[0], 1), phase, device=trainer.device)
    d = trainer.deform(xyz, t, ph)
    p = gdir / "deform.npz"
    np.savez_compressed(
        p, xyz=xyz.cpu().numpy(), time=np.float32(time_s), phase=np.float32(phase),
        d_xyz=d.d_xyz.cpu().numpy(), d_scaling=d.d_scaling.cpu().numpy(),
        d_rotation=d.d_rotation.cpu().numpy(), d_density=d.d_density.cpu().numpy())
    paths["golden_deform"] = str(p)

    raw: dict[str, np.ndarray] = {
        "xyz": xyz.cpu().numpy(),
        "d_xyz": d.d_xyz.cpu().numpy(),
        "d_scaling": d.d_scaling.cpu().numpy(),
        "d_rotation": d.d_rotation.cpu().numpy(),
        "d_density": d.d_density.cpu().numpy(),
    }

    # --- 2. 渲染 ---
    cams = build_cameras(trainer.meta)
    ids = list(range(min(n_render_cams, len(cams))))
    renders = {}
    for i in ids:
        cam = cams[i].to(trainer.device)
        tv = cam.time.reshape(1).expand(n, -1)
        pv = cam.phase.reshape(1).expand(n, -1)
        dd = trainer.deform(trainer.gaussians.get_means(), tv, pv)
        nx, ns, nr, nd = apply_deform(
            trainer.gaussians.get_means(), trainer.gaussians.get_scales(),
            trainer.gaussians.get_rotations(), trainer.gaussians.get_density(),
            dd, trainer.cfg.deform.flow_multiplicative)
        renders[f"cam_{i:04d}"] = render(nx, ns, nr, nd, cam)["gray_image"].cpu().numpy()
    p = gdir / "render.npz"
    np.savez_compressed(p, **renders)
    paths["golden_render"] = str(p)
    raw.update(renders)

    # --- 3. density volume ---
    vol = trainer.extract_volume(time_s, phase)
    p = gdir / f"volume_t{time_s:.3f}_p{phase:.3f}.npy"
    np.save(p, vol.astype(np.float32))
    paths["golden_volume"] = str(p)
    raw["volume"] = vol

    paths.update(_dump_raw(gdir, raw))

    print(f"[export] golden -> {gdir}  (raw: {len(raw)} 个数组)", flush=True)
    return paths


# ---------------------------------------------------------------------------
# 契约校验：完全模拟 C++ 的加载路径
# ---------------------------------------------------------------------------
def _read_tensors(model: dict, out_dir: Path) -> dict[str, torch.Tensor]:
    """按 model.json 的 offset 从 tensors.bin 读出全部张量。"""
    buf = np.fromfile(out_dir / model["tensors_bin"]["file"], dtype=np.float32)
    out = {}
    for name, m in model["tensors_bin"]["tensors"].items():
        n = int(np.prod(m["shape"])) if m["shape"] else 1
        off = m["offset"] // 4
        out[name] = torch.from_numpy(buf[off:off + n].reshape(m["shape"]).copy())
    return out


@torch.no_grad()
def verify_export(out_dir: str, tol: float = 1e-4) -> dict[str, float]:
    """从导出包重建形变场，与 golden 对比。

    这条路径与 C++ 端要实现的完全一致：
    ``读 model.json → 按 config 建 tcnn → 拷 params → 拼形变场前向``。
    所有指标应为 ~1e-7 量级（仅 tcnn kernel 的浮点差异）。
    """
    import tinycudann as tcnn

    out = Path(out_dir)
    model = json.loads((out / "model.json").read_text(encoding="utf-8"))
    tensors = _read_tensors(model, out)
    dev = "cuda"
    dfm = model["deform"]

    def build(item: dict):
        if item["role"] == "encoding":
            m = tcnn.Encoding(n_input_dims=item["n_input_dims"],
                              encoding_config=item["config"])
        else:
            m = tcnn.Network(n_input_dims=item["n_input_dims"],
                             n_output_dims=item["n_output_dims"],
                             network_config=item["config"])
        with torch.no_grad():
            m.params.copy_(tensors[item["tensor"]].reshape(-1).to(m.params.device))
        return m.to(dev)

    def enc_pos(item: dict, x: torch.Tensor) -> torch.Tensor:
        """VectorPositionalEncoding: [x, sin(x f0), cos(x f0), ...]"""
        fb = tensors[item["freq_bands"]].to(dev)
        ang = x.unsqueeze(-1) * fb                       # (N, C, F)
        sc = torch.stack([ang.sin(), ang.cos()], dim=-1)
        return torch.cat([x, sc.flatten(1)], dim=-1)

    def enc_phase(item: dict, x: torch.Tensor) -> torch.Tensor:
        """PhaseEncoding: sin/cos(2πk/T · x)，先 fmod 到 [0, T)。"""
        fb = tensors[item["freq_bands"]].to(dev)
        T = item["T"]
        xw = torch.fmod(x, T) if isinstance(T, float) else x
        ang = xw.unsqueeze(-1) * fb
        sc = torch.stack([ang.sin(), ang.cos()], dim=-1).flatten(1)
        return torch.cat([xw, sc], dim=-1) if item["include_input"] else sc

    def run_seq(desc: dict, inp: torch.Tensor) -> torch.Tensor:
        cur = inp
        for st in desc["steps"]:
            k = st["kind"]
            if k == "tcnn":
                cur = build(st)(cur)
            elif k == "activation":
                cur = {"tanh": torch.tanh, "relu": torch.relu,
                       "sigmoid": torch.sigmoid}[st["name"]](cur)
            elif k == "scale":
                cur = cur * st["s"]
            elif k == "scale_shift":
                cur = cur * st["a"] + st["b"]
            elif k == "flow_gate":
                cur = torch.sigmoid(cur + st["bias"])
            else:
                raise ValueError(f"未知 step {k}")
        return cur

    def run_skip_mlp(desc: dict, x: torch.Tensor) -> torch.Tensor:
        h, x_in = x, x
        for b in desc["blocks"]:
            h = build(b)(h)
            h = torch.cat([x_in, h], dim=-1)
        return build(desc["out_layer"])(h)

    # --- 输入 ---
    gen = np.load(out / "golden" / "deform.npz")
    xyz = torch.from_numpy(gen["xyz"]).to(dev)

    enc_x = build(dfm["embed_fn"])
    x_norm = ((xyz - dfm["scene_min"]) / (dfm["scene_max"] - dfm["scene_min"])).clamp(0, 1)
    x_emb = enc_x(x_norm)

    n = xyz.shape[0]
    t_val = torch.full((n, 1), float(gen["time"]), device=dev)
    p_val = torch.full((n, 1), float(gen["phase"]), device=dev)
    t_emb = enc_pos(dfm["embed_t_fn"], t_val)

    if dfm["t_phase_combined"]:
        h_all = run_skip_mlp(dfm["combine_mlp"],
                             torch.cat([x_emb, t_emb, enc_phase(dfm["embed_phase_fn"], p_val)], dim=-1))
        h_mov = h_flow = h_all
    else:
        h_flow = run_skip_mlp(dfm["combine_mlp"], torch.cat([x_emb, t_emb], dim=-1))
        h_mov = run_skip_mlp(dfm["combine_phase_mlp"],
                             torch.cat([x_emb, enc_phase(dfm["embed_phase_fn"], p_val)], dim=-1))

    # --- 各分支 ---
    d_xyz = run_seq(dfm["xyz_warp"], h_mov)
    d_scaling = run_seq(dfm["scaling_warp"], h_mov)

    axial = run_seq(dfm["axial_angle_warp"], h_mov)
    if dfm.get("axial_cast_float32", True):
        axial = axial.float()      # tcnn 输出 fp16，四元数需在 fp32 下算
    omega = torch.sqrt((axial ** 2).sum(-1, keepdim=True) + 1e-10)
    mr = dfm["max_rotation"]
    if mr is not None:
        clamped = torch.tanh(omega / mr) * mr
        axial = axial * (clamped / (omega + 1e-10))
        omega = clamped
    q_w = torch.cos(omega / 2.0)
    q_v = axial / 2.0 * torch.sinc(omega / (2.0 * torch.pi))
    d_rotation = torch.nn.functional.normalize(torch.cat([q_w, q_v], dim=-1), dim=-1)

    if dfm["enable_flow"]:
        d_density = run_seq(dfm["density_warp"], h_flow)
    else:
        fill = 1.0 if dfm["flow_multiplicative"] else 0.0
        d_density = torch.full((n, 1), fill, device=dev)

    got = {"d_xyz": d_xyz, "d_scaling": d_scaling,
           "d_rotation": d_rotation, "d_density": d_density}
    res: dict[str, float] = {}
    ok = True
    for k, v in got.items():
        ref = torch.from_numpy(gen[k]).to(dev).float()
        dmax = (v.float() - ref).abs().max().item()
        res[k] = dmax
        ok &= dmax < tol
        print(f"[verify] {k:12s} max|diff| = {dmax:.3e}  {'OK' if dmax < tol else 'FAIL'}",
              flush=True)
    print(f"[verify] {'PASS' if ok else 'FAIL'} (tol={tol:g})", flush=True)
    return res
