"""手写训练循环（无 PyTorch Lightning）。

一条流程覆盖 stage1 / stage2 / joint：
- ``init_from`` 有值 → 加载 ckpt（按 ckpt 中 means 数量重建高斯）；否则随机初始化；
- ``freeze`` → 冻结指定参数前缀（stage2 用 ``["gaussians", "deform.motion"]``）；
- ``deform.enable_flow`` → 是否有 flow 分支。
"""

from __future__ import annotations

import glob
import math
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR

from .config import TrainConfig
from .core.deform import DeformsMARecorder, HashGridDeform, apply_deform
from .core.densify import DensifyController
from .core.gaussians import DENSITY, MEAN, ROTATION, SCALE, XrayGaussians
from .core.renderer import render, voxelize
from .data.build import build_dataloaders
from .data.cloud import random_point_cloud
from .losses.image_loss import _ensure_nchw, compute_loss
from .losses.ssim import ssim as ssim_fn


# ---------------------------------------------------------------------------
def linear_noise(step: int, lr_init: float, lr_final: float,
                 lr_delay_steps: int = 0, lr_delay_mult: float = 1.0,
                 max_steps: int = 1_000_000) -> float:
    """AST 时间抖动强度（与旧 get_linear_noise_func 一致）。"""
    if step < 0 or (lr_init == 0.0 and lr_final == 0.0):
        return 0.0
    if lr_delay_steps > 0:
        delay_rate = lr_delay_mult + (1 - lr_delay_mult) * np.sin(
            0.5 * np.pi * np.clip(step / lr_delay_steps, 0, 1))
    else:
        delay_rate = 1.0
    t = np.clip(step / max_steps, 0, 1)
    return float(delay_rate * (lr_init * (1 - t) + lr_final * t))


def _is_frozen(freeze: set[str], prefix: str) -> bool:
    return any(p == prefix or p.startswith(prefix + ".") for p in freeze)


class Trainer:
    def __init__(self, cfg: TrainConfig, *, initial_points: np.ndarray | None = None):
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.global_step = 0
        self._last_log = ""
        self._build(initial_points)

    # ------------------------------------------------------------------
    def _build(self, initial_points: np.ndarray | None = None) -> None:
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        self.train_loader, self.val_loader, self.meta = build_dataloaders(
            cfg.data, shuffle_seed=cfg.seed)

        train_set = self.train_loader.dataset
        self.train_set_length = len(train_set)
        cc = train_set.cameras.camera_center
        max_d = (cc - cc.mean(dim=0)).norm(dim=-1).max()
        self.camera_extent = float(max_d * 1.1)
        self.prune_extent = self.camera_extent

        # 高斯 + 形变场（先建 deform，便于 init_from 时加载其权重）
        self.gaussians = XrayGaussians().to(self.device)
        self.deform = HashGridDeform(cfg.deform).to(self.device)
        if cfg.init_from:
            # init_from 只加载参数（step 归零），续训请用 resume=True
            self._load_checkpoint(cfg.init_from, resume=False)
        else:
            xyz = initial_points
            if xyz is None:
                xyz = random_point_cloud(self.meta, cfg.data.num_points, seed=0)
            self.gaussians.setup_from_pcd(xyz, init_scale=1.0)
            self.gaussians.to(self.device)
            self.gaussians.deforms_recorder.setup(self.gaussians.n_gaussians, self.device)

        # 冻结
        self.freeze = cfg.resolve_freeze()
        self.gaussians_frozen = _is_frozen(self.freeze, "gaussians")
        if self.gaussians_frozen:
            for p in self.gaussians.parameters():
                p.requires_grad_(False)
        self.deform.freeze_by_names(self.freeze)

        # 优化器 & 调度器
        self.optimizers, self.schedulers = self._build_optimizers()

        # densify
        densify_cfg = cfg.densify
        if self.gaussians_frozen and "densify.enable" not in self.freeze:
            densify_cfg = type(densify_cfg)(**{**densify_cfg.__dict__, "enable": False})
        self.densify = DensifyController(densify_cfg)
        self.densify.setup(self.gaussians.n_gaussians, self.device, self.camera_extent)

        self.smooth_term_max_steps = cfg.max_steps * 0.8

    # ------------------------------------------------------------------
    def _build_optimizers(self):
        cfg = self.cfg
        go, do = cfg.gaussian_opt, cfg.deform_opt
        optimizers, schedulers = [], []

        # --- 高斯 ---
        if not self.gaussians_frozen:
            spatial = go.spatial_lr_scale if go.spatial_lr_scale > 0 else self.camera_extent
            means_lr = go.means_lr_init
            means_final = go.means_lr_final * spatial

            opt_means = Adam([{"params": [self.gaussians.gaussians[MEAN]], "name": MEAN}],
                             lr=means_lr, eps=1e-15)
            sch_means = LambdaLR(
                opt_means,
                lr_lambda=lambda s: math.exp(
                    math.log(means_lr) * (1 - min(s / cfg.max_steps, 1))
                    + math.log(means_final) * min(s / cfg.max_steps, 1)
                ) / means_lr,
            )
            optimizers.append(opt_means)
            schedulers.append(sch_means)

            rest = [
                {"params": [self.gaussians.gaussians[DENSITY]], "name": DENSITY, "lr": go.density_lr},
                {"params": [self.gaussians.gaussians[SCALE]], "name": SCALE, "lr": go.scales_lr},
                {"params": [self.gaussians.gaussians[ROTATION]], "name": ROTATION, "lr": go.rotations_lr},
            ]
            optimizers.append(Adam(rest, lr=0.0, eps=1e-15))

        # --- 形变 ---
        params = [p for p in self.deform.parameters() if p.requires_grad]
        if params:
            flow_lr = do.flow_lr
            if flow_lr is not None and flow_lr != do.lr:
                from .core.deform import FLOW_PARAM_PREFIXES
                flow_p, other_p = [], []
                for name, p in self.deform.named_parameters():
                    if not p.requires_grad:
                        continue
                    (flow_p if name.startswith(FLOW_PARAM_PREFIXES) else other_p).append(p)
                groups = []
                if other_p:
                    groups.append({"params": other_p, "name": "deform_motion", "lr": do.lr})
                if flow_p:
                    groups.append({"params": flow_p, "name": "deform_flow", "lr": flow_lr})
            else:
                groups = [{"params": params, "name": "deform"}]

            opt_deform = Adam(groups, lr=do.lr, eps=do.eps)
            k = do.lr_final_factor
            warm = do.warm_up
            max_s = 40_000
            sch_deform = LambdaLR(
                opt_deform,
                lr_lambda=lambda i: k ** min((i - warm) / (max_s - warm), 1),
            )
            optimizers.append(opt_deform)
            schedulers.append(sch_deform)

        return optimizers, schedulers

    # ------------------------------------------------------------------
    def _load_checkpoint(self, path: str, resume: bool = False) -> None:
        p = Path(path)
        if p.is_dir():
            ckpts = sorted(glob.glob(str(p / "checkpoints" / "*.ckpt")))
            if not ckpts:
                raise FileNotFoundError(f"{path} 下没有 checkpoints/*.ckpt")
            p = Path(ckpts[-1])
        ck = torch.load(str(p), map_location="cpu", weights_only=False)
        sd = ck["state_dict"]

        # 高斯：按 ckpt 中 means 数量重建
        g_sd = {}
        for k, v in sd.items():
            for prefix in ("gaussian_model.gaussians.", "gaussians."):
                if k.startswith(prefix):
                    g_sd[k[len(prefix):]] = v
                    break
        if "means" not in g_sd:
            raise KeyError(f"ckpt {p} 中没有 gaussian means")
        n = g_sd["means"].shape[0]
        self.gaussians.setup_from_number(n, self.device)
        for name in (MEAN, DENSITY, SCALE, ROTATION):
            if name in g_sd:
                self.gaussians.gaussians[name] = nn.Parameter(g_sd[name].float().to(self.device))

        # 形变场
        d_sd = {}
        for k, v in sd.items():
            for prefix in ("renderer.deform_model.", "deform."):
                if k.startswith(prefix):
                    d_sd[k[len(prefix):]] = v
                    break
        if d_sd:
            missing, unexpected = self.deform.load_state_dict(d_sd, strict=False)
            unexpected = [u for u in unexpected if not u.startswith("coronary_props_warp")]
            if missing:
                print(f"[load] deform missing keys: {missing}")
            if unexpected:
                print(f"[load] deform unexpected keys: {unexpected}")
        # 续训才继承 step；初始化（stage2 从 stage1 ckpt 出发）从 0 开始
        self.global_step = int(ck.get("global_step", 0)) if resume else 0
        print(f"[load] 已从 {p} 加载（n_gaussians={n}, step={self.global_step}）")

    # ------------------------------------------------------------------
    def save_checkpoint(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        sd = {}
        for name in (MEAN, DENSITY, SCALE, ROTATION):
            sd[f"gaussian_model.gaussians.{name}"] = self.gaussians.gaussians[name].detach().cpu()
        for k, v in self.deform.state_dict().items():
            sd[f"renderer.deform_model.{k}"] = v.detach().cpu()
        torch.save({
            "state_dict": sd,
            "global_step": self.global_step,
            "hyper_parameters": {"config": self.cfg.__dict__},
        }, path)
        print(f"[save] {path}", flush=True)

    def _dump_run_config(self) -> None:
        """把本次训练配置写到 ``out_dir/run_config.yaml``（便于复现与 viewer 加载）。"""
        from .config import dump_config

        import yaml

        os.makedirs(self.cfg.out_dir, exist_ok=True)
        p = os.path.join(self.cfg.out_dir, "run_config.yaml")
        with open(p, "w") as f:
            yaml.safe_dump(dump_config(self.cfg), f, sort_keys=False,
                           allow_unicode=True)
        print(f"[config] {p}", flush=True)

    # ------------------------------------------------------------------
    def fit(self) -> dict:
        cfg = self.cfg
        self._dump_run_config()
        ascii_cfg = cfg.deform
        ast_enabled = cfg.deform_opt.enable_ast
        ramp_steps = 2000
        warm_up = cfg.deform_opt.warm_up

        done = self.global_step
        t0 = time.time()
        while done < cfg.max_steps:
            for item in self.train_loader:
                if done >= cfg.max_steps:
                    break
                done += 1
                self.global_step = done
                self._train_step(done, item, ast_enabled, ramp_steps, warm_up)

                if done % cfg.log_every == 0:
                    elapsed = time.time() - t0
                    print(f"[{done}/{cfg.max_steps}] {self._last_log}  "
                          f"n_gauss={self.gaussians.n_gaussians}  {elapsed:.0f}s",
                          flush=True)

                if cfg.val_every > 0 and done % cfg.val_every == 0:
                    self.validate(done)

                if done in cfg.save_iterations:
                    self.save_checkpoint(os.path.join(cfg.out_dir, "checkpoints",
                                                      f"step={done}.ckpt"))
        return {"global_step": self.global_step, "n_gaussians": self.gaussians.n_gaussians}

    # ------------------------------------------------------------------
    def _train_step(self, step, item, ast_enabled, ramp_steps, warm_up) -> None:
        cfg = self.cfg
        camera, image, _ = item
        camera = camera.to(self.device)
        gt = image.gt_image.to(self.device)

        n = self.gaussians.n_gaussians
        time_ = camera.time.unsqueeze(0).expand(n, -1)
        phase = camera.phase.unsqueeze(0).expand(n, -1)

        if ast_enabled:
            interval = 1.0 / ((step % self.train_set_length) + 1)
            noise = torch.randn(1, 1, device=self.device).expand(n, -1) \
                * interval * linear_noise(step, 0.1, 1e-15, lr_delay_mult=0.01,
                                          max_steps=self.smooth_term_max_steps)
            time_ = time_ + noise
            phase = phase + noise

        xyz = self.gaussians.get_means()
        scales = self.gaussians.get_scales()
        rots = self.gaussians.get_rotations()
        density = self.gaussians.get_density()

        deforms = self.deform(xyz.detach(), time_.detach(), phase.detach())

        # density ramp
        alpha = 1.0 if ramp_steps <= 0 else float(max(0.0, min(1.0, (step - warm_up) / ramp_steps)))
        if cfg.deform.flow_multiplicative:
            deforms.d_density = 1.0 + (deforms.d_density - 1.0) * alpha
        else:
            deforms.d_density = deforms.d_density * alpha

        new_xyz, new_scale, new_rot, new_density = apply_deform(
            xyz, scales, rots, density, deforms, cfg.deform.flow_multiplicative)

        out = render(new_xyz, new_scale, new_rot, new_density, camera)

        d_mean, d_var = self._ema_update(deforms)

        loss, metrics = compute_loss(
            out["gray_image"], gt, self.gaussians, deforms, d_mean, d_var,
            camera, step, cfg.loss, cfg.deform.flow_multiplicative,
            deform_reg=self.deform.get_last_regularization(),
        )

        for opt in self.optimizers:
            opt.zero_grad(set_to_none=True)
        self.densify.before_backward(out["means2D"])
        loss.backward()
        self.densify.after_backward(
            out["means2D"], out["radii"], out["visibility_filter"],
            self.gaussians, self.optimizers, step, cfg.max_steps)
        for opt in self.optimizers:
            opt.step()
        for sch in self.schedulers:
            sch.step()

        self._last_log = (f"loss={loss.item():.4f} gray={metrics['gray_loss'].item():.4f} "
                          f"ssim={metrics['ssim_loss'].item():.4f}")

    def _ema_update(self, deforms):
        rec: DeformsMARecorder = self.gaussians.deforms_recorder
        if rec.mean is None or rec.mean.shape[0] != self.gaussians.n_gaussians:
            rec.setup(self.gaussians.n_gaussians, self.device)
        rec.update(deforms)
        return rec.get_deforms_mean(), rec.get_deforms_var()

    # ------------------------------------------------------------------
    @torch.no_grad()
    def validate(self, step: int = 0) -> dict:
        n_batches = min(self.cfg.val_batches, len(self.val_loader))
        psnrs, ssims = [], []
        for i, item in enumerate(self.val_loader):
            if i >= n_batches:
                break
            camera, image, _ = item
            camera = camera.to(self.device)
            gt = image.gt_image.to(self.device)
            n = self.gaussians.n_gaussians
            time_ = camera.time.unsqueeze(0).expand(n, -1)
            phase = camera.phase.unsqueeze(0).expand(n, -1)

            xyz = self.gaussians.get_means()
            deforms = self.deform(xyz.detach(), time_.detach(), phase.detach())
            nx, ns, nr, nd = apply_deform(
                xyz, self.gaussians.get_scales(), self.gaussians.get_rotations(),
                self.gaussians.get_density(), deforms,
                self.cfg.deform.flow_multiplicative)
            out = render(nx, ns, nr, nd, camera)

            pred = _ensure_nchw(out["gray_image"].clamp(0, 1))
            g = _ensure_nchw(gt)
            mse = ((pred - g) ** 2).mean().item()
            psnrs.append(-10 * math.log10(max(mse, 1e-12)))
            ssims.append(ssim_fn(pred.float(), g.float()).item())

        res = {"psnr": float(np.mean(psnrs)) if psnrs else 0.0,
               "ssim": float(np.mean(ssims)) if ssims else 0.0}
        print(f"[val {step}] PSNR={res['psnr']:.2f} SSIM={res['ssim']:.4f}", flush=True)
        return res

    # ------------------------------------------------------------------
    @torch.no_grad()
    def extract_volume(self, time_s: float = 0.5, phase: float = 0.0) -> np.ndarray:
        """把高斯形变到 (time, phase) 后体素化为密度体。"""
        n = self.gaussians.n_gaussians
        t = torch.full((n, 1), time_s, device=self.device)
        ph = torch.full((n, 1), phase, device=self.device)
        xyz = self.gaussians.get_means()
        deforms = self.deform(xyz.detach(), t, ph)
        nx, ns, nr, nd = apply_deform(
            xyz, self.gaussians.get_scales(), self.gaussians.get_rotations(),
            self.gaussians.get_density(), deforms,
            self.cfg.deform.flow_multiplicative)
        shape = tuple(int(x) for x in self.meta.volume_size)
        return voxelize(nx, ns, nr, nd, shape, self.meta.centering_affine, to_cpu=True)
