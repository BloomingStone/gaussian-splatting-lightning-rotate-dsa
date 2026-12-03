"""诊断乘法 flow 的 m 分布：加载 stage2 乘法版 ckpt，打印不同 time/phase 下 m 的统计。

用法:
    pixi run python scripts/eval/diag_flow_m.py validate \
        --config configs/gen_4d_output_all/flow-mlp-stage2-flow.yaml \
        --data.path <case_dir> --ckpt_path <ckpt> \
        --model.renderer.init_args.deform_model_config.init_args.flow_multiplicative true
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from lightning.pytorch.callbacks import Callback

from internal.cli import CLI
from internal.gaussian_splatting import GaussianSplatting
from internal.datamodule import DataModule


class MDiag(Callback):
    def on_validation_start(self, trainer, pl_module):
        gs = pl_module.gaussian_model
        means = gs.get_means().detach()
        density = gs.get_density().detach()
        deform_model = pl_module.renderer.deform_model
        device = means.device
        n = means.shape[0]

        print("\n===== m 分布诊断 =====")
        print(f"base density: mean={density.mean():.4f} std={density.std():.4f} "
              f"max={density.max():.4f} min={density.min():.4f}")

        times = [0.0, 0.05, 0.1, 0.15, 0.22, 0.3, 0.5, 0.7, 0.9, 1.0]
        print(f"{'time':>6} | {'m_mean':>8} {'m_std':>8} {'m_min':>8} {'m_max':>8} | {'density_mean':>12}")
        for t in times:
            with torch.no_grad():
                deforms = deform_model(
                    xyz=means,
                    t=torch.full((n, 1), t, device=device),
                    phase=torch.full((n, 1), 0.0, device=device),
                )
                m = deforms.d_density
                d = density * m  # 乘法密度
            print(f"{t:6.3f} | {m.mean():8.4f} {m.std():8.4f} {m.min():8.4f} {m.max():8.4f} | {d.mean():12.4f}")

        # 高密度区域的 m（血管内）
        hi_mask = density > torch.quantile(density, 0.9)
        print(f"\n高密度高斯数: {hi_mask.sum()} / {n}")
        for t in [0.0, 0.1, 0.22, 0.5, 1.0]:
            with torch.no_grad():
                deforms = deform_model(
                    xyz=means,
                    t=torch.full((n, 1), t, device=device),
                    phase=torch.full((n, 1), 0.0, device=device),
                )
                m_hi = deforms.d_density[hi_mask]
            print(f"t={t:.2f} 高密度区 m: mean={m_hi.mean():.4f} min={m_hi.min():.4f}")

        sys.stdout.flush()
        os._exit(0)


class DiagCLI(CLI):
    def before_validate(self):
        self.trainer.callbacks.append(MDiag())


def main():
    DiagCLI(
        GaussianSplatting,
        DataModule,
        seed_everything_default=42,
        auto_configure_optimizers=False,
        trainer_defaults={
            "accelerator": "gpu",
            "strategy": "auto",
            "devices": 1,
            "num_sanity_val_steps": 0,
            "max_steps": 30_000,
            "use_distributed_sampler": False,
            "enable_checkpointing": False,
        },
    )


if __name__ == "__main__":
    main()
