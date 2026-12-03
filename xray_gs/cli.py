"""命令行入口：``xray_gs train`` / ``export`` / ``eval`` / ``viewer``。

用法::

    python -m xray_gs train  --config configs/xray_gs/stage1.yaml [--max-steps N] [--out-dir DIR]
    python -m xray_gs export --config ... --ckpt path [--time 0.5] [--phase 0.0]
    python -m xray_gs eval   --config ... --ckpt path [--max-batches N]
    python -m xray_gs viewer --config ... --ckpt path [--port 8080]
"""

from __future__ import annotations

import argparse
import json

from .config import load_config
from .train import train


def _apply_overrides(cfg, args):
    if getattr(args, "max_steps", None):
        cfg.max_steps = args.max_steps
    if getattr(args, "out_dir", None):
        cfg.out_dir = args.out_dir
    if getattr(args, "init_from", None):
        cfg.init_from = args.init_from
    if getattr(args, "max_steps", None) and cfg.save_iterations:
        cfg.save_iterations = [cfg.max_steps]
    return cfg


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="xray_gs")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="训练")
    p_train.add_argument("--config", required=True)
    p_train.add_argument("--max-steps", type=int, default=None)
    p_train.add_argument("--out-dir", default=None)
    p_train.add_argument("--init-from", default=None)

    p_export = sub.add_parser("export", help="导出 density/label")
    p_export.add_argument("--config", required=True)
    p_export.add_argument("--ckpt", required=True)
    p_export.add_argument("--out-dir", default=None)
    p_export.add_argument("--time", type=float, default=0.5)
    p_export.add_argument("--phase", type=float, default=0.0)
    p_export.add_argument("--threshold", type=float, default=0.0344)

    p_eval = sub.add_parser("eval", help="评估（2D grid）")
    p_eval.add_argument("--config", required=True)
    p_eval.add_argument("--ckpt", required=True)
    p_eval.add_argument("--max-batches", type=int, default=0)

    p_view = sub.add_parser("viewer", help="启动网页可视化")
    p_view.add_argument("--config", required=True)
    p_view.add_argument("--ckpt", required=True)
    p_view.add_argument("--host", default="0.0.0.0")
    p_view.add_argument("--port", type=int, default=8080)

    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if args.cmd == "train":
        cfg = _apply_overrides(cfg, args)
        result = train(cfg)
        print(f"[done] {result}", flush=True)

    elif args.cmd == "export":
        from .export import export_volume
        from .trainer import Trainer
        cfg.init_from = args.ckpt
        trainer = Trainer(cfg)
        out_dir = args.out_dir or f"{cfg.out_dir}/export"
        paths = export_volume(trainer, out_dir, args.time, args.phase, args.threshold)
        print(json.dumps(paths, indent=2), flush=True)

    elif args.cmd == "eval":
        from .evaluate import evaluate_2d
        from .trainer import Trainer
        cfg.init_from = args.ckpt
        trainer = Trainer(cfg)
        res = evaluate_2d(trainer, max_batches=args.max_batches)
        print(json.dumps(res, indent=2), flush=True)

    elif args.cmd == "viewer":
        from .trainer import Trainer
        from .viewer import ViewerConfig, XRayViewer
        cfg.init_from = args.ckpt
        trainer = Trainer(cfg)
        XRayViewer(trainer, ViewerConfig(host=args.host, port=args.port)).start()


if __name__ == "__main__":
    main()
