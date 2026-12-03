"""命令行入口：``xray_gs train`` / ``export`` / ``eval`` / ``viewer``。

用法::

    python -m xray_gs train  --config configs/xray_gs/stage1.yaml [--max-steps N] [--out-dir DIR]
    python -m xray_gs export --config ... --ckpt path [--time 0.5] [--phase 0.0]
    python -m xray_gs eval   --config ... --ckpt path [--2d] [--3d] [--max-batches N]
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

    p_eval = sub.add_parser("eval", help="评估（2D grid / 3D volume）")
    p_eval.add_argument("--config", required=True)
    p_eval.add_argument("--ckpt", required=True)
    p_eval.add_argument("--2d", dest="do_2d", action="store_true", default=None,
                        help="只/也计算 2D 指标（不指定 --2d --3d 时两者都算）")
    p_eval.add_argument("--3d", dest="do_3d", action="store_true", default=None,
                        help="只/也计算 3D 指标")
    p_eval.add_argument("--max-batches", type=int, default=0,
                        help="2D 评估最多用多少个 batch（0=全部）")
    p_eval.add_argument("--time", type=float, default=0.5, help="3D 评估的 time")
    p_eval.add_argument("--phase", type=float, default=0.0, help="3D 评估的 phase")
    p_eval.add_argument("--threshold", type=float, nargs="+", default=[0.0344],
                        help="3D 二值化阈值，可给多个")
    p_eval.add_argument("--tau", type=float, nargs="+", default=[1.0, 2.0],
                        help="NSD 容差（mm）")
    p_eval.add_argument("--json", default=None, help="把结果写到 json 文件")

    p_view = sub.add_parser("viewer", help="启动网页可视化")
    p_view.add_argument("--config", required=True)
    p_view.add_argument("--ckpt", required=True)
    p_view.add_argument("--host", default="0.0.0.0")
    p_view.add_argument("--port", type=int, default=8080)

    p_em = sub.add_parser("export-model",
                          help="导出 C++ 推理包（model.json + tensors.bin + golden）")
    p_em.add_argument("--config", required=True)
    p_em.add_argument("--ckpt", required=True)
    p_em.add_argument("--out-dir", default=None)
    p_em.add_argument("--time", type=float, default=0.5)
    p_em.add_argument("--phase", type=float, default=0.0)
    p_em.add_argument("--no-golden", action="store_true", help="不写 golden 对齐数据")
    p_em.add_argument("--verify", action="store_true", help="导出后自检（模拟 C++ 加载路径）")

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
        import numpy as np

        from .evaluate import evaluate_2d, evaluate_3d
        from .trainer import Trainer

        cfg.init_from = args.ckpt
        trainer = Trainer(cfg)

        # 未显式指定时两者都算
        do_2d = True if args.do_2d is None and args.do_3d is None else bool(args.do_2d)
        do_3d = True if args.do_2d is None and args.do_3d is None else bool(args.do_3d)

        res: dict[str, float] = {}
        if do_2d:
            res.update(evaluate_2d(trainer, max_batches=args.max_batches))
        if do_3d:
            meta = trainer.meta
            if meta.label_3d_info is None:
                print("[eval] 无 3D label，跳过 3D 指标", flush=True)
            else:
                vol = trainer.extract_volume(args.time, args.phase)
                spacing = np.abs(np.diag(meta.centering_affine)[:3])
                res.update(evaluate_3d(
                    vol, meta.label_3d_info.data, spacing,
                    threshold=args.threshold if len(args.threshold) > 1
                    else float(args.threshold[0]),
                    tau=args.tau))

        print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
        if args.json:
            from pathlib import Path
            Path(args.json).write_text(
                json.dumps(res, indent=2, ensure_ascii=False))
            print(f"[eval] saved -> {args.json}", flush=True)

    elif args.cmd == "viewer":
        from .trainer import Trainer
        from .viewer import ViewerConfig, XRayViewer
        cfg.init_from = args.ckpt
        trainer = Trainer(cfg)
        XRayViewer(trainer, ViewerConfig(host=args.host, port=args.port)).start()

    elif args.cmd == "export-model":
        from .export_model import export_model, verify_export
        from .trainer import Trainer

        cfg.init_from = args.ckpt
        trainer = Trainer(cfg)
        out_dir = args.out_dir or f"{cfg.out_dir}/cpp"
        paths = export_model(trainer, out_dir, with_golden=not args.no_golden,
                             time_s=args.time, phase=args.phase)
        print(json.dumps(paths, indent=2, ensure_ascii=False), flush=True)
        if args.verify:
            verify_export(out_dir)


if __name__ == "__main__":
    main()
