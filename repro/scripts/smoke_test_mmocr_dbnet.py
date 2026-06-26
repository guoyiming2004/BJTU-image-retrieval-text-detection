#!/usr/bin/env python3
"""Smoke test for the local MMOCR/DBNet environment."""

from __future__ import annotations

import argparse
from pathlib import Path

from mmengine.config import Config
from mmengine.runner import Runner
from mmocr.utils import register_all_modules


# ==============================
# Environment Checks
# ==============================


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[2]
    default_config = project_root / "repro" / "configs" / "mmocr" / "dbnet_resnet18_jiaoda.py"
    default_work_dir = project_root / "repro" / "artifacts" / "mmocr_smoke"

    parser = argparse.ArgumentParser(
        description="Build MMOCR DBNet config and run one test_step on CPU."
    )
    parser.add_argument("--config", type=Path, default=default_config)
    parser.add_argument("--work-dir", type=Path, default=default_work_dir)
    parser.add_argument("--batch-size", type=int, default=1)
    return parser.parse_args()


# ==============================
# Runner Construction
# ==============================


def build_runner(config_path: Path, work_dir: Path, batch_size: int) -> Runner:
    cfg = Config.fromfile(str(config_path))
    register_all_modules()

    cfg.work_dir = str(work_dir)
    cfg.train_dataloader.batch_size = batch_size
    cfg.val_dataloader.batch_size = 1
    cfg.test_dataloader.batch_size = 1
    cfg.train_dataloader.num_workers = 0
    cfg.val_dataloader.num_workers = 0
    cfg.test_dataloader.num_workers = 0
    cfg.train_dataloader.persistent_workers = False
    cfg.val_dataloader.persistent_workers = False
    cfg.test_dataloader.persistent_workers = False

    return Runner.from_cfg(cfg)


# ==============================
# Forward Smoke Test
# ==============================


def main() -> None:
    args = parse_args()
    runner = build_runner(args.config.resolve(), args.work_dir.resolve(), args.batch_size)

    batch = next(iter(runner.test_dataloader))
    predictions = runner.model.test_step(batch)

    print("smoke_test_ok")
    print(f"config={args.config.resolve()}")
    print(f"work_dir={args.work_dir.resolve()}")
    print(f"num_predictions={len(predictions)}")


if __name__ == "__main__":
    main()
