"""Train or evaluate CrossView3DMTL from a dataset recipe."""

import argparse
import json
import os
from pathlib import Path

from crossview3dmtl.config import BACKBONE_SIZES
from training.config import resolve_recipe


def main(evaluate=False):
    parser = argparse.ArgumentParser(
        description="Evaluate a checkpoint" if evaluate else "Train CrossView3DMTL"
    )
    parser.add_argument(
        "--config", required=True, type=Path, help="Training recipe in configs/"
    )
    parser.add_argument(
        "--data-root",
        required=True,
        type=Path,
        help="Parent of the dataset directories",
    )
    parser.add_argument("--output", required=True, type=Path, help="Output directory")
    parser.add_argument("--backbone", choices=BACKBONE_SIZES)
    parser.add_argument("--size", choices=["B", "L"])
    parser.add_argument(
        "--weights-root", type=Path, help="Directory of encoder initialization weights"
    )
    parser.add_argument("--workers", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.set_defaults(resume=None, initialize=None, checkpoint=None)
    if evaluate:
        parser.add_argument("--checkpoint", type=Path, required=True)
    else:
        source = parser.add_mutually_exclusive_group(required=True)
        source.add_argument("--resume", type=Path)
        source.add_argument("--initialize", type=Path)
        parser.add_argument("--gradient-accumulation", type=int, default=1)
        parser.add_argument("--save-every", type=int, dest="save_latest_ckpt_freq")
        parser.add_argument("--validate-every", type=int, dest="val_freq")
    args = parser.parse_args()
    settings = resolve_recipe(
        json.loads(args.config.read_text()), args.backbone, args.size
    )
    for key in (
        "workers",
        "batch_size",
        "gradient_accumulation",
        "save_latest_ckpt_freq",
        "val_freq",
    ):
        value = getattr(args, key, None)
        if value is not None:
            settings[key] = value
    if settings["workers"] < 0 or any(
        settings[k] < 1
        for k in (
            "batch_size",
            "save_latest_ckpt_freq",
            "val_freq",
            "gradient_accumulation",
        )
    ):
        parser.error(
            "Workers must be nonnegative and batch sizes and update intervals must be positive"
        )

    checkpoint = args.checkpoint or args.resume
    encoder = settings["pretrained_type"]
    needs_weights = encoder == "sak" or (encoder == "dinov3" and checkpoint is None)
    if needs_weights and args.weights_root is None:
        parser.error(f"--weights-root is required for {encoder} initialization")
    data = args.data_root.resolve()
    folders = {
        "NYU": "NYUDv2",
        "VIDEO": "nyudv2_torch_trunk",
        "PASCAL": "PASCALContext",
    }
    for name, folder in folders.items():
        os.environ[f"MTL_{name}_ROOT"] = str(data / folder)
    required = [
        data / folders["PASCAL" if settings["dataset"] == "pascal_context" else "NYU"]
    ]
    if not evaluate and settings["multi_view_3D_awareness"]:
        required.append(data / folders["VIDEO"])
    for path in required:
        if not path.is_dir():
            parser.error(f"Dataset directory not found: {path}")
    for path in (checkpoint, args.initialize):
        if path is not None and not path.is_file():
            parser.error(f"Checkpoint not found: {path}")

    output = args.output.resolve()
    first_rank = int(os.environ.get("RANK", 0)) == 0
    if first_rank and output.exists() and any(output.iterdir()) and not args.resume:
        parser.error("Choose a fresh output directory or resume the existing run")
    settings.update(
        weights_root=str(args.weights_root.resolve()) if needs_weights else None,
        checkpoint_dir=str(output),
        resume=str(checkpoint.resolve()) if checkpoint else None,
        initialize=str(args.initialize.resolve()) if args.initialize else None,
        eval=evaluate,
        launcher="pytorch" if int(os.environ.get("WORLD_SIZE", 1)) > 1 else "none",
    )
    import torch

    if not torch.cuda.is_available() and (
        not evaluate or settings["launcher"] == "pytorch"
    ):
        parser.error("Training and distributed execution require CUDA")
    output.mkdir(parents=True, exist_ok=True)
    if first_rank:
        (output / "resolved_config.json").write_text(
            json.dumps(settings, indent=2) + "\n"
        )
    from training.core.engine import main as run

    run(argparse.Namespace(**settings))
