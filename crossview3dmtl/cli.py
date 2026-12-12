"""Model and preprocessing options for inference."""

import json
from dataclasses import fields
from pathlib import Path

import torch

from .build import ModelConfig, model_config_from_recipe
from .inference import InferenceConfig
from .checkpoint import torch_load

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = REPO_ROOT / "assets/nyudv2_video_dinov3_vitl.pth"


def add_model_arguments(parser):
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, type=Path)
    parser.add_argument(
        "--config", type=Path, help="Training recipe or inference configuration"
    )
    parser.add_argument(
        "--model-mode",
        choices=["auto", "pair", "multiview"],
        help=(
            "Input views per sample: pair requires 2, auto and multiview accept 2 to 4. "
            "Use the view count selected for your checkpoint."
        ),
    )
    parser.add_argument("--image-size", nargs=2, type=int, metavar=("H", "W"))
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--threads", default=8, type=int)
    parser.add_argument("--dinov3-repo")
    parser.add_argument("--dinov3-vitb-weights")
    parser.add_argument("--dinov3-vitl-weights")
    parser.add_argument("--min-depth", type=float)
    parser.add_argument("--max-depth", type=float)
    parser.add_argument("--pred-inverse-depth", action="store_true", default=None)


def load_configs(args):
    if args.threads <= 0:
        raise ValueError("--threads must be positive")
    settings = None
    if args.config:
        content = json.loads(args.config.read_text())
        settings = content.get("training")
        if settings is None:
            config = ModelConfig(**content["model"])
            inference = InferenceConfig(**content.get("inference", {}))
        else:
            from training.config import resolve_recipe

            settings = resolve_recipe(content)
            config = model_config_from_recipe(settings)
    else:
        checkpoint = torch_load(args.checkpoint) if args.checkpoint.is_file() else {}
        settings = checkpoint.get("config")
        if (
            isinstance(settings, dict)
            and "dataset" in settings
            and "model_config" not in checkpoint
        ):
            config = model_config_from_recipe(settings)
        else:
            settings = None
            config = ModelConfig(**checkpoint.get("model_config", {}))
            inference = InferenceConfig(**checkpoint.get("inference_config", {}))
    if settings is not None:
        inference = InferenceConfig(
            number_of_frames=settings.get("number_of_frames", 2),
            min_depth=settings.get("min_depth", 0.0001),
            max_depth=settings.get("max_depth", 10.0),
            pred_inverse_depth=settings.get("pred_inverse_depth", False),
            attn_type=settings.get("attn_type", "swin"),
            attn_splits=settings.get("attn_splits_list", [2])[0],
        )
    for field in fields(config):
        name = field.name
        if hasattr(args, name) and getattr(args, name) is not None:
            setattr(config, name, getattr(args, name))
    if args.image_size is not None:
        config.image_size = tuple(args.image_size)
    for name in ["min_depth", "max_depth", "pred_inverse_depth"]:
        if getattr(args, name) is not None:
            setattr(inference, name, getattr(args, name))
    inference.model_mode = config.model_mode
    inference.__post_init__()
    divisor = 112 if config.pretrained_type in ("vggt", "da3") else 32
    if any(x <= 0 or x % divisor for x in config.image_size):
        raise ValueError(f"Image dimensions must be positive multiples of {divisor}")
    return config, inference
