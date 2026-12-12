"""Shared inference entry point for pair and multi-view models."""

from dataclasses import dataclass

import torch


@dataclass
class InferenceConfig:
    model_mode: str = "auto"
    min_depth: float = 0.0001
    max_depth: float = 10.0
    pred_inverse_depth: bool = False
    attn_type: str = "swin"
    attn_splits: int = 2
    number_of_frames: int = 2

    def __post_init__(self):
        if not 0 < self.min_depth < self.max_depth:
            raise ValueError("Depth bounds must satisfy 0 < min_depth < max_depth")


@torch.inference_mode()
def predict(model, sample, config=None):
    """Return per-view tensors, with the view dimension first and no batch dim."""
    config = config or InferenceConfig()
    device = next(model.parameters()).device
    if "images" in sample:
        images = sample["images"].unsqueeze(0).to(device)
        intrinsics = sample["intrinsics"].unsqueeze(0).to(device)
        cameras = dict(extrinsics=sample["extrinsics"].unsqueeze(0).to(device))
    else:
        images = torch.stack((sample["img_ref"], sample["img_tgt"]))[None].to(device)
        intrinsics = sample["intrinsics"][None, None].expand(1, 2, 3, 3).to(device)
        cameras = dict(relative_pose=sample["pose"].unsqueeze(0).to(device))
    raw = model(
        images,
        intrinsics,
        min_depth=config.min_depth,
        max_depth=config.max_depth,
        pred_inverse_depth=config.pred_inverse_depth,
        attn_splits=config.attn_splits,
        attn_type=config.attn_type,
        **cameras,
    )
    result = {key: value[0] for key, value in raw.items()}
    for name, value in result.items():
        if not torch.isfinite(value).all():
            raise ValueError(f"Non-finite {name} prediction")
    return result
