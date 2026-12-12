from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch


@dataclass
class ModelConfig:
    model_mode: str = "auto"
    dataset_name: str = "nyudv2"
    image_size: tuple[int, int] = (448, 576)
    num_scales: int = 1
    feature_channels: int = 128
    upsample_factor: int = 4
    lowest_feature_resolution: int = 8
    num_head: int = 1
    ffn_dim_expansion: int = 4
    num_transformer_layers: int = 6
    num_depth_candidates: int = 128
    vit_type: str = "vitl"
    pretrained_type: str = "dinov3"
    mtl_depth: bool = True
    mtl_segmentation: bool = True
    segmentation_class: int = 40
    mtl_edge: bool = True
    mtl_normal: bool = True
    mtl_human_parts: bool = False
    mtl_saliency: bool = False
    threeD_aware_branch: bool = True
    use_sak_distill_loss: bool = False
    dinov3_repo: str | None = None
    dinov3_vitb_weights: str | None = None
    dinov3_vitl_weights: str | None = None
    sak_base_weights: str | None = None
    sak_large_weights: str | None = None


def tuple_hw(value: Sequence[int] | None, default: tuple[int, int]) -> tuple[int, int]:
    if value is None:
        return default
    if len(value) != 2:
        raise ValueError(f"Expected [height, width], got {value}")
    return int(value[0]), int(value[1])


def model_config_from_recipe(settings, weights_root=None, *, dinov3_repo=None):
    """Build the network described by a NYUDv2 or Pascal training recipe."""
    config = ModelConfig(
        dataset_name=settings["dataset"],
        image_size=tuple_hw(settings.get("image_size"), (448, 576)),
        num_scales=int(settings.get("num_scales", 1)),
        feature_channels=int(settings.get("feature_channels", 128)),
        upsample_factor=int(settings.get("upsample_factor", 4)),
        lowest_feature_resolution=int(settings.get("lowest_feature_resolution", 8)),
        num_head=int(settings.get("num_head", 1)),
        ffn_dim_expansion=int(settings.get("ffn_dim_expansion", 4)),
        num_transformer_layers=int(settings.get("num_transformer_layers", 6)),
        num_depth_candidates=int(settings.get("num_depth_candidates", 128)),
        vit_type=settings.get("vit_type", "vitl"),
        pretrained_type=settings.get("pretrained_type", "dinov3"),
        mtl_depth=settings["dataset"] == "nyudv2",
        mtl_segmentation=True,
        segmentation_class=int(settings.get("mtl_segmentation_class_num", 40)),
        mtl_edge=bool(settings.get("mtl_edge", False)),
        mtl_normal=bool(settings.get("mtl_surface_normal", False)),
        mtl_human_parts=bool(settings.get("mtl_human_parts", False)),
        mtl_saliency=bool(settings.get("mtl_saliency", False)),
        threeD_aware_branch=bool(settings.get("threeD_aware_branch", False)),
        use_sak_distill_loss=bool(settings.get("use_sak_distill_loss", False)),
        dinov3_repo=dinov3_repo,
    )
    if weights_root is not None:
        root = Path(weights_root)
        config.dinov3_vitb_weights = str(
            root / "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
        )
        config.dinov3_vitl_weights = str(
            root / "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
        )
        config.sak_base_weights = str(root / "LB_s1.pth")
        config.sak_large_weights = str(root / "LL_s1.pth")
    return config


def build_model(
    config: ModelConfig, device: torch.device | str = "cpu", mono_encoder=None
) -> torch.nn.Module:
    from .models.three_d_aware_mtl import ThreeDAwareMTL

    if config.model_mode not in ("auto", "pair", "multiview"):
        raise ValueError(f"Unknown model_mode: {config.model_mode}")
    return ThreeDAwareMTL(config, feature_encoder=mono_encoder).to(device)
