from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

from ..config import get_dinov3_paths, require_path

OPTIONAL_ROOT = Path(__file__).resolve().parents[2] / "optional"


def load_dinov3_backbone(repo_dir: str, model_name: str, weights: str | None = None):
    repo_path = Path(repo_dir).expanduser().resolve()
    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))

    from dinov3.hub import backbones

    try:
        loader = getattr(backbones, model_name)
    except AttributeError as exc:
        raise ValueError(f"Unknown DINOv3 backbone: {model_name}") from exc
    if weights is None:
        return loader(pretrained=False)
    weights_path = Path(weights).expanduser()
    if weights_path.is_file():
        model = loader(pretrained=False)
        state_dict = torch.load(
            weights_path, map_location="cpu", weights_only=True, mmap=True
        )
        if isinstance(state_dict, dict) and "model" in state_dict:
            state_dict = state_dict["model"]
        model.load_state_dict(state_dict, strict=True)
        return model
    return loader(weights=str(weights_path))


def load_feature_encoder(config, tasks):
    large = config.vit_type == "vitl"
    if config.pretrained_type == "dinov3":
        paths = get_dinov3_paths(
            config.dinov3_repo, config.dinov3_vitb_weights, config.dinov3_vitl_weights
        )
        weights = paths.vitl_weights if large else paths.vitb_weights
        return load_dinov3_backbone(
            require_path(paths.repo, "DINOv3 repository"),
            f"dinov3_{config.vit_type}16",
            require_path(weights, "DINOv3 weights") if weights else None,
        )
    if config.pretrained_type == "radio":
        version = "radio_v2.5-l" if large else "radio_v2.5-b"
        encoder = torch.hub.load(
            str(OPTIONAL_ROOT / "radio_hub"), "radio_model", source="local", version=version
        )
        encoder.input_conditioner = nn.Identity()
        return encoder
    if config.pretrained_type == "sak":
        from optional.sak.models.mt_distiller import MTMT_Distiller
        from optional.sak.train_utils import update_weights

        weights = config.sak_large_weights if large else config.sak_base_weights
        teachers = {
            "dinov2": {"backbone_type": "dinov2_large"},
            "clip": {"backbone_type": "timmclip_large"},
            "sam": {"backbone_type": "sam_large"},
        }
        student = {
            "backbone": {
                "backbone_type": "sak",
                "vit_name": "vit_large" if large else "vit_base",
                "down_ratio": 4, "aligner": not large, "freeze_vit": False,
            }
        }
        dataset = {"nyudv2": "nyud", "pascal_context": "pascalcontext"}[config.dataset_name]
        encoder = MTMT_Distiller(
            config.image_size, teachers, student, task_out=True, dataname=dataset, tasks=tasks
        )
        encoder = nn.SyncBatchNorm.convert_sync_batchnorm(encoder)
        if weights is not None:
            state = torch.load(require_path(weights, "SAK student weights"), map_location="cpu", weights_only=True)
            update_weights(encoder.student, state.get("model", state))
        return encoder

    # The bundled VGGT and DA3 packages use absolute imports internally.
    if str(OPTIONAL_ROOT) not in sys.path:
        sys.path.insert(0, str(OPTIONAL_ROOT))
    if config.pretrained_type == "vggt":
        from vggt.models.vggt import VGGT

        return VGGT.from_pretrained(
            "facebook/VGGT-1B", revision="860abec7937da0a4c03c41d3c269c366e82abdf9"
        ).aggregator

    from huggingface_hub import PyTorchModelHubMixin
    from depth_anything_3.cfg import create_object, load_config
    from depth_anything_3.registry import MODEL_REGISTRY

    class DA3Encoder(nn.Module, PyTorchModelHubMixin):
        def __init__(self, model_name="da3-large", **kwargs):
            super().__init__()
            self.model = create_object(load_config(MODEL_REGISTRY[model_name]))
            self.model.eval()

    return DA3Encoder.from_pretrained(
        "depth-anything/DA3METRIC-LARGE", revision="4010e39f3634a45bc60553321fb49fb760bd594e"
    ).model.backbone
