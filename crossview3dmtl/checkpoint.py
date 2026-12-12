from __future__ import annotations

import pickle
from pathlib import Path

import torch

PREFIX_MAP = {
    "pretrained": "feature_encoder",
    "backbone": "cvm.spatial_encoder",
    "transformer": "cvm.view_transformer",
    "cost_volume_upsampler": "cvm.cost_volume_upsampler",
    "mv_transformer_feature_upsampler": "cvm.feature_upsampler",
    "depth_head_mlp": "heads.depth",
    "segmentation_head_mlp": "heads.segmentation",
    "edge_head_mlp": "heads.edge",
    "normal_head_mlp": "heads.normal",
    "human_parts_head_mlp": "heads.human_parts",
    "saliency_head_mlp": "heads.saliency",
    "threeD_aware_depth_head_mlp": "heads.awareness_depth",
}


def map_state_prefixes(state, mapping):
    """Rename whole module prefixes without changing, dropping, or copying tensors."""
    result = {}
    for key, tensor in state.items():
        name = key
        for old, new in mapping.items():
            if key.startswith(old + "."):
                name = new + key[len(old) :]
                break
        if name in result:
            raise ValueError(f"Checkpoint key collision after renaming: {name}")
        result[name] = tensor
    return result


def checkpoint_key(key: str) -> str:
    key = key.removeprefix("module.")
    for prefix in (
        "encoder.depth_predictor.",
        "encoder.feature_upsampler.",
        "encoder.",
    ):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def torch_load(path: str | Path, map_location: str | torch.device = "cpu") -> dict:
    path = Path(path)
    try:
        return torch.load(path, map_location=map_location, weights_only=True, mmap=True)
    except pickle.UnpicklingError:
        # Only trusted training checkpoints may contain NumPy metadata.
        return torch.load(
            path, map_location=map_location, weights_only=False, mmap=True
        )
    except TypeError:
        return torch.load(path, map_location=map_location)


def extract_state_dict(checkpoint: dict) -> dict[str, torch.Tensor]:
    if "model" in checkpoint:
        state_dict = checkpoint["model"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint
    result = {}
    for key, value in state_dict.items():
        name = checkpoint_key(key)
        if name in result:
            raise ValueError(f"Checkpoint key collision after renaming: {name}")
        result[name] = value
    return map_state_prefixes(result, PREFIX_MAP)


def load_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str | Path,
    *,
    strict: bool = True,
    map_location: str | torch.device = "cpu",
) -> tuple[list[str], list[str]]:
    checkpoint = torch_load(checkpoint_path, map_location=map_location)
    state_dict = extract_state_dict(checkpoint)
    result = model.load_state_dict(state_dict, strict=strict)
    return list(result.missing_keys), list(result.unexpected_keys)
