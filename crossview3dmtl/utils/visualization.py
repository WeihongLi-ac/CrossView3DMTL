from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().float().cpu().numpy()


def save_depth(path: str | Path, depth: torch.Tensor) -> None:
    path = Path(path)
    depth_np = tensor_to_numpy(depth)
    np.save(path.with_suffix(".npy"), depth_np)
    valid = np.isfinite(depth_np) & (depth_np > 0)
    if valid.any():
        lo, hi = np.percentile(depth_np[valid], [2, 98])
        scaled = np.clip((depth_np - lo) / max(hi - lo, 1e-6), 0, 1)
    else:
        scaled = np.zeros_like(depth_np)
    Image.fromarray((scaled * 255).astype(np.uint8)).save(path.with_suffix(".png"))


def save_segmentation(path: str | Path, logits: torch.Tensor) -> None:
    path = Path(path)
    labels = torch.argmax(logits, dim=0).detach().cpu().numpy().astype(np.uint8)
    Image.fromarray(labels).save(path.with_name(path.stem + "_labels.png"))
    palette = np.zeros((256, 3), dtype=np.uint8)
    for i in range(256):
        palette[i] = ((37 * i) % 255, (17 * i) % 255, (29 * i) % 255)
    Image.fromarray(palette[labels]).save(path)


def save_edge(path: str | Path, logits: torch.Tensor) -> None:
    edge = torch.sigmoid(logits).squeeze(0)
    edge_np = np.clip(tensor_to_numpy(edge), 0, 1)
    np.save(Path(path).with_suffix(".npy"), edge_np)
    Image.fromarray((edge_np * 255).astype(np.uint8)).save(path)


def save_normal(path: str | Path, normal: torch.Tensor) -> None:
    normal_np = tensor_to_numpy(F.normalize(normal, dim=0))
    np.save(Path(path).with_suffix(".npy"), normal_np)
    normal_img = np.clip((normal_np.transpose(1, 2, 0) + 1.0) * 0.5, 0, 1)
    Image.fromarray((normal_img * 255).astype(np.uint8)).save(path)


def save_predictions(prefix, predictions, content_box=None):
    """Export numeric predictions and visualizations outside metric code."""
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    for key, saver in [
        ("depth", save_depth),
        ("segmentation", save_segmentation),
        ("human_parts", save_segmentation),
        ("saliency", save_segmentation),
        ("edge", save_edge),
        ("normal", save_normal),
    ]:
        if key not in predictions:
            continue
        value = predictions[key]
        if content_box is not None:
            top, left, height, width = content_box
            value = value[..., top : top + height, left : left + width]
        saver(prefix.with_name(prefix.name + f"_{key}.png"), value)
