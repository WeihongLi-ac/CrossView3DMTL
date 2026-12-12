"""Paths for the DINOv3 backbone."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BACKBONE_SIZES = {
    "dinov3": ("vitb", "vitl"),
    "sak": ("vitb", "vitl"),
    "radio": ("vitb", "vitl"),
    "vggt": ("vitl",),
    "da3": ("vitl",),
}


@dataclass(frozen=True)
class DinoV3Paths:
    repo: str
    vitb_weights: str | None
    vitl_weights: str | None


def _path_from_env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name, default)
    if value is None:
        return None
    return str(Path(value).expanduser())


def get_dinov3_paths(
    repo: str | None = None,
    vitb_weights: str | None = None,
    vitl_weights: str | None = None,
) -> DinoV3Paths:
    return DinoV3Paths(
        repo=str(
            Path(
                repo
                or _path_from_env(
                    "DINOV3_REPO", str(Path(__file__).resolve().parents[1] / "dinov3")
                )
            ).expanduser()
        ),
        vitb_weights=vitb_weights or _path_from_env("DINOV3_VITB_WEIGHTS"),
        vitl_weights=vitl_weights or _path_from_env("DINOV3_VITL_WEIGHTS"),
    )


def require_path(path: str | None, description: str) -> str:
    if not path:
        raise FileNotFoundError(f"{description} is not configured")
    resolved = Path(path).expanduser()
    if not resolved.exists():
        raise FileNotFoundError(f"{description} does not exist: {resolved}")
    return str(resolved)
