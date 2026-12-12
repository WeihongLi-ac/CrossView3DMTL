"""RGB normalization and camera-file loading."""

from pathlib import Path

import numpy as np
from PIL import Image
import torch

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def read_image(path):
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(path)
    with Image.open(path) as image:
        return np.array(image.convert("RGB"), dtype=np.float32)


def resize_image(image, image_size):
    height, width = image_size
    pil = Image.fromarray(image.astype(np.uint8))
    return np.array(
        pil.resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32
    )


def heuristic_intrinsics(height, width):
    intrinsics = np.eye(3, dtype=np.float32)
    intrinsics[0, 0] = intrinsics[1, 1] = 0.5 * (height + width)
    intrinsics[0, 2] = 0.5 * width
    intrinsics[1, 2] = 0.5 * height
    return intrinsics


def read_camera(path, image_size):
    """Read a trusted .npy dict: T is camera-to-world, K is in pixels.

    The alternative intrinsic=[fx/W, fy/H, cx/W, cy/H] is normalized.
    JSON manifests with inline matrices avoid NumPy's pickle-based format.
    """
    camera = np.load(Path(path).expanduser(), allow_pickle=True)
    if isinstance(camera, np.ndarray) and camera.size == 1:
        camera = camera.item()
    if not isinstance(camera, dict):
        raise ValueError(f"Camera file must contain a dict: {path}")
    pose = np.asarray(camera["T"], dtype=np.float32)
    if "intrinsic" in camera:
        normalized = np.asarray(camera["intrinsic"], dtype=np.float32)
        if normalized.shape != (4,):
            raise ValueError(
                "Normalized intrinsic must contain [fx/W, fy/H, cx/W, cy/H]"
            )
        height, width = image_size
        intrinsics = np.eye(3, dtype=np.float32)
        intrinsics[0, 0], intrinsics[1, 1] = normalized[:2] * [width, height]
        intrinsics[0, 2], intrinsics[1, 2] = normalized[2:] * [width, height]
    elif "K" in camera:
        intrinsics = np.asarray(camera["K"], dtype=np.float32)
    else:
        raise ValueError(f"Camera file has no intrinsic or K: {path}")
    return pose, intrinsics


def normalized_tensor(image):
    image = (image / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(image).permute(2, 0, 1).float()
