"""Calibrated 2-4 view inputs and single-image inference."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .image_io import (
    read_image,
    read_camera,
    heuristic_intrinsics,
    resize_image,
    normalized_tensor,
)


def read_manifest(path):
    path = Path(path).expanduser().resolve()
    content = json.loads(path.read_text())
    entries = content.get("samples") if isinstance(content, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError("Manifest must be an object with a nonempty samples list")
    for index, item in enumerate(entries):
        views = item.get("views") if isinstance(item, dict) else None
        if not isinstance(views, list) or not views:
            raise ValueError(
                f"samples[{index}] must be an object with a nonempty views list"
            )
        for view_index, view in enumerate(views):
            image = view.get("image") if isinstance(view, dict) else None
            if not isinstance(image, str) or not image:
                raise ValueError(
                    f"samples[{index}].views[{view_index}] requires an image path"
                )
            for key in ("image", "camera"):
                if view.get(key):
                    view[key] = str(path.parent / Path(view[key]).expanduser())
    return entries


def validate_camera(intrinsics, extrinsics):
    if intrinsics.shape != (3, 3) or extrinsics.shape != (4, 4):
        raise ValueError("Expected K [3,3] and camera-to-world [4,4]")
    if not np.isfinite(intrinsics).all() or not np.isfinite(extrinsics).all():
        raise ValueError("Camera matrices must be finite")
    if intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0:
        raise ValueError("Focal lengths must be positive")
    if not np.allclose(intrinsics[2], [0, 0, 1], atol=1e-6) or not np.allclose(
        extrinsics[3], [0, 0, 0, 1], atol=1e-6
    ):
        raise ValueError("Invalid homogeneous camera matrix")
    if abs(np.linalg.det(extrinsics[:3, :3])) < 1e-6:
        raise ValueError("Camera-to-world matrix is singular")


class InferenceDataset(Dataset):
    def __init__(
        self,
        samples,
        model_mode="auto",
        image_size=(448, 576),
        crop_pixels=0,
        preprocessing="resize",
        single_view_count=2,
    ):
        self.samples = samples
        self.model_mode = model_mode
        self.image_size = tuple(image_size)
        self.crop_pixels = int(crop_pixels)
        self.preprocessing = preprocessing
        if single_view_count not in (2, 3, 4):
            raise ValueError("Single images require 2, 3 or 4 model views")
        self.single_view_count = single_view_count
        if self.crop_pixels < 0:
            raise ValueError("Crop pixels must be nonnegative")
        if len(self.image_size) != 2 or min(self.image_size) <= 0:
            raise ValueError("Image size must contain a positive height and width")
        if preprocessing not in ["resize", "pad"]:
            raise ValueError("Preprocessing must be resize or pad")
        if model_mode not in ["auto", "pair", "multiview"]:
            raise ValueError("Input mode must be auto, pair, or multiview")
        if not samples:
            raise ValueError("No inference samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        item = self.samples[index]
        views = item["views"]
        single = bool(item.get("single_view", False))
        if single:
            if not 1 <= len(views) <= 2:
                raise ValueError("Single-image inference expects one image")
            views = [views[0]] * self.single_view_count
        if not 2 <= len(views) <= 4 or (self.model_mode == "pair" and len(views) != 2):
            raise ValueError(
                "Pair mode expects 2 views; multiview mode expects 2-4 views"
            )
        images, ks, ts, boxes = [], [], [], []
        for view in views:
            image = read_image(view["image"])
            height, width = image.shape[:2]
            if single:
                k = heuristic_intrinsics(height, width)
                t = np.eye(4, dtype=np.float32)
            elif "intrinsics" in view and "camera_to_world" in view:
                k = np.array(view["intrinsics"], dtype=np.float32)
                t = np.array(view["camera_to_world"], dtype=np.float32)
            elif view.get("camera"):
                t, k = read_camera(view["camera"], (height, width))
            else:
                raise ValueError(
                    "Each view requires camera or intrinsics + camera_to_world"
                )
            validate_camera(k, t)
            image, k, box = self._prepare(image, k)
            images.append(image)
            ks.append(torch.from_numpy(k))
            ts.append(torch.from_numpy(t))
            boxes.append(box)
        intrinsics, extrinsics = torch.stack(ks), torch.stack(ts)
        # The warper uses one K for both projection and unprojection.
        if not torch.allclose(
            intrinsics, intrinsics[0].expand_as(intrinsics), atol=1e-4, rtol=1e-5
        ):
            raise ValueError("CvM requires equal intrinsics after preprocessing")
        result = dict(
            scene=str(item.get("scene", Path(views[0]["image"]).stem)),
            content_boxes=boxes,
            single_view=single,
        )
        if self.model_mode == "pair":
            result.update(
                img_ref=images[0],
                img_tgt=images[1],
                intrinsics=ks[0],
                pose=torch.linalg.inv(extrinsics[1]) @ extrinsics[0],
            )
        else:
            result.update(
                images=torch.stack(images), intrinsics=intrinsics, extrinsics=extrinsics
            )
        return result

    def _prepare(self, image, intrinsics):
        k = intrinsics.copy()
        c = self.crop_pixels
        h, w = image.shape[:2]
        if 2 * c >= min(h, w):
            raise ValueError("Crop removes the entire image")
        image = image[c : h - c, c : w - c]
        k[0, 2] -= c
        k[1, 2] -= c
        h, w = image.shape[:2]
        th, tw = self.image_size
        if self.preprocessing == "resize":
            if (h, w) != (th, tw):
                image = resize_image(image, self.image_size)
                k[0] *= tw / w
                k[1] *= th / h
            return normalized_tensor(image), k, (0, 0, th, tw)
        if h > th or w > tw:
            raise ValueError("Pad canvas must contain the cropped image")
        top, left = (th - h) // 2, (tw - w) // 2
        tensor = torch.zeros(3, th, tw)
        tensor[:, top : top + h, left : left + w] = normalized_tensor(image)
        k[0, 2] += left
        k[1, 2] += top
        return tensor, k, (top, left, h, w)
