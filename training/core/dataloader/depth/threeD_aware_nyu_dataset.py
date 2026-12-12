from __future__ import annotations
import numpy as np
from PIL import Image
from pathlib import Path
import torch
from einops import rearrange, repeat
from io import BytesIO
from torch import Tensor
from torchvision import transforms as tf

from collections import OrderedDict
import random
import math
from ...constants import PATH_TO_MTL_DATA, PATH_TO_VIDEO_DATA

from training.paired_views import video_view_keys
from .datasets import NYUDv2Dataset


class NYUVideoDataset(NYUDv2Dataset):
    """Combine a labeled NYU image with a calibrated RGB-D video sequence."""

    def __init__(
        self,
        data_dir=PATH_TO_MTL_DATA,
        mode="test",
        transforms=None,
        return_filename=False,
        multi_view_datadir=PATH_TO_VIDEO_DATA,
        translation_min=0.1,
        translation_max=0.7,
        rotation_min=0.0,
        rotation_max=5.0,
        mono_and_binocular=False,
        number_of_frames=2,
    ):
        super().__init__(data_dir, mode, transforms, return_filename)
        self.translation_min = translation_min
        self.translation_max = translation_max
        self.rotation_min = rotation_min
        self.rotation_max = rotation_max
        self.mono_and_binocular = mono_and_binocular
        self.number_of_frames = number_of_frames
        self.to_tensor = tf.ToTensor()
        root = Path(multi_view_datadir) / self.mode
        self.chunks = sorted(root.rglob("*.torch"))
        if not self.chunks:
            raise ValueError(f"No torch chunks found in {root}")
        self._chunk_cache = OrderedDict()

    def __getitem__(self, i):
        sample = self._labeled_sample(i)
        chunk_index = i % len(self.chunks)
        chunk_path = self.chunks[chunk_index]
        chunk = self._load_chunk_cached(chunk_path)
        if not isinstance(chunk, list) or not chunk:
            raise ValueError(f"Empty or invalid chunk at {chunk_path}")
        example_index = random.randint(0, len(chunk) - 1)
        example = chunk[example_index]
        scene_name = example["key"]
        extrinsics, intrinsics = self.convert_poses(example["cameras"])
        if len(extrinsics) < 2:
            raise ValueError(
                f"Not enough views in example {example_index} of chunk {chunk_path}"
            )
        num_views = extrinsics.shape[0]
        ref_idx = random.randint(0, num_views - 1)
        indices = [ref_idx]
        if not (self.mono_and_binocular and random.random() < 0.5):
            ref_extr = extrinsics[ref_idx]
            t_ref = ref_extr[:3, 3]
            R_ref = ref_extr[:3, :3]
            valid_candidates = []
            for view_idx in range(num_views):
                if view_idx == ref_idx:
                    continue
                tgt_extr = extrinsics[view_idx]
                t_tgt = tgt_extr[:3, 3]
                translation_diff = torch.norm(t_tgt - t_ref).item()
                R_tgt = tgt_extr[:3, :3]
                relative_R = R_tgt @ R_ref.transpose(0, 1)
                trace_val = relative_R.trace().item()
                cos_theta = max(min((trace_val - 1) / 2, 1.0), -1.0)
                rotation_diff = math.acos(cos_theta)
                if (
                    self.translation_min <= translation_diff <= self.translation_max
                    and self.rotation_min <= rotation_diff <= self.rotation_max
                ):
                    valid_candidates.append(view_idx)
            if self.number_of_frames == 2 and valid_candidates:
                indices.append(random.choice(valid_candidates))
            else:
                count = min(self.number_of_frames - 1, len(valid_candidates))
                indices.extend(random.sample(valid_candidates, count))
        # Use the reference for missing neighbors, as in pair sampling.
        indices.extend([ref_idx] * (self.number_of_frames - len(indices)))
        images = self.convert_images([example["images"][idx] for idx in indices])
        depth_frames = example.get("depths", [])
        for view, (idx, image) in enumerate(zip(indices, images)):
            image_key, depth_key, valid_key = video_view_keys(view)
            rgb = image.permute(1, 2, 0).numpy().astype(np.float32) * 255
            if idx < len(depth_frames):
                depth = (
                    self.convert_images([depth_frames[idx]])[0]
                    .squeeze(0)
                    .numpy()
                    .astype(np.float32)
                )
            else:
                depth = np.zeros(rgb.shape[:2], dtype=np.float32)
            sample[image_key] = rgb
            sample[depth_key] = depth
            sample[valid_key] = (depth > 0).astype(np.float32)
        height, width = images[0].shape[-2:]
        k = intrinsics[ref_idx].numpy().copy()
        k[0] *= width
        k[1] *= height
        cameras = extrinsics[indices].numpy()
        sample.update(
            mv_scene=scene_name,
            mv_index_ref=ref_idx,
            mv_index_tgt=indices[1],
            mv_intrinsics=k,
            mv_extrinsics=cameras,
            mv_pose=np.linalg.inv(cameras[1]) @ cameras[0],
        )
        if self.transforms is not None:
            sample = self.transforms(sample)
        if self.return_filename:
            return (f"ref_{scene_name}", f"tgt_{scene_name}", sample)
        return sample

    def _load_chunk_cached(self, path):
        cache = self._chunk_cache
        if path in cache:
            cache.move_to_end(path)
            return cache[path]
        chunk = torch.load(path, map_location="cpu")
        cache[path] = chunk
        if len(cache) > 2:
            cache.popitem(last=False)
        return chunk

    def convert_poses(self, poses):
        """Convert poses from chunk format to extrinsics and intrinsics matrices."""
        b, _ = poses.shape
        intrinsics = torch.eye(3, dtype=torch.float32)
        intrinsics = repeat(intrinsics, "h w -> b h w", b=b).clone()
        fx, fy, cx, cy = poses[:, :4].T
        intrinsics[:, 0, 0] = fx
        intrinsics[:, 1, 1] = fy
        intrinsics[:, 0, 2] = cx
        intrinsics[:, 1, 2] = cy
        w2c = repeat(torch.eye(4, dtype=torch.float32), "h w -> b h w", b=b).clone()
        w2c[:, :3] = rearrange(poses[:, 6:], "b (h w) -> b h w", h=3, w=4)
        return (w2c.inverse(), intrinsics)

    def convert_images(self, images: list[Tensor]) -> list[Tensor]:
        """
        Transfer binary image tensors to real image tensors
        """
        torch_images = []
        for image in images:
            image = Image.open(BytesIO(image.numpy().tobytes()))
            torch_images.append(self.to_tensor(image))
        return torch_images
