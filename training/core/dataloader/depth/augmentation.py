import torch
import numpy as np
import cv2
import random


class Compose(object):
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, sample):
        for t in self.transforms:
            sample = t(sample)
        return sample


class ToTensor(object):
    """Convert numpy array to torch tensor"""

    def __call__(self, sample):
        for key, value in sample.items():
            if isinstance(value, np.ndarray):
                sample[key] = torch.from_numpy(value)
            elif isinstance(value, list):
                sample[key] = [torch.from_numpy(v) for v in value]
        for key in sample:
            if "img" in key:
                sample[key] = sample[key].permute(2, 0, 1)
        return sample


class Normalize(object):
    """Normalize image, with type tensor"""

    def __init__(self, mean, std):
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, 3)

    def normalize_img(self, img):
        assert img.dtype == np.float32
        scaled = img.copy() / 255.0
        scaled -= self.mean
        scaled /= self.std
        return scaled

    def __call__(self, sample):
        for key in sample.keys():
            if "img" in key:
                if isinstance(sample[key], list):
                    for index in range(len(sample[key])):
                        sample[key][index] = self.normalize_img(sample[key][index])
                else:
                    sample[key] = self.normalize_img(sample[key])
        return sample


class RandomCrop(object):
    def __init__(self, crop_size, cat_max_ratio=1, repeat_times=10):
        self.crop_size = crop_size
        self.cat_max_ratio = cat_max_ratio
        self.repeat_times = repeat_times

    def get_random_crop_loc(self, uncropped):
        """Gets a random crop location.
        Args:
            key: Key indicating the uncropped input origin
            uncropped: Image or target to be cropped.
        Returns:
            Cropping region.
        """
        uncropped_shape = np.shape(uncropped)
        img_height = uncropped_shape[0]
        img_width = uncropped_shape[1]
        crop_height = self.crop_size[0]
        crop_width = self.crop_size[1]
        if img_height == crop_height and img_width == crop_width:
            return None
        max_offset_height = max(img_height - crop_height, 0)
        max_offset_width = max(img_width - crop_width, 0)
        offset_height = random.randint(0, max_offset_height)
        offset_width = random.randint(0, max_offset_width)
        crop_loc = [
            offset_height,
            offset_height + crop_height,
            offset_width,
            offset_width + crop_width,
        ]
        return crop_loc

    def random_crop(self, uncropped, crop_loc):
        if crop_loc is None:
            return uncropped
        if len(uncropped.shape) > 2:
            cropped = uncropped[crop_loc[0] : crop_loc[1], crop_loc[2] : crop_loc[3], :]
        else:
            cropped = uncropped[crop_loc[0] : crop_loc[1], crop_loc[2] : crop_loc[3]]
        return cropped

    def __call__(self, sample):
        out_intrinsics = sample["intrinsics"].copy()
        crop_h, crop_w = self.crop_size
        crop_location = self.get_random_crop_loc(sample["img_ref"])
        if "segmentation" in sample and self.cat_max_ratio < 1.0:
            for _ in range(self.repeat_times):
                seg_tmp = self.random_crop(sample["segmentation"], crop_location)
                labels, cnt = np.unique(seg_tmp, return_counts=True)
                cnt = cnt[labels != 255]
                if len(cnt) > 1 and np.max(cnt) / np.sum(cnt) < self.cat_max_ratio:
                    break
                crop_location = self.get_random_crop_loc(sample["img_ref"])
        if crop_location is not None:
            offset_y, offset_y2, offset_x, offset_x2 = crop_location
        else:
            offset_y, offset_x = (0.0, 0.0)
        crop_keys = [
            "img_ref",
            "img_tgt",
            "depth",
            "valid_depth",
            "segmentation",
            "valid_segmentation",
            "edge",
            "valid_edge",
            "surface_normal",
            "valid_surface_normal",
            "sal",
            "human_parts",
        ]
        for key in crop_keys:
            if key in sample.keys():
                sample[key] = self.random_crop(sample[key], crop_location)
        out_intrinsics[0, 2] -= offset_x
        out_intrinsics[1, 2] -= offset_y
        sample["intrinsics"] = out_intrinsics
        if "mv_scene" in sample:
            mv_crop_location = self.get_random_crop_loc(sample["mv_img_ref"])
            if mv_crop_location is not None:
                offset_y, offset_y2, offset_x, offset_x2 = mv_crop_location
            else:
                offset_y, offset_x = (0.0, 0.0)
            for key in sample:
                if key.startswith(("mv_img_", "mv_depth", "mv_valid")):
                    sample[key] = self.random_crop(sample[key], mv_crop_location)
            mv_intrinsics = sample["mv_intrinsics"].copy()
            mv_intrinsics[0, 2] -= offset_x
            mv_intrinsics[1, 2] -= offset_y
            sample["mv_intrinsics"] = mv_intrinsics
        return sample


class PhotoMetricDistortion:
    """Apply photometric distortion to image sequentially, every transformation
    is applied with a probability of 0.5. The position of random contrast is in
    second or second to last.
    1. random brightness
    2. random contrast (mode 0)
    3. convert color from BGR to HSV
    4. random saturation
    5. random hue
    6. convert color from HSV to BGR
    7. random contrast (mode 1)
    8. randomly swap channels
    Args:
        brightness_delta (int): delta of brightness.
        contrast_range (tuple): range of contrast.
        saturation_range (tuple): range of saturation.
        hue_delta (int): delta of hue.
    """

    def __init__(
        self,
        brightness_delta=32,
        contrast_range=(0.5, 1.5),
        saturation_range=(0.5, 1.5),
        hue_delta=18,
        number_of_frames=2,
    ):
        self.brightness_delta = brightness_delta
        self.contrast_lower, self.contrast_upper = contrast_range
        self.saturation_lower, self.saturation_upper = saturation_range
        self.hue_delta = hue_delta
        self.number_of_frames = number_of_frames

    def convert(self, img, alpha=1, beta=0):
        """Multiple with alpha and add beat with clip."""
        img = img.astype(np.float32) * alpha + beta
        img = np.clip(img, 0, 255)
        return img.astype(np.uint8)

    def brightness(self, img):
        """Brightness distortion."""
        if random.random() < 0.5:
            return self.convert(
                img, beta=random.uniform(-self.brightness_delta, self.brightness_delta)
            )
        return img

    def contrast(self, img):
        """Contrast distortion."""
        if random.random() < 0.5:
            return self.convert(
                img, alpha=random.uniform(self.contrast_lower, self.contrast_upper)
            )
        return img

    def saturation(self, img):
        """Saturation distortion."""
        if random.random() < 0.5:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            img[:, :, 1] = self.convert(
                img[:, :, 1],
                alpha=random.uniform(self.saturation_lower, self.saturation_upper),
            )
            img = cv2.cvtColor(img, cv2.COLOR_HSV2RGB)
        return img

    def hue(self, img):
        """Hue distortion."""
        if random.random() < 0.5:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            img[:, :, 0] = (
                img[:, :, 0].astype(int)
                + random.randint(-self.hue_delta, self.hue_delta - 1)
            ) % 180
            img = cv2.cvtColor(img, cv2.COLOR_HSV2RGB)
        return img

    def __call__(self, sample):
        """Call function to perform photometric distortion on images.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Result dict with images distorted.
        """
        # Apply independent color jitter to each copy of the labeled image.
        for view in range(2, self.number_of_frames):
            sample[f"img_view_{view}"] = sample["img_ref"]
        for key in sample.keys():
            if "img" in key:
                img = sample[key]
                img = img.astype(np.uint8)
                img = self.brightness(img)
                f_mode = random.random() < 0.5
                if f_mode:
                    img = self.contrast(img)
                img = self.saturation(img)
                img = self.hue(img)
                if not f_mode:
                    img = self.contrast(img)
                sample[key] = img.astype(np.float32)
        return sample

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f"(brightness_delta={self.brightness_delta}, contrast_range=({self.contrast_lower}, {self.contrast_upper}), saturation_range=({self.saturation_lower}, {self.saturation_upper}), hue_delta={self.hue_delta})"
        return repr_str


class RandomScalingMTL(object):
    """
    Uniform random isotropic scaling for MTL samples.

    Parameters
    ----------
    scale_factors : tuple(float, float) or list[float]
        - If discrete=False: (min, max) for uniform sampling.
        - If discrete=True : a list of candidate scales to pick from.
    discrete : bool
        Use a discrete set of scales instead of a range.
    p : float
        Probability to apply scaling; otherwise returns the sample unchanged.
    adjust_intrinsics : bool
        If True, scales intrinsics K rows 0 and 1 by the same factor.
    rescale_depth_values : bool
        If True, divides depth by the scale. Use this only if NOT adjusting intrinsics.
        For your existing pipeline, set adjust_intrinsics=True and rescale_depth_values=False.
    """

    def __init__(
        self,
        scale_factors=(0.5, 2.0),
        discrete=False,
        p=1.0,
        adjust_intrinsics=True,
        rescale_depth_values=False,
    ):
        self.scale_factors = scale_factors
        self.discrete = discrete
        self.p = float(p)
        self.adjust_intrinsics = bool(adjust_intrinsics)
        self.rescale_depth_values = bool(rescale_depth_values)
        self.interp = {
            "image": cv2.INTER_LINEAR,
            "depth": cv2.INTER_NEAREST,
            "normal": cv2.INTER_NEAREST,
            "seg": cv2.INTER_NEAREST,
            "edge": cv2.INTER_NEAREST,
            "sal": cv2.INTER_NEAREST,
            "human_parts": cv2.INTER_NEAREST,
            "mask_lin": cv2.INTER_NEAREST,
        }
        self.valid_thresh = 0.99

    def _get_scale(self):
        if self.discrete:
            assert (
                isinstance(self.scale_factors, (list, tuple))
                and len(self.scale_factors) > 0
            )
            return np.random.choice(self.scale_factors)
        else:
            assert (
                isinstance(self.scale_factors, (list, tuple))
                and len(self.scale_factors) == 2
            )
            lo, hi = self.scale_factors
            return np.random.uniform(lo, hi)

    def _new_hw(self, h, w, scale_x, scale_y):
        nh = int(h * scale_x)
        nw = int(w * scale_y)
        return (nh, nw)

    def _resize_input(self, input, scale, key, mode):
        scale = (scale[0], scale[1])
        out = cv2.resize(input, scale, interpolation=mode)
        if "valid" in key:
            out = (out > self.valid_thresh).astype(np.float32)
        return out

    def __call__(self, sample):
        s = self._get_scale()
        scale_x = s
        scale_y = s
        if s == 1.0:
            return sample
        h, w = sample["img_ref"].shape[:2]
        scale_y, scale_x = self._new_hw(h, w, scale_x, scale_y)
        if "img_ref" in sample:
            sample["img_ref"] = self._resize_input(
                sample["img_ref"], [scale_x, scale_y], "img_ref", self.interp["image"]
            )
        if "img_tgt" in sample:
            sample["img_tgt"] = self._resize_input(
                sample["img_tgt"], [scale_x, scale_y], "img_tgt", self.interp["image"]
            )
        if "depth" in sample:
            d = self._resize_input(
                sample["depth"], [scale_x, scale_y], "depth", self.interp["depth"]
            )
            if self.rescale_depth_values:
                d /= s
            sample["depth"] = d
            sample["valid_depth"] = self._resize_input(
                sample["valid_depth"],
                [scale_x, scale_y],
                "valid_depth",
                self.interp["mask_lin"],
            )
        if "segmentation" in sample:
            seg = self._resize_input(
                sample["segmentation"],
                [scale_x, scale_y],
                "segmentation",
                self.interp["seg"],
            )
            sample["segmentation"] = seg
            if "valid_segmentation" in sample:
                sample["valid_segmentation"] = self._resize_input(
                    sample["valid_segmentation"],
                    [scale_x, scale_y],
                    "valid_segmentation",
                    self.interp["mask_lin"],
                )
        if "edge" in sample:
            e = self._resize_input(
                sample["edge"], [scale_x, scale_y], "edge", self.interp["edge"]
            )
            sample["edge"] = e
            if "valid_edge" in sample:
                sample["valid_edge"] = self._resize_input(
                    sample["valid_edge"],
                    [scale_x, scale_y],
                    "valid_edge",
                    self.interp["mask_lin"],
                )
        if "surface_normal" in sample:
            normal = self._resize_input(
                sample["surface_normal"],
                [scale_x, scale_y],
                "surface_normal",
                self.interp["normal"],
            )
            sample["surface_normal"] = normal
            if "valid_surface_normal" in sample:
                sample["valid_surface_normal"] = self._resize_input(
                    sample["valid_surface_normal"],
                    [scale_x, scale_y],
                    "valid_surface_normal",
                    self.interp["mask_lin"],
                )
        if "sal" in sample:
            sal = self._resize_input(
                sample["sal"], [scale_x, scale_y], "sal", self.interp["sal"]
            )
            sample["sal"] = sal
        if "human_parts" in sample:
            human_parts = self._resize_input(
                sample["human_parts"],
                [scale_x, scale_y],
                "human_parts",
                self.interp["human_parts"],
            )
            sample["human_parts"] = human_parts
        if self.adjust_intrinsics and "intrinsics" in sample:
            K = sample["intrinsics"].copy()
            K[0] = K[0] * s
            K[1] = K[1] * s
            sample["intrinsics"] = K
        if "mv_scene" in sample:
            for key in sample:
                if key.startswith("mv_img_"):
                    interp = self.interp["image"]
                elif key.startswith("mv_depth"):
                    interp = self.interp["depth"]
                elif key.startswith("mv_valid"):
                    interp = self.interp["mask_lin"]
                else:
                    continue
                resized = self._resize_input(
                    sample[key], [scale_x, scale_y], key, interp
                )
                if self.rescale_depth_values and key.startswith("mv_depth"):
                    resized /= s
                sample[key] = resized
            if self.adjust_intrinsics and "mv_intrinsics" in sample:
                mK = sample["mv_intrinsics"].copy()
                mK[0] = mK[0] * s
                mK[1] = mK[1] * s
                sample["mv_intrinsics"] = mK
        return sample

    def __repr__(self):
        mode = "discrete" if self.discrete else "uniform"
        return f"{self.__class__.__name__}(mode={mode}, scale_factors={self.scale_factors}, p={self.p}, adjust_intrinsics={self.adjust_intrinsics}, rescale_depth_values={self.rescale_depth_values})"


class RandomHorizontalFlip(object):
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, sample):
        if np.random.random() >= self.p:
            return sample

        def flip_img(arr, interp=None):
            return np.fliplr(arr).copy()

        H, W = sample["img_ref"].shape[:2]
        for k in ["img_ref", "img_tgt"]:
            sample[k] = flip_img(sample[k])
        if "mv_scene" in sample:
            for key in sample:
                if key.startswith(("mv_img_", "mv_depth", "mv_valid")):
                    sample[key] = flip_img(sample[key])
        if "depth" in sample:
            sample["depth"] = flip_img(sample["depth"])
            sample["valid_depth"] = flip_img(sample["valid_depth"])
        if "segmentation" in sample:
            sample["segmentation"] = flip_img(sample["segmentation"])
            if "valid_segmentation" in sample:
                sample["valid_segmentation"] = flip_img(sample["valid_segmentation"])
        if "edge" in sample:
            sample["edge"] = flip_img(sample["edge"])
            if "valid_edge" in sample:
                sample["valid_edge"] = flip_img(sample["valid_edge"])
        if "surface_normal" in sample:
            n = flip_img(sample["surface_normal"])
            n[..., 0] = -n[..., 0]
            sample["surface_normal"] = n
            if "valid_surface_normal" in sample:
                sample["valid_surface_normal"] = flip_img(
                    sample["valid_surface_normal"]
                )
        if "sal" in sample:
            sample["sal"] = flip_img(sample["sal"])
        if "human_parts" in sample:
            sample["human_parts"] = flip_img(sample["human_parts"])
        K = sample["intrinsics"].copy()
        K[0, 2] = W - 1 - K[0, 2]
        sample["intrinsics"] = K
        if "mv_scene" in sample:
            Kmv = sample["mv_intrinsics"].copy()
            Kmv[0, 2] = W - 1 - Kmv[0, 2]
            sample["mv_intrinsics"] = Kmv
        return sample


class PadToSizeMTL(object):
    """Pad images and labels to a minimum size, shifting the principal point with the image."""

    def __init__(self, size, anchor="center", adjust_intrinsics=True, ignore_index=255):
        if isinstance(size, int):
            self.size = (size, size)
        elif isinstance(size, (list, tuple)) and len(size) == 2:
            self.size = tuple(size)
        else:
            raise ValueError("size must be int or (h, w)")
        assert anchor in ("top-left", "center", "bottom-right")
        self.anchor = anchor
        self.adjust_intrinsics = bool(adjust_intrinsics)
        self.ignore_index = int(ignore_index)
        self.img_key = ["img_ref", "img_tgt", "depth", "valid_depth"]
        self.single_keys = [
            "segmentation",
            "edge",
            "surface_normal",
            "human_parts",
            "sal",
        ]
        self.valid_keys = ["valid_segmentation", "valid_edge", "valid_surface_normal"]

    def _pad_amounts(self, h, w, th, tw, anchor):
        dh = max(th - h, 0)
        dw = max(tw - w, 0)
        if dh == 0 and dw == 0:
            return (0, 0, 0, 0)
        if anchor == "top-left":
            return (0, dh, 0, dw)
        if anchor == "center":
            top = dh // 2
            left = dw // 2
            return (top, dh - top, left, dw - left)
        if anchor == "bottom-right":
            return (dh, 0, dw, 0)

    def _make_canvas(self, shape, fill, dtype):
        if len(shape) == 2:
            canvas = np.full(shape, fill, dtype=np.float32)
        else:
            H, W, C = shape
            canvas = np.full((shape[0], shape[1], shape[2]), fill, dtype=np.float32)
        return canvas

    def _place(self, src, top, left, out):
        H, W = src.shape[:2]
        out[top : top + H, left : left + W, ...] = src
        return out

    def _fill_value_for(self, key):
        if key in ("img_ref", "img_tgt", "mv_img_ref", "mv_img_tgt"):
            return 0
        if key == "depth":
            return 0
        if key == "valid_depth":
            return 0
        if key == "segmentation":
            return self.ignore_index
        if key == "valid_segmentation":
            return 0
        if key == "edge":
            return self.ignore_index
        if key == "valid_edge":
            return 0
        if key == "surface_normal":
            return 0
        if key == "valid_surface_normal":
            return 0
        if key == "sal":
            return self.ignore_index
        if key == "human_parts":
            return self.ignore_index
        if key == "mv_depth":
            return 0
        if key == "mv_valid":
            return 0
        return 0

    def _pad_one(self, key, arr, th, tw, pads):
        top, bottom, left, right = pads
        h, w = arr.shape[:2]
        if top == bottom == left == right == 0:
            return arr
        out_shape = (h + top + bottom, w + left + right) + (
            () if arr.ndim == 2 else (arr.shape[2],)
        )
        fill = self._fill_value_for(key)
        canvas = self._make_canvas(out_shape, fill, arr.dtype)
        return self._place(arr, top, left, canvas)

    def __call__(self, sample):
        th, tw = self.size
        h, w = sample["img_ref"].shape[:2]
        if h >= th and w >= tw:
            sample["pad_info"] = {
                "top": 0,
                "bottom": 0,
                "left": 0,
                "right": 0,
                "original_h": h,
                "original_w": w,
            }
            return sample
        top, bottom, left, right = self._pad_amounts(h, w, th, tw, self.anchor)
        for k in sample.keys():
            if "img" in k:
                sample[k] = self._pad_one(
                    k, sample[k], th, tw, (top, bottom, left, right)
                )
            elif k in self.img_key:
                sample[k] = self._pad_one(
                    k, sample[k], th, tw, (top, bottom, left, right)
                )
        if sample.get("segmentation", None) is not None:
            for k in self.single_keys:
                if k in sample and isinstance(sample[k], np.ndarray):
                    sample[k] = self._pad_one(
                        k, sample[k], th, tw, (top, bottom, left, right)
                    )
            for k in self.valid_keys:
                if k in sample and isinstance(sample[k], np.ndarray):
                    sample[k] = self._pad_one(
                        k, sample[k], th, tw, (top, bottom, left, right)
                    )
        if (
            self.adjust_intrinsics
            and self.anchor != "top-left"
            and ("intrinsics" in sample)
        ):
            K = sample["intrinsics"].copy()
            K[0, 2] += left
            K[1, 2] += top
            sample["intrinsics"] = K
        if sample.get("mv_scene", False):
            for key in sample:
                if key.startswith(("mv_depth", "mv_valid")):
                    sample[key] = self._pad_one(
                        key, sample[key], th, tw, (top, bottom, left, right)
                    )
            if (
                self.adjust_intrinsics
                and self.anchor != "top-left"
                and ("mv_intrinsics" in sample)
            ):
                mK = sample["mv_intrinsics"].copy()
                mK[0, 2] += left
                mK[1, 2] += top
                sample["mv_intrinsics"] = mK
        sample["pad_info"] = {
            "top": top,
            "bottom": bottom,
            "left": left,
            "right": right,
            "original_h": h,
            "original_w": w,
        }
        return sample

    def __repr__(self):
        return f"{self.__class__.__name__}(size={self.size}, anchor='{self.anchor}', adjust_intrinsics={self.adjust_intrinsics}, ignore_index={self.ignore_index})"
