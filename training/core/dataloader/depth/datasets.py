from __future__ import annotations
import numpy as np
from torch.utils.data import Dataset
import os
import json
from PIL import Image
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
import cv2
import scipy.io as sio
from ...constants import PATH_TO_MTL_DATA, PATH_TO_PASCAL_DATA
from skimage.morphology import thin


class NYUDv2Dataset(Dataset):
    """Labeled RGB-D images shared by NYU training and evaluation."""

    def __init__(
        self,
        data_dir=PATH_TO_MTL_DATA,
        mode="test",
        transforms=None,
        return_filename=False,
    ):
        self.data_dir = data_dir
        self.transforms = transforms
        self.return_filename = return_filename
        if mode not in ("train", "test"):
            raise ValueError(f"Unknown NYU split: {mode}")
        self.mode = mode
        self.samples = []
        split_file = "gt_sets/train.txt" if mode == "train" else "gt_sets/val.txt"
        split_file = os.path.join(data_dir, split_file)
        scenes = []
        with open(split_file, "r") as f:
            lines = f.readlines()
            for line in lines:
                scene_id = line.strip()
                if scene_id:
                    scenes.append(scene_id)
        if not scenes:
            raise ValueError(f"Empty split: {split_file}")
        for i in range(len(scenes)):
            img_ref_id = scenes[i]
            img_tgt_id = scenes[i]
            img_ref = os.path.join(self.data_dir, "images", img_ref_id + ".png")
            img_tgt = os.path.join(self.data_dir, "images", img_tgt_id + ".png")
            depth = os.path.join(self.data_dir, "depth", img_ref_id + ".npy")
            segmentation = os.path.join(
                self.data_dir, "segmentation", img_ref_id + ".png"
            )
            edge = os.path.join(self.data_dir, "edge", img_ref_id + ".png")
            normal = os.path.join(self.data_dir, "normals", img_ref_id + ".png")
            for path in (img_ref, depth, segmentation, edge, normal):
                if not os.path.isfile(path):
                    raise FileNotFoundError(
                        f"{split_file} lists {img_ref_id}, but {path} is missing"
                    )
            sample = (img_ref, img_tgt, depth, segmentation, edge, normal)
            self.samples.append(sample)

    def _labeled_sample(self, i):
        img_ref, img_tgt, depth, segmentation_mask, edge_mask, normal_map = (
            self.samples[i]
        )
        img_ref_filename = img_ref
        img_ref = self._read_image(img_ref)
        img_tgt = self._read_image(img_tgt)
        depth = np.load(depth)
        if depth.shape[:2] != img_ref.shape[:2]:
            depth = cv2.resize(
                depth, img_ref.shape[:2][::-1], interpolation=cv2.INTER_NEAREST
            )
        segmentation_mask = self._load_nyudv2_segmentation_mask(segmentation_mask)
        if segmentation_mask.shape[:2] != img_ref.shape[:2]:
            segmentation_mask = cv2.resize(
                segmentation_mask,
                img_ref.shape[:2][::-1],
                interpolation=cv2.INTER_NEAREST,
            )
        edge_mask = self._load_nyudv2_edge_mask(edge_mask)
        if edge_mask.shape[:2] != img_ref.shape[:2]:
            edge_mask = cv2.resize(
                edge_mask, img_ref.shape[:2][::-1], interpolation=cv2.INTER_NEAREST
            )
        normal_map = self._load_nyudv2_normal_map(normal_map)
        if normal_map.shape[:2] != img_ref.shape[:2]:
            normal_map = cv2.resize(
                normal_map, img_ref.shape[:2][::-1], interpolation=cv2.INTER_CUBIC
            )
        assert depth.shape == segmentation_mask.shape, (
            f"depth shape {depth.shape} and segmentation shape {segmentation_mask.shape} are not equal"
        )
        valid_depth = (depth != 0).astype(np.float32)
        valid_segmentation = (segmentation_mask != 255).astype(np.float32)
        valid_edge = (edge_mask != 255).astype(np.float32)
        valid_normal = ((normal_map != 255).astype(np.float32).sum(-1) > 0).astype(
            np.float32
        )
        pose_ref = np.eye(4).astype(np.float32)
        pose_tgt = np.eye(4).astype(np.float32)
        pose = np.linalg.inv(pose_tgt) @ pose_ref
        intrinsics = np.eye(3).astype(np.float32)
        intrinsics[0, 0] = 0.5 * (img_ref.shape[1] + img_ref.shape[0])
        intrinsics[1, 1] = 0.5 * (img_ref.shape[1] + img_ref.shape[0])
        intrinsics[0, 2] = 0.5 * img_ref.shape[1]
        intrinsics[1, 2] = 0.5 * img_ref.shape[0]
        ref_basename = os.path.basename(img_ref_filename)
        ref_image_id = ref_basename.split(".")[0]
        sample = {
            "scene": ref_image_id,
            "index_ref": 0,
            "index_tgt": 0,
            "img_ref": img_ref,
            "img_tgt": img_tgt,
            "intrinsics": intrinsics,
            "pose": pose,
            "depth": depth,
            "valid_depth": valid_depth,
            "segmentation": segmentation_mask,
            "valid_segmentation": valid_segmentation,
            "edge": edge_mask,
            "valid_edge": valid_edge,
            "surface_normal": normal_map,
            "valid_surface_normal": valid_normal,
        }
        return sample

    def __getitem__(self, i):
        sample = self._labeled_sample(i)
        img_ref_filename, img_tgt_filename = self.samples[i][:2]
        if self.transforms is not None:
            sample = self.transforms(sample)
        if self.return_filename:
            return (img_ref_filename, img_tgt_filename, sample)
        return sample

    def __len__(self):
        return len(self.samples)

    def _read_image(self, filename):
        img = Image.open(filename).convert("RGB")
        img = np.array(img).astype(np.float32)
        return img

    def __rmul__(self, v):
        self.samples = v * self.samples
        return self

    def _load_nyudv2_segmentation_mask(self, path):
        """Map NYU labels 1–40 to 0–39 and background to the ignore label."""
        labels = np.array(Image.open(path), dtype=np.float32) - 1
        labels[labels == -1] = 255
        return labels

    def _load_nyudv2_edge_mask(self, path):
        return np.array(Image.open(path), dtype=np.float32) / 255.0

    def _load_nyudv2_normal_map(self, path):
        """Decode RGB normal components to the interval [-1, 1]."""
        return np.array(Image.open(path), dtype=np.float32) / 255.0 * 2.0 - 1.0


# Adapted from the ASTMT PASCAL-Context loader via InvPT, with local class
# mappings and a cached index of part annotations for each split.
# Copyright (c) Facebook, Inc. and its affiliates. Licensed under CC BY-NC 4.0.
class PASCALContext_Dataset(torch.utils.data.Dataset):
    HUMAN_PART = {
        "hair": 1,
        "head": 1,
        "lear": 1,
        "lebrow": 1,
        "leye": 1,
        "lfoot": 6,
        "lhand": 4,
        "llarm": 4,
        "llleg": 6,
        "luarm": 3,
        "luleg": 5,
        "mouth": 1,
        "neck": 2,
        "nose": 1,
        "rear": 1,
        "rebrow": 1,
        "reye": 1,
        "rfoot": 6,
        "rhand": 4,
        "rlarm": 4,
        "rlleg": 6,
        "ruarm": 3,
        "ruleg": 5,
        "torso": 2,
    }

    def __init__(
        self,
        root=PATH_TO_PASCAL_DATA,
        train=True,
        tasks=["edge", "semseg", "human_parts", "sal", "normals"],
        transform=None,
        dataidxs=None,
    ):
        """
        Initialize the PASCALContext dataset
        :param str root: Root directory of dataset
        :param bool train: True for training set, False for validation set
        :param list tasks: Tasks to be loaded
        :param Compose transform: Data augmentation
        :param list dataidxs: Indexes of the data to be loaded (for small dataset loading, default is None for all data)
        """
        self.root = root
        self.transform = transform
        self.dataidxs = dataidxs
        self.area_thres = 0
        if not os.path.exists(self.root):
            raise RuntimeError("Dataset Not Found!")
        images_dir = os.path.join(self.root, "JPEGImages")
        self.do_edge = "edge" in tasks
        self.edges = []
        edge_gt_dir = os.path.join(self.root, "pascal-context", "trainval")
        self.edge_gt_dir = edge_gt_dir
        self.do_semseg = "semseg" in tasks
        self.semsegs = []
        self.do_human_parts = "human_parts" in tasks
        part_gt_dir = os.path.join(self.root, "human_parts")
        self.cat_part = json.load(
            open(os.path.join(self.root, "json/pascal_part.json"), "r")
        )
        self.human_parts_category = 15
        self.cat_part["15"] = self.HUMAN_PART
        if train:
            self.parts_file = os.path.join(self.root, "ImageSets/Parts/train.txt")
        else:
            self.parts_file = os.path.join(self.root, "ImageSets/Parts/val.txt")
        self.parts = []
        self.do_sal = "sal" in tasks
        sal_gt_dir = os.path.join(self.root, "sal_distill")
        self.sals = []
        self.do_normals = "normals" in tasks
        normal_gt_dir = os.path.join(self.root, "normals_distill")
        self.normals = []
        if self.do_normals:
            with open(os.path.join(self.root, "json/nyu_classes.json")) as f:
                cls_nyu = json.load(f)
            with open(os.path.join(self.root, "json/context_classes.json")) as f:
                cls_context = json.load(f)
            self.normals_valid_classes = []
            for cl_nyu in cls_nyu:
                if cl_nyu in cls_context and cl_nyu != "unknown":
                    self.normals_valid_classes.append(cls_context[cl_nyu])
            self.normals_valid_classes.append(cls_context["tvmonitor"])
        splits_dir = os.path.join(self.root, "ImageSets/Context")
        if train:
            split_f = os.path.join(splits_dir, "train.txt")
        else:
            split_f = os.path.join(splits_dir, "val.txt")
        with open(split_f, "r") as f:
            file_names = [x.strip() for x in f.readlines()]
        self.im_ids = file_names
        self.images = []
        for x in file_names:
            _image = os.path.join(images_dir, x + ".jpg")
            assert os.path.isfile(_image)
            self.images.append(_image)
            _edge = os.path.join(edge_gt_dir, x + ".mat")
            assert os.path.isfile(_edge)
            self.edges.append(_edge)
            _semseg = self._get_semseg_fname(x)
            assert os.path.isfile(_semseg)
            self.semsegs.append(_semseg)
            _human_part = os.path.join(part_gt_dir, x + ".mat")
            assert os.path.isfile(_human_part)
            self.parts.append(_human_part)
            _sal = os.path.join(sal_gt_dir, x + ".png")
            assert os.path.isfile(_sal)
            self.sals.append(_sal)
            _normal = os.path.join(normal_gt_dir, x + ".png")
            assert os.path.isfile(_normal)
            self.normals.append(_normal)
        if self.do_edge:
            assert len(self.images) == len(self.edges)
        if self.do_semseg:
            assert len(self.images) == len(self.semsegs)
        if self.do_human_parts:
            assert len(self.images) == len(self.parts)
        if self.do_sal:
            assert len(self.images) == len(self.sals)
        if self.do_normals:
            assert len(self.images) == len(self.normals)
        if self.do_human_parts:
            if not self._check_preprocess_parts():
                print(
                    "Preprocessing PASCAL dataset for human parts, this will take long, but will be done only once."
                )
                self._preprocess_parts()
            self.has_human_parts = []
            for i in range(len(self.im_ids)):
                if self.human_parts_category in self.part_obj_dict[self.im_ids[i]]:
                    self.has_human_parts.append(1)
                else:
                    self.has_human_parts.append(0)
        self.__build_truncated_dataset__()
        if self.do_human_parts:
            if (
                not self.do_edge
                and (not self.do_semseg)
                and (not self.do_sal)
                and (not self.do_normals)
            ):
                print("Ignoring images that do not contain human parts.")
                for i in range(len(self.parts) - 1, -1, -1):
                    if self.has_human_parts[i] == 0:
                        del self.im_ids[i]
                        del self.images[i]
                        del self.parts[i]
                        del self.has_human_parts[i]
                assert len(self.images) == len(self.parts)
                print("Number of images with human parts: %d" % len(self.parts))

    def __build_truncated_dataset__(self):
        if self.dataidxs is not None:
            self.images = [self.images[idx] for idx in self.dataidxs]
            self.im_ids = [self.im_ids[idx] for idx in self.dataidxs]
            self.edges = [self.edges[idx] for idx in self.dataidxs if self.do_edge]
            self.semsegs = [
                self.semsegs[idx] for idx in self.dataidxs if self.do_semseg
            ]
            self.parts = [
                self.parts[idx] for idx in self.dataidxs if self.do_human_parts
            ]
            self.sals = [self.sals[idx] for idx in self.dataidxs if self.do_sal]
            self.normals = [
                self.normals[idx] for idx in self.dataidxs if self.do_normals
            ]

    def __getitem__(self, index):
        sample = {}
        _img = self._load_img(index)
        sample["img_ref"] = _img
        sample["img_tgt"] = _img
        sample["scene"] = self.im_ids[index]
        sample["index_ref"] = index
        sample["index_tgt"] = index
        pose_ref = np.eye(4).astype(np.float32)
        pose_tgt = np.eye(4).astype(np.float32)
        pose = np.linalg.inv(pose_tgt) @ pose_ref
        intrinsics = np.eye(3).astype(np.float32)
        intrinsics[0, 0] = 0.5 * (_img.shape[1] + _img.shape[0])
        intrinsics[1, 1] = 0.5 * (_img.shape[1] + _img.shape[0])
        intrinsics[0, 2] = 0.5 * _img.shape[1]
        intrinsics[1, 2] = 0.5 * _img.shape[0]
        sample["intrinsics"] = intrinsics
        sample["pose"] = pose
        if self.do_edge:
            _edge = self._load_edge(index)
            assert _edge.shape == _img.shape[:2]
            sample["edge"] = np.expand_dims(_edge, -1)
        if self.do_semseg:
            _semseg = self._load_semseg(index)
            assert _semseg.shape == _img.shape[:2]
            sample["segmentation"] = np.expand_dims(_semseg, -1)
        if self.do_human_parts:
            _human_parts = self._load_human_parts(index)
            assert _human_parts.shape == _img.shape[:2]
            sample["human_parts"] = np.expand_dims(_human_parts, -1)
            tmp = sample["human_parts"]
            if ((tmp == 0) | (tmp == 255)).all():
                tmp = np.full(tmp.shape, 255, dtype=tmp.dtype)
                sample["human_parts"] = tmp
        if self.do_sal:
            _sal = self._load_sal(index)
            assert _sal.shape == _img.shape[:2]
            sample["sal"] = np.expand_dims(_sal, -1)
        if self.do_normals:
            _normals = self._load_normals(index)
            assert _normals.shape[:2] == _img.shape[:2]
            sample["surface_normal"] = _normals
        if self.transform is not None:
            sample = self.transform(sample)
        sample["meta"] = {
            "file_name": str(self.im_ids[index]),
            "size": (_img.shape[0], _img.shape[1]),
        }
        return sample

    def __len__(self):
        return len(self.images)

    def _load_img(self, index):
        _img = np.array(
            Image.open(self.images[index]).convert("RGB"), dtype=np.float32, copy=True
        )
        return _img

    def _load_edge(self, index):
        _tmp = sio.loadmat(self.edges[index])
        _edge = cv2.Laplacian(_tmp["LabelMap"], cv2.CV_64F)
        _edge = thin(np.abs(_edge) > 0).astype(np.float32)
        return _edge

    def _load_semseg(self, index):
        _semseg = np.asarray(Image.open(self.semsegs[index]), dtype=np.float32)
        return _semseg

    def _load_human_parts(self, index):
        if self.has_human_parts[index]:
            _part_mat = sio.loadmat(self.parts[index])["anno"][0][0][1][0]
            _target = _inst_mask = None
            for _obj_ii in range(len(_part_mat)):
                has_human = _part_mat[_obj_ii][1][0][0] == self.human_parts_category
                has_parts = len(_part_mat[_obj_ii][3]) != 0
                if has_human and has_parts:
                    if _inst_mask is None:
                        _inst_mask = _part_mat[_obj_ii][2].astype(np.float32)
                        _target = np.zeros(_inst_mask.shape)
                    else:
                        _inst_mask = np.maximum(
                            _inst_mask, _part_mat[_obj_ii][2].astype(np.float32)
                        )
                    n_parts = len(_part_mat[_obj_ii][3][0])
                    for part_i in range(n_parts):
                        cat_part = str(_part_mat[_obj_ii][3][0][part_i][0][0])
                        mask_id = self.cat_part[str(self.human_parts_category)][
                            cat_part
                        ]
                        mask = _part_mat[_obj_ii][3][0][part_i][1].astype(bool)
                        _target[mask] = mask_id
            if _target is None:
                shape = np.shape(_part_mat[0][2])
                _target = np.zeros(shape, dtype=np.float32)
            return _target.astype(np.float32)
        else:
            shape = np.shape(sio.loadmat(self.parts[index])["anno"][0][0][1][0][0][2])
            return np.zeros(shape, dtype=np.float32)

    def _load_sal(self, index):
        _sal = np.asarray(Image.open(self.sals[index]), dtype=np.float32) / 255.0
        _sal = (_sal > 0.5).astype(np.float32)
        return _sal

    def _load_normals(self, index):
        _tmp = np.asarray(Image.open(self.normals[index]), dtype=np.float32)
        _tmp = 2.0 * _tmp / 255.0 - 1.0
        labels = sio.loadmat(
            os.path.join(self.edge_gt_dir, self.im_ids[index] + ".mat")
        )
        labels = labels["LabelMap"]
        _normals = np.zeros(_tmp.shape, dtype=np.float32)
        for x in np.unique(labels):
            if x in self.normals_valid_classes:
                _normals[labels == x, :] = _tmp[labels == x, :]
        return _normals

    def _get_semseg_fname(self, fname):
        fname_voc = os.path.join(self.root, "semseg", "VOC12", fname + ".png")
        fname_context = os.path.join(
            self.root, "semseg", "pascal-context", fname + ".png"
        )
        if os.path.isfile(fname_voc):
            seg = fname_voc
        elif os.path.isfile(fname_context):
            seg = fname_context
        else:
            raise RuntimeError("Segmentation for im: {} was not found".format(fname))
        return seg

    def _check_preprocess_parts(self):
        _obj_list_file = self.parts_file
        if not os.path.isfile(_obj_list_file):
            return False
        else:
            self.part_obj_dict = json.load(open(_obj_list_file, "r"))
            return list(np.sort([str(x) for x in self.part_obj_dict.keys()])) == list(
                np.sort(self.im_ids)
            )

    def _preprocess_parts(self):
        self.part_obj_dict = {}
        obj_counter = 0
        for i in range(len(self.im_ids)):
            if i % 100 == 0:
                print("Processing image: %d" % i)
            part_mat = sio.loadmat(self.parts[i])
            n_obj = len(part_mat["anno"][0][0][1][0])
            _cat_ids = []
            for j in range(n_obj):
                obj_area = np.sum(part_mat["anno"][0][0][1][0][j][2])
                obj_cat = int(part_mat["anno"][0][0][1][0][j][1])
                if obj_area > self.area_thres:
                    _cat_ids.append(obj_cat)
                else:
                    _cat_ids.append(-1)
                obj_counter += 1
            self.part_obj_dict[self.im_ids[i]] = _cat_ids
        parts_path = Path(self.parts_file)
        parts_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=parts_path.parent) as temp:
            staged = Path(temp) / parts_path.name
            staged.write_text(json.dumps(self.part_obj_dict) + "\n")
            staged.replace(parts_path)
        print("Preprocessing for parts finished.")
