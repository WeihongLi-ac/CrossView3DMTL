# NYUDv2 video preprocessing

The NYU+Video recipe reads labeled images from `$DATA_ROOT/NYUDv2/` and calibrated RGB-D video sequences from `$DATA_ROOT/nyudv2_torch_trunk/train/`. Extract the labeled multi-task dataset with its `images/`, `depth/`, `segmentation/`, `edge/`, `normals/` and `gt_sets/{train,val}.txt` files. [Labeled NYUDv2 archive](https://drive.google.com/file/d/1rj3tHdQVYqe-Y3mpxv4EgWsiqgq3z87H/view) · [NYU Depth V2 dataset](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)

## Video inputs

The exporter accepts aligned JPEG color frames and PNG depth maps, numbered from 1 within each scene. The DenseDepth 50K training split uses this layout. [DenseDepth NYU video frames](https://github.com/ialhashim/DenseDepth#data)

```text
nyu2_train/<scene>/1.jpg
nyu2_train/<scene>/1.png
cameras/<scene>/1.npy
```

Camera poses can be estimated per scene with [COLMAP](https://colmap.github.io/). Supply each frame's camera parameters as a trusted NumPy dictionary with these fields.

| Field | Meaning |
|---|---|
| `intrinsic` | Normalized intrinsics in the order `[fx/W, fy/H, cx/W, cy/H]` |
| `T` | A 3×4 or 4×4 world-to-camera matrix, with translation in the same units as depth for metric geometry |
| `image_size` | Calibration image dimensions `[height, width]` |

To reuse a video pose with `infer.py`, extend a 3×4 `T` with the row `[0, 0, 0, 1]`, then invert the 4×4 matrix. Supply that camera-to-world matrix and the same intrinsics to the inference manifest. [Inference camera format](../README.md#inference)

## Export chunks

Run from the repository root in the training environment.

```bash
python data_preprocess/export_nyudv2_video.py \
  --frames-root /path/to/data/nyu2_train \
  --cameras-root /path/to/cameras \
  --csv /path/to/data/nyu2_train.csv \
  --output-root "$DATA_ROOT/nyudv2_torch_trunk"
```

The headerless RGB/depth CSV selects scenes in first-appearance order. Omit `--csv` if the frames directory already contains only the desired split. Within a selected scene, frames and camera files must be consecutive from 1. A calibrated prefix of a longer RGB-D sequence is supported. The exporter reports and skips incomplete scenes and scenes with fewer than two calibrated frames.

Each output chunk (`train/000000.torch`, `train/000001.torch`, …) contains whole scenes with their original JPEG/PNG bytes, frame numbers, camera parameters and image sizes. `train/index.json` maps each scene name to its chunk. The default chunk target is 100 MB of encoded frames. Use `--chunk-mb` to change it or `--split test` with a separate set of test scenes. Choose a new or empty output split for each export.

The original converter builds on [RealEstate10K tools](https://github.com/dcharatan/real_estate_10k_tools) and the [MatchNeRF dataset loader](https://github.com/donydchen/matchnerf/blob/main/datasets/dtu.py).
