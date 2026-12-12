<div align="center">
<h2 align="center"><img src="figures/geometry.png" alt="icon" width="28" style="vertical-align: middle;">&nbsp; [CVPR 2026] 3D-Aware Multi-Task Learning <br> with Cross-View Correlations for<br>Dense Scene Understanding
</h2>

[Xiaoye Wang](https://adamwang0224.github.io/), [Chen Tang](https://www.chentang.cc/), [Xiangyu Yue](https://xyue.io/), [Wei-Hong Li](https://weihonglee.github.io/)

<a href="https://openaccess.thecvf.com/content/CVPR2026/html/Wang_3D-Aware_Multi-Task_Learning_with_Cross-View_Correlations_for_Dense_Scene_Understanding_CVPR_2026_paper.html"><img src="https://img.shields.io/badge/CVPR%202026-Paper-1f6feb" alt="CVPR 2026 paper"></a>
<a href="https://arxiv.org/abs/2511.20646"><img src="https://img.shields.io/badge/arXiv-2511.20646-b31b1b" alt="arXiv"></a>
</div>

<p align="center">
  <img src="figures/combined_demo.gif" width="800" alt="Demo"/>
    <em>From left to right: RGB input and predictions of depth, segmentation, edge, and normal.</em>
</p>


## Overview
<div>
<p align="center">
  <img src="./figures/fig_1.png" style="width:95%">
</p>
<p align="justify">
  Current approaches in multi-task learning (MTL) mainly capture cross-task relations in the 2D image space, often leading to unstructured features lacking 3D-awareness and inconsistent predictions across views (See (a) and (c) top). We argue that 3D-awareness is vital for modeling cross-task correlations, and propose to address this problem by integrating correlations across views as geometric consistency in the MTL network (See (b) and (c) bottom). 
</p>
</div>

<div>
<p align="center">
  <img src="./figures/framework.png" style="width:95%">
</p>
<p align="justify">
  As shown in above figure, given an image, we feed it and its neighbour view into the MTL encoder and extract the MTL features. In parallel, our lightweight cross-view module (CvM) takes as input both views. In CvM, a spatial-aware encoder encodes geometric-biased features, followed by a multi-view transformer that enables information exchanged across views and outputs cross-view features. A cost volume module then converts the cross-view features to the cost volume by warping the feature from one view to another given their relative camera parameters and matching features across views. Finally, both cost volume and cross-view feature are concatenated with the MTL features, forming the geometric-aware MTL feature for estimating predictions of multiple dense vision tasks. This module is architecture-agnostic and can be applied to both single and multi-view data. Extensive results on NYUv2 and PASCAL-Context demonstrate that our method effectively injects geometric consistency into existing MTL methods to improve performance.
</p>
</div>



## Quick start

Run from the repository root on a CUDA compute node. The training environment uses Python 3.11, PyTorch 2.7.1 and torchvision 0.22.1 with CUDA 12.8 wheels.

```bash
python3.11 -m venv .venv-training
source .venv-training/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-training.txt
```

### Recipes and weights

Download a full training checkpoint from [Hugging Face](https://huggingface.co/AdamWang0224/CrossView3DMTL-Model) and place it in `assets/` with the filename shown below.

| Recipe in `configs/` | Training data under `DATA_ROOT` | Download checkpoint |
|---|---|---|
| `nyudv2_video_dinov3_vitl.json` | `NYUDv2/`, `nyudv2_torch_trunk/` | [nyudv2_video_dinov3_vitl.pth](https://huggingface.co/AdamWang0224/CrossView3DMTL-Model/resolve/main/nyudv2_video_dinov3_vitl.pth) |
| `pascal_dinov3_vitl.json` | `PASCALContext/` | [pascal_dinov3_vitl.pth](https://huggingface.co/AdamWang0224/CrossView3DMTL-Model/resolve/main/pascal_dinov3_vitl.pth) |

Both checkpoints were trained with the two-view model. NYU+Video uses calibrated video pairs alongside labeled single images. Pascal uses labeled single images.

Evaluation and training resume read the checkpoints directly. Inference defaults to the NYU+Video checkpoint. Both files include the fine-tuned DINOv3 backbone and are subject to the [DINOv3 license](dinov3/LICENSE.md).

### Prepare the data

Use the public multi-task archives linked by SAK. Extract the labeled NYUDv2 archive under `$DATA_ROOT/NYUDv2/` or the Pascal archive under `$DATA_ROOT/PASCALContext/`. [NYUDv2 archive](https://drive.google.com/file/d/1rj3tHdQVYqe-Y3mpxv4EgWsiqgq3z87H/view) · [PASCAL-Context archive](https://drive.google.com/file/d/1TWZydr5_r4hKDM5Zyzrcq712Stg2cw7p/view) · [SAK dataset instructions](https://github.com/innovator-zero/SAK#datasets)

The Pascal loader expects `pascal_part.json`, `nyu_classes.json` and `context_classes.json` in `PASCALContext/json/`. If they are missing from your copy, download the three files from InvPT. They map the part and class IDs used by the loader. [InvPT class mappings](https://github.com/prismformore/Multi-Task-Transformer/tree/870c6be100b95d44ffa0a9591775dd3faa2d5664/InvPT/data/db_info)

Training NYU+Video also requires calibrated RGB-D sequences. Export the frames and their camera parameters to `$DATA_ROOT/nyudv2_torch_trunk/train/`. To train using labeled images alone, use `configs/nyudv2_only_dinov3_vitl.json`. [Video preprocessing guide](data_preprocess/README.md)

### Train and evaluate

Set `DATA_ROOT` to the dataset parent and `WEIGHTS_ROOT` to the directory containing `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`. Set `DEPTHSPLAT_INIT` to the path of `depthsplat-depth-base-352x640-randview2-8-65a892c5.pth` for the cross-view module. [DINOv3 pretrained models](https://github.com/facebookresearch/dinov3#pretrained-models) · [DepthSplat depth models](https://github.com/cvg/depthsplat/blob/main/MODEL_ZOO.md#depth-prediction)

```bash
recipe=configs/nyudv2_video_dinov3_vitl.json
python train.py --config "$recipe" --data-root "$DATA_ROOT" --weights-root "$WEIGHTS_ROOT" \
  --initialize "$DEPTHSPLAT_INIT" --output runs/nyu
```

To train a three- or four-view DINOv3 model, set `training.number_of_frames` to `3` or `4` in a copy of the NYU+Video recipe. 

Resume an interrupted run with the same recipe and batch size.

```bash
python train.py --config "$recipe" --data-root "$DATA_ROOT" \
  --resume runs/nyu/checkpoint_latest.pth --output runs/nyu
```

Evaluate each full checkpoint with its training recipe. NYU evaluation only needs the labeled `NYUDv2/` folder. Pascal evaluation uses `PASCALContext/`.

```bash
python evaluate.py --config configs/nyudv2_video_dinov3_vitl.json --data-root "$DATA_ROOT" \
  --checkpoint assets/nyudv2_video_dinov3_vitl.pth --output runs/nyu_eval
python evaluate.py --config configs/pascal_dinov3_vitl.json --data-root "$DATA_ROOT" \
  --checkpoint assets/pascal_dinov3_vitl.pth --output runs/pascal_eval
```

### Source guide

| Read about | Source |
|---|---|
| Model used by training, evaluation and inference | [ThreeDAwareMTL](crossview3dmtl/models/three_d_aware_mtl.py) and its [cross-view module](crossview3dmtl/models/cvm.py) |
| Task losses, NYU and video backwards, optimizer update | [Training loop](training/core/engine.py) |
| Full checkpoint evaluation | [NYU and Pascal validators](training/core/evaluation.py) |
| Inference inputs and prediction export | [Inference CLI](infer.py) |
| Alternative encoders and sizes | [Backbones](BACKBONES.md) |
| Dependency licenses | [Third-party notices](THIRD_PARTY_NOTICES.md) |

## Inference
The NYU+Video checkpoint uses DINOv3 ViT-L and the cross-view module (CvM)
to predict depth, 40-class segmentation, edges, and surface normals.

The bundled DINOv3 source is used by default. Set `DINOV3_REPO` to use a different local checkout for training, evaluation or inference.

The quick-start environment also runs inference. For an inference-only environment, activate a Python 3.11 virtual environment and install the following packages.

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Inference loads `assets/nyudv2_video_dinov3_vitl.pth` with the NYU+Video
settings by default. Use `--checkpoint` to select a different trusted file.

To run the NYU+Video checkpoint on a calibrated pair, supply both images and their cameras.

```bash
python infer.py \
  --ref-image /path/to/reference_rgb.png \
  --target-image /path/to/target_rgb.png \
  --ref-pose /path/to/reference_camera.npy \
  --target-pose /path/to/target_camera.npy \
  --output-dir outputs/demo \
  --device cuda
```

For a single image, pass `--ref-image` alone. The model uses the same image for
both views, with identity relative pose and shared heuristic intrinsics. For a model trained with three or four views, pass its training recipe with `--config` to replicate a single image to that count. For calibrated inference with that model, supply one manifest entry with all three or four cameras and use `--model-mode multiview`.

For batch inference, use a JSON object with a nonempty `samples` list. Each sample
has a `views` list and an optional `scene` name. For calibrated inputs, give each
view an `image` path and either a `camera` file or both `intrinsics` (3×3, in pixels)
and `camera_to_world` (4×4) matrices. Relative paths resolve from the manifest's
directory. [Example calibrated pair](examples/multiview_manifest.example.json)

```bash
python infer.py \
  --manifest examples/multiview_manifest.example.json \
  --model-mode pair --output-dir outputs/pairs --device cuda
```

Inference accepts the same recipes as training and evaluation. For the Pascal
checkpoint, pass `--config configs/pascal_dinov3_vitl.json --checkpoint assets/pascal_dinov3_vitl.pth`
to also export human-part and saliency labels. An inference configuration such as
`--config examples/nyudv2_dinov3_vitl.json` is also supported.

The Python inference API accepts a checkpoint-compatible SAK encoder through
`build_model(..., mono_encoder=...)`. For SAK training, see [BACKBONES.md](BACKBONES.md).


## Contact
For any question, you can contact [Xiaoye Wang](https://adamwang0224.github.io/) or [Wei-Hong Li](https://weihonglee.github.io).

## Acknowledgements
We thank the authors of [DepthSplat](https://github.com/cvg/depthsplat), [MVSplat](https://github.com/donydchen/mvsplat), [UniMatch](https://github.com/autonomousvision/unimatch) and [SAK](https://github.com/innovator-zero/SAK) for sharing their source code.

## License

The project authors' code is MIT-licensed. The adapted PASCAL-Context loader carries CC BY-NC 4.0 terms. Bundled encoders and pretrained weights have their own licenses, including the DINOv3 agreement for both full checkpoints. [MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)

## Cite
```bibtex
@inproceedings{wang20263d,
  title={3D-Aware Multi-Task Learning with Cross-View Correlations for Dense Scene Understanding},
  author={Wang, Xiaoye and Tang, Chen and Yue, Xiangyu and Li, Wei-Hong},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={5793--5803},
  year={2026}
}
```
