# Source notices

The [root MIT license](LICENSE) applies to the project's own code. The training pipeline builds on the authors’ 3DAware-MTL implementation. Bundled third-party code, pretrained weights and datasets retain their respective terms.

| Component | Bundled source | License |
|---|---|---|
| DINOv3 | [Meta DINOv3](https://github.com/facebookresearch/dinov3/tree/0ec6c857a854f23d64f82a8735596b7113354025) | [DINOv3 License Agreement](dinov3/LICENSE.md) |
| SAK | [SAK](https://github.com/innovator-zero/SAK) | [MIT](optional/sak/LICENSE) |
| Customized VGGT | [VGGT](https://github.com/facebookresearch/vggt) | [Bundled Meta research license](optional/vggt/LICENSE.txt) |
| Depth Anything 3 | [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) | [Apache 2.0](optional/DA3_LICENSE) |
| RADIO | [NVIDIA RADIO](https://github.com/NVlabs/RADIO) | [Bundled NVIDIA license](optional/radio_hub/LICENSE) |

The PASCAL-Context loader adapts ASTMT's annotation handling for this project's file layout and training pipeline. Copyright (c) Facebook, Inc. and its affiliates. This portion is available under Creative Commons Attribution-NonCommercial 4.0 International. [Adapted loader](training/core/dataloader/depth/datasets.py) · [Upstream loader and notice](https://github.com/prismformore/Multi-Task-Transformer/blob/870c6be100b95d44ffa0a9591775dd3faa2d5664/InvPT/data/pascal_context.py) · [ASTMT license and warranty disclaimer](https://github.com/facebookresearch/astmt/blob/master/LICENSE)

The cross-view model incorporates code from the following MIT-licensed projects. The video converter also credits MatchNeRF. The MIT permission notice and warranty disclaimer are reproduced in [LICENSE](LICENSE).

| Project | Copyright notice |
|---|---|
| [DepthSplat](https://github.com/cvg/depthsplat/blob/main/LICENSE) | Copyright (c) 2024 Haofei Xu |
| [MVSplat](https://github.com/donydchen/mvsplat/blob/main/LICENSE) | Copyright (c) 2024 Yuedong Chen |
| [UniMatch](https://github.com/autonomousvision/unimatch/blob/master/LICENSE) | Copyright (c) 2022 autonomousvision |
| [Swin Transformer](https://github.com/microsoft/Swin-Transformer/blob/main/LICENSE) | Copyright (c) Microsoft Corporation. |
| [MatchNeRF](https://github.com/donydchen/matchnerf/blob/main/LICENSE) | Copyright (c) 2023 Yuedong Chen |

The positional embedding and Trident convolution incorporate code from DETR and Detectron2. Copyright (c) Facebook, Inc. and its affiliates. These portions retain the Apache 2.0 license. [DETR](https://github.com/facebookresearch/detr/blob/main/LICENSE) · [Detectron2](https://github.com/facebookresearch/detectron2/blob/main/LICENSE) · [Bundled Apache 2.0 text](optional/DA3_LICENSE)

The NYU and Pascal checkpoints include fine-tuned DINOv3 weights. Distributions of those weights must include a copy of the DINOv3 agreement. The optional encoders have their own weight revisions and terms. [DINOv3 agreement, section 1.b.i](dinov3/LICENSE.md) · [Backbone weights](BACKBONES.md#pretrained-weight-revisions)
