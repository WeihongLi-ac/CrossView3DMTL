"""Unified 3D-aware multi-task model for two to four calibrated views."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .cvm import CrossViewModule
from .heads import MultiscaleFuseHeadUp
from .mono_encoder import load_feature_encoder
from ..config import BACKBONE_SIZES

SAK_TASKS = {
    "segmentation": "semseg",
    "normal": "normals",
    "saliency": "sal",
    "awareness_depth": "3d_aware_depth",
}


class ThreeDAwareMTL(nn.Module):
    def __init__(self, config, feature_encoder=None):
        super().__init__()
        if config.vit_type not in BACKBONE_SIZES.get(config.pretrained_type, ()):
            raise ValueError(
                f"Unsupported encoder: {config.pretrained_type} {config.vit_type}"
            )
        if config.use_sak_distill_loss and config.pretrained_type != "sak":
            raise ValueError("Distillation requires the SAK encoder")
        if (
            config.num_scales,
            config.feature_channels,
            config.upsample_factor,
            config.lowest_feature_resolution,
        ) != (1, 128, 4, 8):
            raise ValueError(
                "CvM requires one scale, 128 channels, upsample factor 4, resolution 8"
            )
        self.config = config
        self.segmentation_class = config.segmentation_class
        # Seeded training initializes the two encoders before the CvM upsamplers.
        cvm_features = CrossViewModule.build_feature_modules(config)
        channels = {"vitb": 768, "vitl": 1024}[config.vit_type]
        specifications = [
            ("depth", config.mtl_depth, 1),
            ("segmentation", config.mtl_segmentation, config.segmentation_class),
            ("edge", config.mtl_edge, 1),
            ("normal", config.mtl_normal, 3),
            ("human_parts", config.mtl_human_parts, 7),
            ("saliency", config.mtl_saliency, 2),
            ("awareness_depth", config.threeD_aware_branch, 1),
        ]
        tasks = [
            SAK_TASKS.get(task, task) for task, enabled, _ in specifications if enabled
        ]
        encoder = (
            feature_encoder
            if feature_encoder is not None
            else load_feature_encoder(config, tasks)
        )
        projection = None
        if config.pretrained_type == "vggt":
            projection = nn.ModuleList(nn.Conv2d(2048, channels, 1) for _ in range(4))
        self.cvm = CrossViewModule(config, cvm_features)
        self.feature_encoder = encoder
        if config.pretrained_type != "sak" or feature_encoder is not None:
            self.feature_encoder.eval()
        if projection is not None:
            self.vggt_feat_proj = projection
        self.heads = nn.ModuleDict(
            {
                task: MultiscaleFuseHeadUp(
                    config.image_size,
                    channels,
                    channels + config.feature_channels + config.num_depth_candidates,
                    classes,
                )
                for task, enabled, classes in specifications
                if enabled
            }
        )
        if not self.heads:
            raise ValueError("At least one prediction head must be enabled")

    def _image_features(self, images):
        batch, views, _, height, width = images.shape
        kind = self.config.pretrained_type
        indices = [4, 11, 17, 23] if self.config.vit_type == "vitl" else [2, 5, 8, 11]
        if kind in ("vggt", "da3"):
            if kind == "vggt":
                tokens, patch_start = self.feature_encoder(images)
                layers = [tokens[index][:, :, patch_start:] for index in indices]
            else:
                _, layers = self.feature_encoder(
                    images,
                    cam_token=None,
                    export_feat_layers=indices,
                    ref_view_strategy="saddle_balanced",
                )
            # CvM stacks all reference frames before all target frames.
            maps = []
            for layer in layers:
                tokens = layer.transpose(0, 1).flatten(0, 1)
                maps.append(
                    tokens.transpose(1, 2).reshape(
                        batch * views, -1, height // 14, width // 14
                    )
                )
            if kind == "vggt":
                maps = [
                    project(feat) for project, feat in zip(self.vggt_feat_proj, maps)
                ]
            return maps, None

        frames = images.transpose(0, 1).flatten(0, 1)
        if kind == "dinov3":
            features = self.feature_encoder.get_intermediate_layers(
                frames, n=indices, reshape=True, norm=True
            )
        elif kind == "radio":
            _, features = self.feature_encoder.forward_intermediates(
                frames, indices=indices
            )
        elif (
            self.config.use_sak_distill_loss
            and self.training
            and torch.is_grad_enabled()
        ):
            return self.feature_encoder.forward_features(
                frames, return_distill_loss=True
            )
        else:
            features = self.feature_encoder.forward_features(frames)
        return features, None

    def forward(
        self,
        images,
        intrinsics,
        extrinsics=None,
        *,
        relative_pose=None,
        min_depth=0.0001,
        max_depth=10.0,
        pred_inverse_depth=False,
        attn_splits=2,
        local_mv_match=None,
        attn_type="swin",
    ):
        """Return task tensors [B,V,...], using metric depth bounds.

        images: [B,V,3,H,W]; intrinsics: [B,V,3,3]; extrinsics: camera-to-world
        [B,V,4,4]. For two views, relative_pose [B,4,4] may replace extrinsics.
        """
        if images.ndim != 5 or images.shape[2] != 3:
            raise ValueError("Expected images [B,V,3,H,W]")
        batch, views = images.shape[:2]
        if not 2 <= views <= 4:
            raise ValueError("ThreeDAwareMTL supports 2-4 input views")
        if tuple(images.shape[-2:]) != tuple(self.config.image_size):
            raise ValueError(
                "Image resolution must match the configured head resolution"
            )
        if intrinsics.shape != (batch, views, 3, 3):
            raise ValueError("Expected intrinsics [B,V,3,3]")
        if not torch.allclose(
            intrinsics, intrinsics[:, :1].expand_as(intrinsics), atol=1e-4, rtol=1e-5
        ):
            raise ValueError("The cross-view warper requires equal per-view intrinsics")
        if relative_pose is not None and (
            views != 2 or relative_pose.shape != (batch, 4, 4)
        ):
            raise ValueError(
                "relative_pose is supported only for two views, shape [B,4,4]"
            )
        if extrinsics is None and relative_pose is None:
            raise ValueError("Camera extrinsics or two-view relative_pose are required")
        if extrinsics is not None and extrinsics.shape != (batch, views, 4, 4):
            raise ValueError("Expected camera-to-world extrinsics [B,V,4,4]")
        if not 0 < min_depth < max_depth:
            raise ValueError(
                "Metric depth bounds must satisfy 0 < min_depth < max_depth"
            )
        if views > 2 and local_mv_match is not None and not 1 <= local_mv_match < views:
            raise ValueError(
                "local_mv_match must be positive and less than the view count"
            )
        if attn_splits < 1:
            raise ValueError("attn_splits must be positive")
        start, end = (
            (1 / max_depth, 1 / min_depth)
            if pred_inverse_depth
            else (max_depth, min_depth)
        )
        recompute = views > 2 and self.training and torch.is_grad_enabled()
        cvm_args = (
            images,
            intrinsics,
            extrinsics,
            start,
            end,
            attn_splits,
            relative_pose,
            local_mv_match,
            attn_type,
        )
        if recompute:
            cost, cross_view = checkpoint(self.cvm, *cvm_args, use_reentrant=False)
        else:
            cost, cross_view = self.cvm(*cvm_args)
        features, distill_loss = self._image_features(images)
        predictions = {}
        for task, head in self.heads.items():
            inputs = (
                features[SAK_TASKS.get(task, task)]
                if isinstance(features, dict)
                else features
            )
            value = head(
                inputs,
                cost,
                cross_view,
                recompute_fusion=recompute,
            )
            value = F.interpolate(
                value, images.shape[-2:], mode="bilinear", align_corners=False
            )
            if task in ("depth", "awareness_depth"):
                value = value.squeeze(1)
                if pred_inverse_depth:
                    value = 1.0 / value
            value = (
                value.reshape(views, batch, *value.shape[1:])
                .transpose(0, 1)
                .contiguous()
            )
            predictions[task] = value
        if distill_loss is not None:
            predictions["distill_loss_dict"] = distill_loss
        return predictions
