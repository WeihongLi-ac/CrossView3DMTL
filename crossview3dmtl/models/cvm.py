"""Cross-view Module with one parameter set for two to four input views."""

import torch
from torch import nn
from .backbone import CNNEncoder
from .transformer import FeatureTransformer
from .mv_transformer import (
    MultiViewFeatureTransformer,
    batch_features,
)
from .matching import compute_cost_volume
from .utils import mv_feature_add_position


class UpX4KeepC(nn.Module):
    def __init__(self, c=1024, groups=32):
        super().__init__()

        def up_block():
            return nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(c, c, 3, padding=1, bias=False),
                nn.GroupNorm(min(groups, c), c),
                nn.SiLU(),
            )

        self.up1 = up_block()
        self.up2 = up_block()

    def forward(self, x):
        x = self.up1(x)
        x = self.up2(x)
        return x


class CrossViewTransformer(MultiViewFeatureTransformer):
    """Share attention weights while retaining the trained two-view batching."""

    def forward(
        self,
        features,
        feature1=None,
        attn_type="swin",
        attn_num_splits=2,
        nn_matrix=None,
    ):
        if feature1 is not None:
            # MV blocks have the same post-norm operations/keys for 3D targets.
            return FeatureTransformer.forward(
                self,
                features,
                feature1,
                attn_type=attn_type,
                attn_num_splits=attn_num_splits,
            )
        if attn_type != "swin":
            raise ValueError("Three- and four-view attention requires swin")
        return super().forward(
            features, attn_num_splits=attn_num_splits, nn_matrix=nn_matrix
        )


class CrossViewModule(nn.Module):
    def __init__(self, config, feature_modules=None):
        super().__init__()
        self.num_depth_candidates = config.num_depth_candidates
        self.feature_channels = config.feature_channels
        self.upsample_factor = config.upsample_factor
        if feature_modules is None:
            feature_modules = self.build_feature_modules(config)
        self.spatial_encoder, self.view_transformer = feature_modules
        self.cost_volume_upsampler = UpX4KeepC(c=config.num_depth_candidates)
        self.feature_upsampler = UpX4KeepC(c=config.feature_channels)

    @staticmethod
    def build_feature_modules(config):
        spatial = CNNEncoder(
            output_dim=config.feature_channels,
            num_output_scales=1,
            downsample_factor=config.upsample_factor,
            lowest_scale=config.lowest_feature_resolution,
            return_all_scales=True,
        )
        transformer = CrossViewTransformer(
            num_layers=config.num_transformer_layers,
            d_model=config.feature_channels,
            nhead=config.num_head,
            ffn_dim_expansion=config.ffn_dim_expansion,
        )
        return spatial, transformer

    def forward(
        self,
        images,
        intrinsics,
        extrinsics,
        depth_start,
        depth_end,
        attn_splits=2,
        relative_pose=None,
        local_mv_match=None,
        attn_type="swin",
    ):
        batch, views = images.shape[:2]
        frames = images.transpose(0, 1).flatten(0, 1)
        features = self.spatial_encoder(frames)[-1]
        positioned = mv_feature_add_position(
            features, attn_splits, self.feature_channels
        )
        inputs = list(positioned.chunk(views))
        neighbors = None
        if views == 2:
            outputs = self.view_transformer(
                *inputs, attn_num_splits=attn_splits, attn_type=attn_type
            )
            if relative_pose is None:
                relative_pose = torch.linalg.inv(extrinsics[:, 1]) @ extrinsics[:, 0]
            poses = torch.cat((relative_pose, torch.inverse(relative_pose))).unsqueeze(
                1
            )
        else:
            if local_mv_match is not None and local_mv_match < views - 1:
                # Keep the reference first even when multiple cameras share a position.
                positions = extrinsics[:, :, :3, 3].detach()
                distances = torch.cdist(positions, positions)
                distances.diagonal(dim1=1, dim2=2).fill_(-1)
                neighbors = distances.argsort(dim=2)[:, :, : local_mv_match + 1]
            outputs = self.view_transformer(
                inputs,
                attn_num_splits=attn_splits,
                attn_type=attn_type,
                nn_matrix=neighbors,
            )
            ref_pose, source_poses = batch_features(
                list(extrinsics.unbind(1)), neighbors
            )
            poses = torch.linalg.inv(source_poses) @ ref_pose.unsqueeze(1)

        reference, sources = batch_features(list(outputs), neighbors)
        k = intrinsics[:, 0].clone()
        k[:, :2] /= self.upsample_factor
        k = k.repeat(views, 1, 1)
        height, width = reference.shape[-2:]
        planes = torch.linspace(
            depth_start, depth_end, self.num_depth_candidates
        ).type_as(reference)
        planes = planes.view(1, -1, 1, 1).expand(views * batch, -1, height, width)
        costs = [
            compute_cost_volume(
                reference,
                source.contiguous(),
                k,
                pose.contiguous(),
                planes,
                grid_sample_disable_cudnn=False,
                depth_chunk_size=16,
                spatial_chunk_size=16,
            )
            for source, pose in zip(sources.unbind(1), poses.unbind(1))
        ]
        cost = costs[0] if len(costs) == 1 else torch.stack(costs).mean(0)
        return self.cost_volume_upsampler(cost), self.feature_upsampler(reference)
