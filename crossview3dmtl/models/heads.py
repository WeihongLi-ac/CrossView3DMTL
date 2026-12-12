"""Multi-task prediction heads."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

BATCHNORM = nn.BatchNorm2d


class MultiscaleFuseHeadUp(nn.Module):
    def __init__(
        self, img_size, in_channels, concat_channels, num_classes, kernel_size=3
    ):
        super().__init__()
        self.opr_size = (img_size[0] // 4, img_size[1] // 4)
        self.up_size = (img_size[0] // 2, img_size[1] // 2)
        self.in_channels = in_channels
        self.embed_dim = in_channels // 4
        self.linears = nn.ModuleList()
        for _ in range(4):
            self.linears.append(nn.Linear(in_channels, self.embed_dim))
        padding = kernel_size // 2
        self.linear_fuse = nn.Sequential(
            nn.Conv2d(
                in_channels, in_channels, kernel_size=kernel_size, padding=padding
            ),
            BATCHNORM(in_channels),
            nn.GELU(),
        )
        self.concat_fuse = nn.Sequential(
            nn.Conv2d(concat_channels, in_channels, 3, 1, 1),
            nn.GroupNorm(8, in_channels),
            nn.GELU(),
        )
        self.last_conv = nn.Conv2d(in_channels, num_classes, kernel_size=1)

    def forward(self, inputs, cost_volume, feature0_mv, *, recompute_fusion=False):
        feas = []
        for i in range(4):
            B, C, H, W = inputs[i].shape
            assert C == self.in_channels, "Input feature dimension mismatch!"
            fea = inputs[i].flatten(2).transpose(1, 2)
            fea = self.linears[i](fea)
            fea = fea.permute(0, 2, 1).reshape(B, self.embed_dim, H, W)
            fea = F.interpolate(
                fea, size=self.opr_size, mode="bilinear", align_corners=False
            )
            feas.append(fea)
        x = self.linear_fuse(torch.cat(feas, dim=1).contiguous())
        if recompute_fusion:
            # Recompute the high-resolution fusion during backward. BatchNorm above runs once.
            return checkpoint(
                self._fuse, x, cost_volume, feature0_mv, use_reentrant=False
            )
        return self._fuse(x, cost_volume, feature0_mv)

    def _fuse(self, x, cost_volume, feature0_mv):
        x = F.interpolate(x, size=self.up_size, mode="bilinear", align_corners=False)
        concat = torch.cat((cost_volume, feature0_mv, x), dim=1)
        x = self.concat_fuse(concat)
        x = self.last_conv(x)
        return x
