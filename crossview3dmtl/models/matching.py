import torch
import torch.nn.functional as F

from .geometry import coords_grid


def compute_cost_volume(
    feature0,
    feature1,
    intrinsics,
    pose,
    depth_candidates,
    clamp_min_depth=1e-3,
    grid_sample_disable_cudnn=False,
    depth_chunk_size=8,
    spatial_chunk_size=None,
):
    """
    Chunk both depth and spatial dimensions.
    """

    b, c, h, w = feature0.size()
    d = depth_candidates.size(1)

    # Optionally split the image into horizontal bands.
    if spatial_chunk_size is None:
        spatial_chunk_size = h

    feature0_norm = feature0 / (c**0.5)
    cost_volume = torch.empty(b, d, h, w, device=feature0.device, dtype=feature0.dtype)

    with torch.no_grad():
        grid = coords_grid(b, h, w, homogeneous=True, device=depth_candidates.device)
        inv_K_grid = torch.inverse(intrinsics).bmm(grid.view(b, 3, -1))
        rotated_points = torch.bmm(pose[:, :3, :3], inv_K_grid).view(
            b, 3, h, w
        )  # [B, 3, H, W]
        translation = pose[:, :3, -1:]

    # Iterate over depth chunks.
    for d_i in range(0, d, depth_chunk_size):
        d_end = min(d_i + depth_chunk_size, d)
        depth_chunk = depth_candidates[:, d_i:d_end]  # [B, D_chunk, H, W]
        d_chunk = d_end - d_i

        # Iterate over spatial bands.
        for h_i in range(0, h, spatial_chunk_size):
            h_end = min(h_i + spatial_chunk_size, h)
            h_chunk = h_end - h_i

            with torch.no_grad():
                # Select this spatial band.
                rotated_chunk = rotated_points[:, :, h_i:h_end, :]  # [B, 3, H_chunk, W]
                depth_slice = depth_chunk[
                    :, :, h_i:h_end, :
                ]  # [B, D_chunk, H_chunk, W]

                # Align ray and depth dimensions for broadcasting.
                # rotated_chunk: [B, 3, H_chunk, W] -> [B, 3, 1, H_chunk*W]
                # depth_slice: [B, D_chunk, H_chunk, W] -> [B, 1, D_chunk, H_chunk*W]
                rotated_flat = rotated_chunk.view(
                    b, 3, 1, h_chunk * w
                )  # [B, 3, 1, H_chunk*W]
                depth_flat = depth_slice.view(
                    b, 1, d_chunk, h_chunk * w
                )  # [B, 1, D_chunk, H_chunk*W]

                # Back-project candidate depths along the transformed rays.
                points_3d = rotated_flat * depth_flat  # [B, 3, D_chunk, H_chunk*W]
                points_3d = points_3d + translation.unsqueeze(
                    -1
                )  # [B, 3, D_chunk, H_chunk*W]

                # Project into source pixels.
                points_2d = torch.bmm(intrinsics, points_3d.view(b, 3, -1)).view(
                    b, 3, d_chunk, h_chunk, w
                )  # [B, 3, D_chunk, H_chunk, W]

                z = points_2d[:, 2:3].clamp(min=clamp_min_depth)
                x_norm = 2 * points_2d[:, 0:1] / z / (w - 1) - 1
                y_norm = 2 * points_2d[:, 1:2] / z / (h - 1) - 1
                grid_chunk = (
                    torch.cat([x_norm, y_norm], dim=1)
                    .permute(0, 2, 3, 4, 1)
                    .contiguous()
                )

            with torch.backends.cudnn.flags(enabled=not grid_sample_disable_cudnn):
                warped_chunk = F.grid_sample(
                    feature1,
                    grid_chunk.view(b, d_chunk * h_chunk, w, 2),
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=True,
                ).view(b, c, d_chunk, h_chunk, w)

            # Match reference features within this spatial band.
            feature0_chunk = feature0_norm[:, :, h_i:h_end, :]  # [B, C, H_chunk, W]
            cost_volume[:, d_i:d_end, h_i:h_end, :] = (
                feature0_chunk.unsqueeze(2)
                * warped_chunk  # [B, C, 1, H_chunk, W] * [B, C, D_chunk, H_chunk, W]
            ).sum(1)  # [B, D_chunk, H_chunk, W]

            del points_3d, points_2d, grid_chunk, warped_chunk

    return cost_volume
