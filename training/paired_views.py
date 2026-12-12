"""Pack labeled images and calibrated video frames for the shared model."""

import torch


def video_view_keys(view):
    """Sample fields containing the RGB image, depth and validity mask for a view."""
    if view == 0:
        return "mv_img_ref", "mv_depth", "mv_valid"
    suffix = "tgt" if view == 1 else f"tgt_{view}"
    return f"mv_img_{suffix}", f"mv_depth_{suffix}", f"mv_valid_{suffix}"


def forward_pair(model, reference, target, intrinsics, pose, **options):
    images = torch.stack((reference, target), dim=1)
    cameras = intrinsics[:, None].expand(-1, 2, -1, -1)
    return model(images, cameras, relative_pose=pose, **options)


def forward_labeled(
    model,
    reference,
    target,
    intrinsics,
    pose,
    *,
    number_of_frames=2,
    extra_images=None,
    **options,
):
    if number_of_frames == 2:
        return forward_pair(model, reference, target, intrinsics, pose, **options)
    # Each labeled example comes from one camera, with identity relative poses.
    if extra_images is None:
        extra_images = [target] * (number_of_frames - 2)
    images = torch.stack((reference, target, *extra_images), dim=1)
    cameras = intrinsics[:, None].expand(-1, number_of_frames, -1, -1)
    extrinsics = pose[:, None].expand(-1, number_of_frames, -1, -1)
    return model(images, cameras, extrinsics, **options)
