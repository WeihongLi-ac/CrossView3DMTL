import math
from training.paired_views import forward_labeled
import torch
import torch.nn.functional as F
import numpy as np
from .dataloader.depth import augmentation as transforms
from .dataloader.depth.datasets import NYUDv2Dataset, PASCALContext_Dataset
from .loss.depth_loss import compute_errors_eval
from .loss.edge_loss import edge_loss_func
from tqdm import tqdm

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def smooth_normal_post(normal, grad_mag=None, k=5, iters=1, edge_thresh=0.4, dilate=3):
    """Smooth normals within regions separated by strong depth gradients."""
    assert k % 2 == 1
    n = normal.unsqueeze(0)
    for _ in range(iters):
        n_blur = F.avg_pool2d(n, kernel_size=k, stride=1, padding=k // 2)
        if grad_mag is not None:
            edge = (grad_mag > edge_thresh).float().unsqueeze(0).unsqueeze(0)
            if dilate is not None and dilate > 1:
                edge = F.max_pool2d(
                    edge, kernel_size=dilate, stride=1, padding=dilate // 2
                )
            w = 1.0 - edge
            n = w * n_blur + (1.0 - w) * n
        else:
            n = n_blur
        n = F.normalize(n, p=2, dim=1, eps=1e-06)
    return n.squeeze(0)


def joint_bilateral_smooth_normal(
    normal,
    depth,
    valid_mask=None,
    k=5,
    sigma_s=2.0,
    sigma_d=0.05,
    sigma_a=0.2,
    iters=1,
    grad_mag=None,
    edge_thresh=0.4,
    edge_dilate=3,
):
    assert k % 2 == 1
    H, W = (depth.shape[-2], depth.shape[-1])
    n = normal.unsqueeze(0)
    d = depth.unsqueeze(0).unsqueeze(0)
    r = k // 2
    yy, xx = torch.meshgrid(
        torch.arange(-r, r + 1, device=depth.device),
        torch.arange(-r, r + 1, device=depth.device),
        indexing="ij",
    )
    spatial = torch.exp(-(xx**2 + yy**2) / (2.0 * sigma_s**2)).reshape(1, k * k, 1)
    if valid_mask is not None:
        v = valid_mask.float().unsqueeze(0).unsqueeze(0)
    if grad_mag is not None:
        edge = (grad_mag > edge_thresh).float().unsqueeze(0).unsqueeze(0)
        if edge_dilate is not None and edge_dilate > 1:
            edge = F.max_pool2d(
                edge, kernel_size=edge_dilate, stride=1, padding=edge_dilate // 2
            )
        protect_w = 1.0 - edge
    else:
        protect_w = None
    for _ in range(iters):
        n_patch = F.unfold(n, kernel_size=k, padding=r)
        n_patch = n_patch.view(1, 3, k * k, H * W)
        d_patch = F.unfold(d, kernel_size=k, padding=r)
        d_patch = d_patch.view(1, k * k, H * W)
        d_center = d.view(1, 1, H * W)
        dw = torch.exp(-((d_patch - d_center) ** 2) / (2.0 * sigma_d**2))
        n_center = n.view(1, 3, H * W).unsqueeze(2)
        dot = (n_patch * n_center).sum(dim=1).clamp(-1.0, 1.0)
        aw = torch.exp(-(1.0 - dot).clamp(min=0.0) / (sigma_a + 1e-06))
        w = spatial * dw * aw
        if valid_mask is not None:
            v_patch = F.unfold(v, kernel_size=k, padding=r).view(1, k * k, H * W)
            w = w * v_patch
        wsum = w.sum(dim=1, keepdim=True) + 1e-06
        w = w / wsum
        n_new = (n_patch * w.unsqueeze(1)).sum(dim=2)
        n_new = n_new.view(1, 3, H, W)
        n_new = F.normalize(n_new, p=2, dim=1, eps=1e-06)
        if protect_w is not None:
            n = protect_w * n_new + (1.0 - protect_w) * n
            n = F.normalize(n, p=2, dim=1, eps=1e-06)
        else:
            n = n_new
    return n.squeeze(0)


def depth_to_normal_via_gradient(depth, valid_mask=None, fx=None, fy=None):
    """Estimate reference-view normals from metric depth and return the valid pixels."""
    if depth.dim() == 2:
        depth_2d = depth
    elif depth.dim() == 3:
        depth_2d = depth.squeeze(0) if depth.shape[0] == 1 else depth[0]
    elif depth.dim() == 4:
        depth_2d = depth.squeeze(0).squeeze(0)
    else:
        raise ValueError(f"Unexpected depth shape: {depth.shape}")
    depth_bchw = depth_2d.unsqueeze(0).unsqueeze(0)
    depth_blur = F.avg_pool2d(depth_bchw, kernel_size=3, stride=1, padding=1)
    depth_2d = depth_blur.squeeze(0).squeeze(0)
    sobel_x = (
        torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=depth.dtype, device=depth.device
        ).view(1, 1, 3, 3)
        / 8.0
    )
    sobel_y = (
        torch.tensor(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=depth.dtype, device=depth.device
        ).view(1, 1, 3, 3)
        / 8.0
    )
    depth_pad = F.pad(
        depth_2d.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="replicate"
    )
    dz_dx = F.conv2d(depth_pad, sobel_x).squeeze()
    dz_dy = F.conv2d(depth_pad, sobel_y).squeeze()
    if fx is not None and fy is not None:
        dz_dx = dz_dx * fx
        dz_dy = dz_dy * fy
    normal = torch.stack([-dz_dx, -dz_dy, torch.ones_like(dz_dx)], dim=0)
    normal = F.normalize(normal, p=2, dim=0, eps=1e-06)
    if fx is not None and fy is not None:
        if normal[2].mean() < 0:
            normal = -normal
    grad_mag = torch.sqrt(dz_dx**2 + dz_dy**2)
    grad_valid = grad_mag < 0.5
    normal = smooth_normal_post(
        normal, grad_mag=grad_mag, k=5, iters=2, edge_thresh=0.4, dilate=3
    )
    valid_2d = (
        valid_mask.reshape(-1, *depth_2d.shape)[0] if valid_mask is not None else None
    )
    gm = grad_mag[valid_2d] if valid_2d is not None else grad_mag
    if gm.numel() == 0:
        return normal, torch.zeros_like(valid_mask, dtype=torch.bool)
    edge_thresh = torch.quantile(gm, 0.9).item()
    edge_thresh = 0.6 * edge_thresh
    normal = joint_bilateral_smooth_normal(
        normal,
        depth_2d,
        valid_mask=valid_2d,
        k=5,
        iters=1,
        sigma_s=2.0,
        sigma_d=0.05,
        sigma_a=0.2,
        grad_mag=grad_mag,
        edge_thresh=edge_thresh,
        edge_dilate=3,
    )
    if valid_mask is not None:
        valid = valid_mask & grad_valid
    else:
        valid = grad_valid
    return (normal, valid)


def normalize_tensor(input_tensor, dim):
    norm = torch.norm(input_tensor, p="fro", dim=dim, keepdim=True)
    zero_mask = norm == 0
    norm[zero_mask] = 1
    out = input_tensor.div(norm)
    out[zero_mask.expand_as(out)] = 0
    return out


class EdgeMetrics:
    """Accumulate balanced BCE and pixel-level F-scores for the reference view."""

    def __init__(self, device):
        self.thresholds = torch.linspace(0.01, 0.99, 99, device=device)
        self.positive_bins = torch.zeros(100, dtype=torch.int64, device=device)
        self.negative_bins = torch.zeros_like(self.positive_bins)
        self.loss_sum = 0.0
        self.count = 0

    def update(self, logits, target, valid):
        valid = valid.bool() & (target != 255)
        labels = target[valid].bool()
        count = labels.numel()
        if count == 0:
            return
        self.count += count
        self.loss_sum += edge_loss_func([logits], target, valid).item() * count
        probabilities = logits.squeeze(1)[valid].sigmoid()
        # Each bin counts how many of the thresholds a pixel reached.
        bins = torch.bucketize(probabilities, self.thresholds, right=True)
        self.positive_bins += torch.bincount(
            bins[labels], minlength=len(self.positive_bins)
        )
        self.negative_bins += torch.bincount(
            bins[~labels], minlength=len(self.negative_bins)
        )

    def results(self):
        true_pos = self.positive_bins[1:].flip(0).cumsum(0).flip(0).double()
        false_pos = self.negative_bins[1:].flip(0).cumsum(0).flip(0).double()
        false_neg = self.positive_bins.sum() - true_pos
        score = 2 * true_pos / (2 * true_pos + false_pos + false_neg).clamp_min(1)
        best = score.argmax()
        return {
            "odsF": score[best].item(),
            "odsF_thr": self.thresholds[best].item(),
            "edge_loss": self.loss_sum / max(self.count, 1),
        }


def update_iou(intersection, union, prediction, target, valid):
    classes = len(intersection)
    target = target[valid].long()
    prediction = prediction[valid].long()
    matched = torch.bincount(target[target == prediction], minlength=classes)
    intersection += matched
    union += (
        torch.bincount(target, minlength=classes)
        + torch.bincount(prediction, minlength=classes)
        - matched
    )


@torch.no_grad()
def validate_nyudv2(
    model,
    *,
    inference_size=None,
    number_of_frames=2,
    attn_type="swin",
    attn_splits=2,
    eval_min_depth=0.0,
    eval_max_depth=10,
    min_depth=1e-5,
    max_depth=10,
    num_classes=40,
    mtl_edge=False,
    mtl_normal=False,
    pred_inverse_depth=True,
):
    model.eval()
    device = next(model.parameters()).device
    if inference_size is None:
        inference_size = (448, 576)
    print(f"Inference size set to: {inference_size}")
    val_transform_list = [
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        transforms.PadToSizeMTL(
            size=inference_size, anchor="center", adjust_intrinsics=True
        ),
        transforms.ToTensor(),
    ]
    val_transform = transforms.Compose(val_transform_list)
    val_dataset = NYUDv2Dataset(transforms=val_transform, mode="test")
    num_samples = len(val_dataset)
    print("=> %d samples found in the validation set" % num_samples)
    error_names = ["abs_rel", "sq_rel", "rmse", "rmse_log", "a1", "a2", "a3"]
    error_sum = [0.0] * len(error_names)
    seg_inter = torch.zeros(num_classes, dtype=torch.float64, device=device)
    seg_union = torch.zeros(num_classes, dtype=torch.float64, device=device)
    valid_pixels = 0
    if mtl_edge:
        edges = EdgeMetrics(device)
    if mtl_normal:
        normal_sum_deg = 0.0
        normal_total = 0
        depth_normal_sum_deg = 0.0
        depth_normal_total = 0
        dnc_sum_deg = 0.0
        dnc_total = 0
        dnc_1125 = 0
        dnc_225 = 0
        dnc_30 = 0
        gt_depth_normal_sum_deg = 0.0
        gt_depth_normal_total = 0
        gt_dnc_sum_deg = 0.0
        gt_dnc_total = 0
        gt_dnc_1125 = 0
        gt_dnc_225 = 0
        gt_dnc_30 = 0
    for sample in tqdm(val_dataset, desc="Evaluating"):
        img_ref = sample["img_ref"].to(device).unsqueeze(0)
        img_tgt = sample["img_tgt"].to(device).unsqueeze(0)
        intrinsics = sample["intrinsics"].to(device).unsqueeze(0)
        pose = sample["pose"].to(device).unsqueeze(0)
        gt_depth = sample["depth"].to(device)
        if mtl_edge:
            edge_gt = sample["edge"].to(device).unsqueeze(0)
            valid_edge_mask = sample["valid_edge"].to(device).unsqueeze(0)
        depth_mask = (
            (gt_depth > 0) & (gt_depth >= eval_min_depth) & (gt_depth <= eval_max_depth)
        )
        preds = forward_labeled(
            model,
            img_ref,
            img_tgt,
            intrinsics,
            pose,
            number_of_frames=number_of_frames,
            min_depth=min_depth,
            max_depth=max_depth,
            pred_inverse_depth=pred_inverse_depth,
            attn_type=attn_type,
            attn_splits=attn_splits,
        )
        pred_depth = preds["depth"][0]
        seg_logits = preds["segmentation"][0]
        pred_seg = seg_logits[0].argmax(dim=0)
        gt_seg = sample["segmentation"].to(device)
        valid_seg_mask = sample["valid_segmentation"].to(device).bool() & (
            gt_seg != 255
        )
        if mtl_edge:
            edges.update(preds["edge"][:, 0], edge_gt, valid_edge_mask)
        if mtl_normal:
            p = preds["normal"][0, 0]
            p = normalize_tensor(p, dim=0)
            gt_n = sample["surface_normal"].to(device)
            gt_n = gt_n.permute(2, 0, 1)
            valid_n = sample["valid_surface_normal"].to(device)
            gt_n = normalize_tensor(gt_n, dim=0)
            diff = p - gt_n
            summ = p + gt_n
            d1 = torch.norm(diff, dim=0)
            d2 = torch.norm(summ, dim=0)
            theta = 2.0 * torch.atan2(d1, d2)
            theta_deg = torch.rad2deg(theta)
            valid_n = valid_n.bool()
            vals = theta_deg[valid_n]
            normal_sum_deg += vals.sum().item()
            normal_total += vals.numel()
            pred_d = preds["depth"][0, :1]
            depth_derived_normal, depth_valid_new = depth_to_normal_via_gradient(
                pred_d,
                valid_mask=pred_d > 0,
                fx=intrinsics[0, 0, 0],
                fy=intrinsics[0, 1, 1],
            )
            depth_derived_normal_norm = normalize_tensor(depth_derived_normal, dim=0)
            diff_dn = depth_derived_normal_norm - gt_n
            summ_dn = depth_derived_normal_norm + gt_n
            d1_dn = torch.norm(diff_dn, dim=0)
            d2_dn = torch.norm(summ_dn, dim=0)
            theta_dn = 2.0 * torch.atan2(d1_dn, d2_dn)
            theta_deg_dn = torch.rad2deg(theta_dn)
            vals_dn = theta_deg_dn[valid_n]
            depth_normal_sum_deg += vals_dn.sum().item()
            depth_normal_total += vals_dn.numel()
            dot = (depth_derived_normal * p).sum(dim=0).clamp(-1.0 + 1e-06, 1.0 - 1e-06)
            ang = torch.acos(torch.abs(dot)) * (180.0 / math.pi)
            valid_dnc = valid_n.bool() & depth_valid_new[0]
            vals_dnc = ang[valid_dnc]
            dnc_sum_deg += vals_dnc.sum().item()
            dnc_total += vals_dnc.numel()
            dnc_1125 += (vals_dnc < 11.25).sum().item()
            dnc_225 += (vals_dnc < 22.5).sum().item()
            dnc_30 += (vals_dnc < 30.0).sum().item()
            gt_d = sample["depth"].to(device)
            if gt_d.dim() == 2:
                gt_d = gt_d.unsqueeze(0)
            gt_depth_derived_normal, gt_depth_valid_new = depth_to_normal_via_gradient(
                gt_d,
                valid_mask=depth_mask.unsqueeze(0),
                fx=intrinsics[0, 0, 0],
                fy=intrinsics[0, 1, 1],
            )
            gt_depth_derived_normal_norm = normalize_tensor(
                gt_depth_derived_normal, dim=0
            )
            diff_gt_dn = gt_depth_derived_normal_norm - gt_n
            summ_gt_dn = gt_depth_derived_normal_norm + gt_n
            d1_gt_dn = torch.norm(diff_gt_dn, dim=0)
            d2_gt_dn = torch.norm(summ_gt_dn, dim=0)
            theta_gt_dn = 2.0 * torch.atan2(d1_gt_dn, d2_gt_dn)
            theta_deg_gt_dn = torch.rad2deg(theta_gt_dn)
            vals_gt_dn = theta_deg_gt_dn[valid_n & depth_mask & gt_depth_valid_new[0]]
            gt_depth_normal_sum_deg += vals_gt_dn.sum().item()
            gt_depth_normal_total += vals_gt_dn.numel()
            dot_gt = (
                (gt_depth_derived_normal * p)
                .sum(dim=0)
                .clamp(-1.0 + 1e-06, 1.0 - 1e-06)
            )
            ang_gt = torch.acos(torch.abs(dot_gt)) * (180.0 / math.pi)
            valid_gt_dnc = valid_n.bool() & gt_depth_valid_new[0] & depth_mask
            vals_gt_dnc = ang_gt[valid_gt_dnc]
            gt_dnc_sum_deg += vals_gt_dnc.sum().item()
            gt_dnc_total += vals_gt_dnc.numel()
            gt_dnc_1125 += (vals_gt_dnc < 11.25).sum().item()
            gt_dnc_225 += (vals_gt_dnc < 22.5).sum().item()
            gt_dnc_30 += (vals_gt_dnc < 30.0).sum().item()
        if depth_mask.any():
            gt = gt_depth[depth_mask].cpu().numpy()
            pred = pred_depth[0][depth_mask].clamp_min(1e-9).cpu().numpy()
            valid_pixels += gt.size
            error_sum = [
                a + b for a, b in zip(error_sum, compute_errors_eval(gt, pred))
            ]
        update_iou(seg_inter, seg_union, pred_seg, gt_seg, valid_seg_mask)
    if not valid_pixels:
        raise ValueError(
            f"No valid depth pixels in the evaluation interval [{eval_min_depth}, {eval_max_depth}]"
        )
    error_mean = [error / valid_pixels for error in error_sum]
    results = dict(zip(error_names, error_mean))
    results["rmse"] = np.sqrt(results["rmse"])
    results["rmse_log"] = np.sqrt(results["rmse_log"])
    results["mIoU"] = (seg_inter / seg_union.clamp_min(1)).mean().item()
    if mtl_edge:
        results.update(edges.results())
    if mtl_normal:
        mean_ang = normal_sum_deg / max(normal_total, 1)
        results["normal_mae"] = mean_ang
        depth_normal_mae = depth_normal_sum_deg / max(depth_normal_total, 1)
        results["depth_normal_mae"] = depth_normal_mae
        results["dnc_mae"] = dnc_sum_deg / max(dnc_total, 1)
        results["dnc_a1"] = dnc_1125 / max(dnc_total, 1)
        results["dnc_a2"] = dnc_225 / max(dnc_total, 1)
        results["dnc_a3"] = dnc_30 / max(dnc_total, 1)
        gt_depth_normal_mae = gt_depth_normal_sum_deg / max(gt_depth_normal_total, 1)
        results["gt_depth_normal_mae"] = gt_depth_normal_mae
        results["gt_dnc_mae"] = gt_dnc_sum_deg / max(gt_dnc_total, 1)
        results["gt_dnc_a1"] = gt_dnc_1125 / max(gt_dnc_total, 1)
        results["gt_dnc_a2"] = gt_dnc_225 / max(gt_dnc_total, 1)
        results["gt_dnc_a3"] = gt_dnc_30 / max(gt_dnc_total, 1)
    return results


@torch.no_grad()
def validate_pascal(
    model,
    *,
    inference_size=None,
    number_of_frames=2,
    attn_type="swin",
    attn_splits=2,
    min_depth=1e-5,
    max_depth=10,
    num_classes=21,
    mtl_edge=False,
    mtl_normal=False,
    mtl_saliency=False,
    mtl_human_parts=False,
    pred_inverse_depth=True,
    batch_size=4,
    num_workers=4,
):
    model.eval()
    device = next(model.parameters()).device
    val_transform_list = [
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        transforms.PadToSizeMTL(
            size=inference_size or (512, 512), anchor="center", adjust_intrinsics=True
        ),
        transforms.ToTensor(),
    ]
    val_transform = transforms.Compose(val_transform_list)
    val_dataset = PASCALContext_Dataset(transform=val_transform, train=False)
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )
    num_samples = len(val_dataset)
    print("=> %d samples found in the validation set" % num_samples)
    seg_inter = torch.zeros(num_classes, dtype=torch.float64, device=device)
    seg_union = torch.zeros(num_classes, dtype=torch.float64, device=device)
    if mtl_edge:
        edges = EdgeMetrics(device)
    if mtl_normal:
        normal_sum_deg = 0.0
        normal_total = 0
    if mtl_human_parts:
        n_parts = 7
        tp_human_parts = [0] * n_parts
        fp_human_parts = [0] * n_parts
        fn_human_parts = [0] * n_parts
    if mtl_saliency:
        threshold_step = 0.05
        beta = 0.3
        sal_thresholds = torch.arange(threshold_step, 1, threshold_step)
        sal_true_positives = torch.zeros(len(sal_thresholds))
        sal_predicted_positives = torch.zeros(len(sal_thresholds))
        sal_actual_positives = torch.zeros(len(sal_thresholds))
        sal_ious = []
    for batch in tqdm(val_loader, desc="Evaluating"):
        B = batch["img_ref"].shape[0]
        img_ref = batch["img_ref"].to(device)
        img_tgt = batch["img_tgt"].to(device)
        intrinsics = batch["intrinsics"].to(device)
        pose = batch["pose"].to(device)
        preds = forward_labeled(
            model,
            img_ref,
            img_tgt,
            intrinsics,
            pose,
            number_of_frames=number_of_frames,
            min_depth=min_depth,
            max_depth=max_depth,
            pred_inverse_depth=pred_inverse_depth,
            attn_type=attn_type,
            attn_splits=attn_splits,
        )
        segmentation = batch["segmentation"].to(device)
        if segmentation.ndim == 4:
            segmentation = segmentation.squeeze(-1)
        valid_seg_mask = segmentation != 255
        seg_logits = preds["segmentation"][:, 0]
        pred_seg = seg_logits.argmax(dim=1)
        update_iou(seg_inter, seg_union, pred_seg, segmentation, valid_seg_mask)
        if mtl_edge:
            edge_gt = batch["edge"].to(device)
            if edge_gt.ndim == 4:
                edge_gt = edge_gt.squeeze(-1)
            edges.update(preds["edge"][:, 0], edge_gt, edge_gt != 255)
        if mtl_normal:
            gt_n = batch["surface_normal"].to(device)
            gt_n = gt_n.permute(0, 3, 1, 2)
            valid_n = gt_n.pow(2).sum(dim=1, keepdim=False) != 0
            gt_n = F.normalize(gt_n, p=2, dim=1, eps=1e-06)
            p = preds["normal"][:, 0]
            p = F.normalize(p, p=2, dim=1, eps=1e-06)
            diff = p - gt_n
            summ = p + gt_n
            d1 = torch.norm(diff, dim=1)
            d2 = torch.norm(summ, dim=1)
            theta = 2.0 * torch.atan2(d1, d2)
            theta_deg = torch.rad2deg(theta)
            for b in range(B):
                vals = theta_deg[b][valid_n[b]]
                normal_sum_deg += vals.sum().item()
                normal_total += vals.numel()
        if mtl_human_parts:
            human_parts_gt = batch["human_parts"].to(device)
            if human_parts_gt.ndim == 4:
                human_parts_gt = human_parts_gt.squeeze(-1)
            valid_human_parts = human_parts_gt != 255
            human_parts_logits = preds["human_parts"][:, 0]
            pred_human_parts = torch.softmax(human_parts_logits, dim=1)
            pred_human_parts = torch.argmax(pred_human_parts, dim=1)
            for i_part in range(n_parts):
                tmp_gt = human_parts_gt == i_part
                tmp_pred = pred_human_parts == i_part
                tp_human_parts[i_part] += torch.sum(
                    tmp_gt & tmp_pred & valid_human_parts
                ).item()
                fp_human_parts[i_part] += torch.sum(
                    ~tmp_gt & tmp_pred & valid_human_parts
                ).item()
                fn_human_parts[i_part] += torch.sum(
                    tmp_gt & ~tmp_pred & valid_human_parts
                ).item()
        if mtl_saliency:
            saliency_gt = batch["sal"].to(device)
            if saliency_gt.ndim == 4:
                saliency_gt = saliency_gt.squeeze(-1)
            valid_sal = saliency_gt != 255
            saliency_logits = preds["saliency"][:, 0]
            saliency_prob = torch.softmax(saliency_logits, dim=1)
            pred_sal = saliency_prob[:, 1, :, :]
            for b in range(B):
                iou = np.zeros(len(sal_thresholds))
                for idx, thresh in enumerate(sal_thresholds):
                    f_pred = (pred_sal[b] >= thresh).long()
                    f_target = saliency_gt[b].long()
                    valid_b = valid_sal[b]
                    tp_count = torch.sum(
                        (f_pred == 1) & (f_target == 1) & valid_b
                    ).item()
                    pred_pos_count = torch.sum((f_pred == 1) & valid_b).item()
                    actual_pos_count = torch.sum((f_target == 1) & valid_b).item()
                    sal_true_positives[idx] += tp_count
                    sal_predicted_positives[idx] += pred_pos_count
                    sal_actual_positives[idx] += actual_pos_count
                    intersection = tp_count
                    union = pred_pos_count + actual_pos_count - tp_count
                    iou[idx] = intersection / max(union, 1e-08)
                sal_ious.append(iou)
    results = {}
    results["mIoU"] = (seg_inter / seg_union.clamp_min(1)).mean().item()
    if mtl_edge:
        results.update(edges.results())
    if mtl_normal:
        results["normal_mae"] = normal_sum_deg / max(normal_total, 1)
    if mtl_human_parts:
        jac_human_parts = [
            float(tp_human_parts[i])
            / max(
                float(tp_human_parts[i] + fp_human_parts[i] + fn_human_parts[i]), 1e-08
            )
            for i in range(n_parts)
        ]
        results["human_parts_mIoU"] = np.mean(jac_human_parts) * 100
    if mtl_saliency:
        precision = sal_true_positives.float() / (sal_predicted_positives + 1e-08)
        recall = sal_true_positives.float() / (sal_actual_positives + 1e-08)
        fscore = (1 + beta) * precision * recall / (beta * precision + recall + 1e-08)
        fscore[fscore != fscore] = 0
        mIoUs_sal = np.mean(np.array(sal_ious), axis=0)
        results["saliency_maxF"] = fscore.max().item() * 100
        results["saliency_mIoU"] = mIoUs_sal.max() * 100
    return results
