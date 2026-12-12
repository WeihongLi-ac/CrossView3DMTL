import numpy as np


def compute_errors_eval(gt, pred):
    """Computation of error metrics between predicted and ground truth depths"""
    thresh = np.maximum(gt / pred, pred / gt)
    a1 = (thresh < 1.25).sum()
    a2 = (thresh < 1.25**2).sum()
    a3 = (thresh < 1.25**3).sum()
    rmse = (gt - pred) ** 2
    rmse = rmse.sum()
    rmse_log = (np.log(gt) - np.log(pred)) ** 2
    rmse_log = rmse_log.sum()
    abs_rel = np.sum(np.abs(gt - pred) / gt)
    sq_rel = np.sum((gt - pred) ** 2 / gt)
    return (abs_rel, sq_rel, rmse, rmse_log, a1, a2, a3)


def get_depth_grad_loss(depth_pred, depth_gt, valid, inverse_depth_loss=True):
    assert depth_pred.dim() == 3 and depth_gt.dim() == 3 and (valid.dim() == 3)
    valid = (valid > 0.5) & (depth_gt > 0)
    loss = depth_pred.new_zeros(())
    for axis in (1, 2):
        left = [slice(None)] * 3
        right = left.copy()
        left[axis] = slice(None, -1)
        right[axis] = slice(1, None)
        left, right = tuple(left), tuple(right)
        keep = valid[left] & valid[right]
        p1, p2 = depth_pred[left][keep], depth_pred[right][keep]
        g1, g2 = depth_gt[left][keep], depth_gt[right][keep]
        if inverse_depth_loss:
            p1, p2 = p1.reciprocal(), p2.reciprocal()
            g1, g2 = g1.reciprocal(), g2.reciprocal()
        error = ((p1 - p2).abs() - (g1 - g2).abs()).abs()
        loss = loss + error.sum() / max(error.numel(), 1)
    return loss


def depth_grad_loss_func(
    depth_preds, depth_gt, valid, inverse_depth_loss=True, gamma=0.9
):
    num = len(depth_preds)
    loss = 0.0
    for i in range(num):
        weight = gamma ** (num - i - 1)
        loss += weight * get_depth_grad_loss(
            depth_preds[i], depth_gt, valid, inverse_depth_loss=inverse_depth_loss
        )
    return loss


def depth_loss_func(depth_preds, depth_gt, valid, gamma=0.9, raw_depth_loss=False):
    """Average depth or inverse-depth error over labeled pixels."""
    keep = (valid > 0.5) & (depth_gt > 0)
    target = depth_gt[keep]
    if not raw_depth_loss:
        target = target.reciprocal()
    loss = 0
    for i, prediction in enumerate(depth_preds):
        values = prediction[keep]
        if not raw_depth_loss:
            values = values.reciprocal()
        error = (values - target).abs()
        loss += (
            gamma ** (len(depth_preds) - i - 1) * error.sum() / max(target.numel(), 1)
        )
    return loss
