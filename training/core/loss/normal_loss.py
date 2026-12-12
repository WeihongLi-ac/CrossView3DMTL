"""Surface normal L1 loss, averaged over valid pixels."""

import torch.nn.functional as F


def multi_scale_normal_l1_loss(
    preds, gt, valid_mask=None, normalize=True, ignore_index=255, gamma=0.9
):
    mask = (gt != ignore_index).all(dim=1, keepdim=True) & gt.ne(0).any(
        dim=1, keepdim=True
    )
    if valid_mask is not None:
        if valid_mask.ndim == 3:
            valid_mask = valid_mask.unsqueeze(1)
        mask = mask & (valid_mask > 0.5)
    count = mask.sum().clamp_min(1)
    target = gt.masked_select(mask)
    loss = 0
    for i, pred in enumerate(preds):
        if normalize:
            pred = F.normalize(pred, dim=1)
        loss += (
            gamma ** (len(preds) - i - 1)
            * F.l1_loss(pred.masked_select(mask), target, reduction="sum")
            / count
        )
    return loss
