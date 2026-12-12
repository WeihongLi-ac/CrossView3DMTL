"""Per-pixel cross entropy for semantic segmentation and human parts."""

import torch.nn.functional as F


def segmentation_loss_func(
    predictions, target, valid_mask=None, gamma=0.9, ignore_index=255
):
    if valid_mask is not None:
        target = target.masked_fill(valid_mask <= 0.5, ignore_index)
    target = target.long()
    count = (target != ignore_index).sum().clamp_min(1)
    loss = 0
    for i, logits in enumerate(predictions):
        weight = gamma ** (len(predictions) - i - 1)
        loss += (
            weight
            * F.cross_entropy(
                logits, target, ignore_index=ignore_index, reduction="sum"
            )
            / count
        )
    return loss
