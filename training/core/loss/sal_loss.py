"""Binary saliency classification with optional class balancing."""

import torch
import torch.nn.functional as F


def saliency_loss_func(
    predictions, target, valid_mask=None, balanced=True, ignore_index_val=255, gamma=0.9
):
    if target.ndim == 4:
        target = target.squeeze(1)
    if valid_mask is not None:
        target = target.masked_fill(
            valid_mask.reshape_as(target) <= 0.5, ignore_index_val
        )
    target = target.long()
    valid = target != ignore_index_val
    count = valid.sum().clamp_min(1)
    weights = None
    if balanced:
        negative = ((target == 0) & valid).sum() / count
        weights = torch.stack((1 - negative, negative))
    loss = 0
    for i, logits in enumerate(predictions):
        loss += (
            gamma ** (len(predictions) - i - 1)
            * F.cross_entropy(
                logits,
                target,
                weight=weights,
                ignore_index=ignore_index_val,
                reduction="sum",
            )
            / count
        )
    return loss
