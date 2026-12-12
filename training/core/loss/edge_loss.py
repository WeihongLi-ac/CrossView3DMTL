"""Class-balanced binary cross entropy for edge logits."""

import torch.nn.functional as F


def edge_loss_func(predictions, target, valid_mask=None, gamma=0.9, pos_weight=0.95):
    if target.ndim == 3:
        target = target.unsqueeze(1)
    valid = target != 255
    if valid_mask is not None:
        if valid_mask.ndim == 3:
            valid_mask = valid_mask.unsqueeze(1)
        valid = valid & (valid_mask > 0.5)
    labels = target[valid].float()
    loss = 0
    for i, logits in enumerate(predictions):
        # Give positive pixels weight p and negative pixels weight (1 - p).
        values = logits[valid]
        pixel_loss = pos_weight * labels * F.softplus(-values) + (1 - pos_weight) * (
            1 - labels
        ) * F.softplus(values)
        loss += (
            gamma ** (len(predictions) - i - 1)
            * pixel_loss.sum()
            / max(labels.numel(), 1)
        )
    return loss
