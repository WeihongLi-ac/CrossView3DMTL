"""Explicit, atomic training checkpoints. Load only trusted local checkpoints."""

import os
import random
import warnings
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from crossview3dmtl.checkpoint import extract_state_dict, checkpoint_key


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def save(
    path,
    model,
    optimizer,
    scheduler,
    *,
    step,
    epoch,
    batch_offset,
    best,
    config,
    scaler=None,
):
    distributed = dist.is_available() and dist.is_initialized()
    states = [None] * dist.get_world_size() if distributed else [rng_state()]
    if distributed:
        dist.all_gather_object(states, rng_state())
    if distributed and dist.get_rank() != 0:
        return
    payload = {
        "format_version": 2,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "step": step,
        "epoch": epoch,
        "batch_offset": batch_offset,
        "best_performance": best,
        "config": config,
        "rng_by_rank": states,
        "world_size": len(states),
        "precision": "fp32" if scaler is None else "amp",
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    torch.save(payload, partial)
    os.replace(partial, path)


def load(path, model, optimizer=None, scheduler=None, scaler=None):
    c = torch.load(path, map_location="cpu", weights_only=False)
    if optimizer is not None:
        for k in ("optimizer", "scheduler", "step", "epoch"):
            if k not in c:
                raise ValueError(
                    "Cannot resume inference-only checkpoint: missing " + k
                )
    state = c.get("model", c.get("state_dict"))
    if state is None:
        raise ValueError("Checkpoint has no model or state_dict")
    renamed_state = extract_state_dict(c)
    model.load_state_dict(renamed_state, strict=True)
    if optimizer is not None:
        saved_optimizer = c["optimizer"]
        if any(checkpoint_key(key).startswith("backbone.") for key in state):
            # AdamW uses registration order. Published checkpoints put encoder
            # weights last in the model dictionary but their Adam slots precede
            # the upsamplers. Use the original trainer's module order.
            modules = [
                model.cvm.spatial_encoder,
                model.cvm.view_transformer,
                model.feature_encoder,
            ]
            if hasattr(model, "vggt_feat_proj"):
                modules.append(model.vggt_feat_proj)
            modules.extend(
                (
                    model.cvm.cost_volume_upsampler,
                    model.cvm.feature_upsampler,
                    model.heads,
                )
            )
            names = {id(param): name for name, param in model.named_parameters()}
            original_order = [
                names[id(param)] for module in modules for param in module.parameters()
            ]
            groups = []
            for old, current in zip(
                saved_optimizer["param_groups"], optimizer.param_groups, strict=True
            ):
                current_names = [names[id(param)] for param in current["params"]]
                members = set(current_names)
                old_names = (name for name in original_order if name in members)
                indices = dict(zip(old_names, old["params"], strict=True))
                groups.append(
                    {**old, "params": [indices[name] for name in current_names]}
                )
            saved_optimizer = {**saved_optimizer, "param_groups": groups}
        optimizer.load_state_dict(saved_optimizer)
    if scheduler is not None:
        scheduler.load_state_dict(c["scheduler"])
    if scaler is not None and c.get("scaler") is not None:
        scaler.load_state_dict(c["scaler"])
    if optimizer is not None and "rng_by_rank" not in c:
        warnings.warn(
            "Checkpoint has no saved data position; continuing from the start of its epoch."
        )
    # The model and optimizer own the restored tensors. Keep only resume metadata.
    return {
        key: value
        for key, value in c.items()
        if key not in {"model", "state_dict", "optimizer", "scheduler", "scaler"}
    }


def restore_rank_rng(checkpoint):
    if "rng_by_rank" not in checkpoint:
        return
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    if checkpoint["world_size"] != world:
        raise ValueError(
            "Resuming the saved data position requires the same world size"
        )
    restore_rng(checkpoint["rng_by_rank"][rank])


def validate_resume_config(saved, current):
    if "config" not in saved:
        return
    fields = (
        "dataset",
        "pretrained_type",
        "vit_type",
        "image_size",
        "batch_size",
        "gradient_accumulation",
        "num_steps",
        "lr",
        "weight_decay",
        "seed",
        "multi_view_3D_awareness",
        "threeD_aware_branch",
        "val_freq",
        "val_dataset",
        "rescale_depth_values",
        "depth_loss_weight",
        "depth_grad_loss_weight",
        "raw_depth_loss",
        "pred_inverse_depth",
        "min_depth",
        "max_depth",
        "eval_min_depth",
        "eval_max_depth",
        "mtl_segmentation_loss_weight",
        "mtl_segmentation_warmup_steps",
        "mtl_edge",
        "mtl_edge_loss_weight",
        "mtl_surface_normal",
        "mtl_surface_normal_loss_weight",
        "mtl_human_parts",
        "mtl_human_parts_loss_weight",
        "mtl_saliency",
        "mtl_saliency_loss_weight",
        "threeD_aware_depth_loss_weight",
        "threeD_aware_depth_grad_loss_weight",
        "use_bidirectional_loss",
        "use_sak_distill_loss",
        "distill_loss_weight",
        "number_of_frames",
        "use_different_lr_for_pretrained",
        "lr_pretrained",
    )
    differences = {
        k: (saved["config"].get(k), current.get(k))
        for k in fields
        if saved["config"].get(k) != current.get(k)
    }
    if differences:
        raise ValueError("Resume configuration differs: " + repr(differences))
