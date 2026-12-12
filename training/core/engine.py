from training.reports import write_json
from training import checkpoints as training_checkpoints
import os
import numpy as np
import torch
import torch.utils.data
from training.logging import ScalarLog, append_validation
from crossview3dmtl.build import build_model, model_config_from_recipe
from crossview3dmtl.checkpoint import extract_state_dict
from training.paired_views import forward_labeled, video_view_keys
from .dataloader.depth.datasets import NYUDv2Dataset, PASCALContext_Dataset
from .dataloader.depth.threeD_aware_nyu_dataset import NYUVideoDataset
from .dataloader.depth import augmentation
from .loss.depth_loss import depth_loss_func, depth_grad_loss_func
from .loss.segmentation_loss import segmentation_loss_func
from .loss.edge_loss import edge_loss_func
from .loss.normal_loss import multi_scale_normal_l1_loss
from .loss.sal_loss import saliency_loss_func
from .evaluation import validate_nyudv2, validate_pascal
import cv2
from tqdm import trange
import random

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
cv2.setNumThreads(0)


class PolynomialLR(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, max_iterations, gamma=0.9, min_lr=0.0, last_epoch=-1):
        self.max_iterations = max_iterations
        self.gamma = gamma
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        factor = (1 - self.last_epoch / float(self.max_iterations)) ** self.gamma
        return [
            (base_lr - self.min_lr) * factor + self.min_lr for base_lr in self.base_lrs
        ]


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
TASK_METRIC = {
    "semseg": "mIoU",
    "depth": "rmse",
    "normals": "normal_mae",
    "edge": "edge_loss",
    "human_parts": "human_parts_mIoU",
    "sal": "saliency_maxF",
}
INDICATOR = {
    "semseg": 1,
    "depth": -1,
    "normals": -1,
    "edge": -1,
    "human_parts": 1,
    "sal": 1,
}
BASELINES = {
    "nyudv2": {
        "semseg": 0.5503,
        "depth": 0.5083,
        "normals": 18.32,
        "edge": 0.047302990058146484,
    },
    "pascal_context": {
        "semseg": 0.7991,
        "human_parts": 68.54,
        "sal": 84.38,
        "normals": 13.9,
        "edge": 0.04313748821848557,
    },
}


def compute_mtl_performance(results, dataset):
    # Keep the task scales fixed when ranking checkpoints within a training run.
    baseline = BASELINES[dataset]
    scores = {
        task: results[TASK_METRIC[task]]
        for task in baseline
        if TASK_METRIC[task] in results
    }
    gains = [
        INDICATOR[task] * (value / baseline[task] - 1) for task, value in scores.items()
    ]
    return 100 * sum(gains) / len(gains), scores


def validate(model, args):
    options = dict(
        inference_size=args.inference_size,
        number_of_frames=args.number_of_frames,
        attn_type=args.attn_type,
        attn_splits=args.attn_splits_list[0],
        min_depth=args.min_depth,
        max_depth=args.max_depth,
        num_classes=args.mtl_segmentation_class_num,
        pred_inverse_depth=args.pred_inverse_depth,
        mtl_edge=args.mtl_edge,
        mtl_normal=args.mtl_surface_normal,
    )
    if args.dataset == "nyudv2":
        return validate_nyudv2(
            model,
            eval_min_depth=args.eval_min_depth,
            eval_max_depth=args.eval_max_depth,
            **options,
        )
    return validate_pascal(
        model,
        batch_size=args.batch_size,
        num_workers=args.workers,
        mtl_human_parts=args.mtl_human_parts,
        mtl_saliency=args.mtl_saliency,
        **options,
    )


def main(args):
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    args.local_rank = local_rank
    if torch.cuda.is_available():
        torch.cuda.set_device(args.local_rank)
    args.mtl_depth = args.dataset == "nyudv2"
    print_info = not args.eval and int(os.environ.get("RANK", 0)) == 0
    seed = args.seed
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(args.seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    if args.launcher == "none":
        args.distributed = False
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        args.distributed = True
        import torch.distributed as dist
        import datetime

        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            timeout=datetime.timedelta(0, 3600 * 2),
        )
        device = torch.device("cuda:{}".format(args.local_rank))
    config = model_config_from_recipe(vars(args), args.weights_root)
    model = build_model(config, device)
    if print_info:
        print(model)
        print(device)
    if args.eval:
        if int(os.environ.get("RANK", 0)) == 0:
            training_checkpoints.load(args.resume, model)
            results = validate(model, args)
            print("  ".join(f"{name}={value:.4f}" for name, value in results.items()))
            write_json(os.path.join(args.checkpoint_dir, "evaluation.json"), results)
        return
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model.to(device),
            device_ids=[args.local_rank],
            output_device=args.local_rank,
            find_unused_parameters=True,
        )
        model_without_ddp = model.module
    elif torch.cuda.device_count() > 1:
        print("Use %d GPUs" % torch.cuda.device_count())
        model = torch.nn.DataParallel(model)
        model_without_ddp = model.module
    else:
        model_without_ddp = model
    num_params = sum((p.numel() for p in model.parameters() if p.requires_grad))
    if print_info:
        print("Number of params:", num_params)
    if args.use_different_lr_for_pretrained:
        print("Use different learning rate for pretrained parameters")
        pretrained_params = []
        new_params = []
        for name, param in model_without_ddp.named_parameters():
            if name.startswith("feature_encoder."):
                pretrained_params.append(param)
            else:
                new_params.append(param)
        optimizer = torch.optim.AdamW(
            [
                {"params": pretrained_params, "lr": args.lr_pretrained},
                {"params": new_params, "lr": args.lr},
            ],
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(
            model_without_ddp.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
    lr_scheduler = PolynomialLR(optimizer, args.num_steps)
    forward_options = dict(
        min_depth=args.min_depth,
        max_depth=args.max_depth,
        pred_inverse_depth=args.pred_inverse_depth,
        attn_type=args.attn_type,
        attn_splits=args.attn_splits_list[0],
    )
    start_epoch = 0
    start_step = 0
    best_performance = float("-inf")
    checkpoint = {}
    if args.resume:
        checkpoint = training_checkpoints.load(
            args.resume,
            model_without_ddp,
            optimizer,
            lr_scheduler,
        )
        training_checkpoints.validate_resume_config(checkpoint, vars(args))
        start_step = checkpoint.get("step", 0)
        start_epoch = checkpoint.get("epoch", 0)
        # Scores written before the corrected depth mask and edge loss use different metrics.
        if checkpoint.get("format_version", 0) >= 2:
            best_performance = checkpoint["best_performance"]
    elif args.initialize:
        initial = torch.load(args.initialize, map_location="cpu", weights_only=False)
        prefixes = (
            "cvm.spatial_encoder.",
            "cvm.view_transformer.",
        )
        weights = {
            key: value
            for key, value in extract_state_dict(initial).items()
            if key.startswith(prefixes)
        }
        if not weights:
            raise ValueError("Initialization contains no matching CNN/CvM weights")
        result = model_without_ddp.load_state_dict(weights, strict=False)
        allowed_unused = {
            "cvm.view_transformer.layers.5.cross_attn_ffn.norm2.weight",
            "cvm.view_transformer.layers.5.cross_attn_ffn.norm2.bias",
        }
        if set(result.unexpected_keys) - allowed_unused:
            raise ValueError(result.unexpected_keys)
    train_transform = augmentation.Compose(
        [
            augmentation.RandomScalingMTL(
                scale_factors=[0.5, 2.0],
                discrete=False,
                rescale_depth_values=args.rescale_depth_values,
            ),
            augmentation.RandomCrop(crop_size=args.image_size, cat_max_ratio=0.75),
            augmentation.RandomHorizontalFlip(p=0.5),
            augmentation.PhotoMetricDistortion(number_of_frames=args.number_of_frames),
            augmentation.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            augmentation.PadToSizeMTL(
                size=args.image_size, anchor="center", adjust_intrinsics=True
            ),
            augmentation.ToTensor(),
        ]
    )
    if args.multi_view_3D_awareness:
        train_set = NYUVideoDataset(
            transforms=train_transform,
            mode="train",
            number_of_frames=args.number_of_frames,
        )
    elif args.dataset == "nyudv2":
        train_set = NYUDv2Dataset(mode="train", transforms=train_transform)
    elif args.dataset == "pascal_context":
        train_set = PASCALContext_Dataset(train=True, transform=train_transform)
    else:
        raise NotImplementedError
    if print_info:
        print("Number of training samples: %d" % len(train_set))
    if args.distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(
            train_set, drop_last=True
        )
    else:
        train_sampler = None
    from .utils.custom_collate import collate_mil

    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=args.batch_size,
        num_workers=args.workers,
        collate_fn=collate_mil,
        pin_memory=True,
        sampler=train_sampler,
        drop_last=True,
    )
    if print_info:
        log = ScalarLog(os.path.join(args.checkpoint_dir, "scalars.jsonl"))
    if args.mtl_segmentation_warmup_steps is not None:
        print("Segmentation warmup steps: %d" % args.mtl_segmentation_warmup_steps)
        for name, param in model.named_parameters():
            param.requires_grad = False
            if "segmentation" in name:
                param.requires_grad = True
    total_steps = start_step
    epoch = start_epoch
    print("Start training")

    seg_warm_up = args.mtl_segmentation_warmup_steps is not None
    while total_steps < args.num_steps:
        model.train()
        if seg_warm_up:
            if total_steps >= args.mtl_segmentation_warmup_steps:
                for name, param in model.named_parameters():
                    param.requires_grad = True
                print("Finish segmentation warmup steps, now training all parameters")
                seg_warm_up = False
                args.mtl_segmentation_loss_weight = 1.0
        if args.distributed:
            train_sampler.set_epoch(epoch)
        max_iter = len(train_loader)
        if max_iter == 0:
            raise ValueError(
                "The training split is too small for the configured batch size"
            )
        train_dataset_iter = iter(train_loader)
        resume_offset = checkpoint.get("batch_offset", 0) if epoch == start_epoch else 0
        for _ in range(resume_offset):
            next(train_dataset_iter)
        if checkpoint and epoch == start_epoch:
            training_checkpoints.restore_rank_rng(checkpoint)
        t = trange(resume_offset, max_iter, desc=f"Epoch {epoch}", leave=True)
        for i in t:
            model.train()
            sample = next(train_dataset_iter)
            img_ref = sample["img_ref"].to(device)
            img_tgt = sample["img_tgt"].to(device)
            intrinsics = sample["intrinsics"].to(device)
            pose = sample["pose"].to(device)
            if args.mtl_depth:
                gt_depth = sample["depth"].to(device)
                valid_mask = gt_depth != 0
                if "valid_depth" in sample:
                    valid_mask = valid_mask * sample["valid_depth"].to(device)
            gt_segmentation = sample["segmentation"].to(device)
            if "valid_segmentation" in sample:
                valid_segmentation = sample["valid_segmentation"].to(device)
            else:
                valid_segmentation = None
            if args.mtl_edge:
                gt_edge = sample["edge"].to(device)
                if "valid_edge" in sample:
                    valid_edge = sample["valid_edge"].to(device)
                else:
                    valid_edge = None
            if args.mtl_surface_normal:
                gt_surface_normal = sample["surface_normal"].to(device)
                if "valid_surface_normal" in sample:
                    valid_surface_normal = sample["valid_surface_normal"].to(device)
                else:
                    valid_surface_normal = None
            if args.mtl_human_parts:
                gt_human_parts = sample["human_parts"].to(device)
            if args.mtl_saliency:
                gt_saliency = sample["sal"].to(device)
            accumulation = args.gradient_accumulation
            group_start = (i // accumulation) * accumulation
            accumulation_divisor = min(accumulation, max_iter - group_start)
            if i % accumulation == 0:
                optimizer.zero_grad()
            predictions = forward_labeled(
                model,
                img_ref,
                img_tgt,
                intrinsics,
                pose,
                number_of_frames=args.number_of_frames,
                extra_images=[
                    sample[f"img_view_{v}"].to(device)
                    for v in range(2, args.number_of_frames)
                ],
                **forward_options,
            )
            loss = 0
            metrics = {}
            if args.mtl_depth and args.depth_loss_weight > 0 and (not seg_warm_up):
                depth_ref = [predictions["depth"][:, 0]]
                depth_loss = depth_loss_func(
                    depth_ref,
                    gt_depth,
                    valid_mask,
                    gamma=0.9,
                    raw_depth_loss=args.raw_depth_loss,
                )
                loss = loss + args.depth_loss_weight * depth_loss
                metrics["depth_loss"] = depth_loss.item()
            if args.mtl_depth and args.depth_grad_loss_weight > 0 and (not seg_warm_up):
                depth_ref = [predictions["depth"][:, 0]]
                depth_grad_loss = depth_grad_loss_func(
                    depth_ref,
                    gt_depth,
                    valid_mask,
                    gamma=0.9,
                    inverse_depth_loss=args.pred_inverse_depth,
                )
                loss = loss + args.depth_grad_loss_weight * depth_grad_loss
                metrics["depth_grad_loss"] = depth_grad_loss.item()
            if args.mtl_segmentation_loss_weight > 0:
                segmentation_ref = [predictions["segmentation"][:, 0]]
                segmentation_loss = segmentation_loss_func(
                    segmentation_ref, gt_segmentation, valid_segmentation
                )
                loss = loss + args.mtl_segmentation_loss_weight * segmentation_loss
                metrics["segmentation_loss"] = segmentation_loss.item()
            if args.mtl_edge and args.mtl_edge_loss_weight > 0:
                edge_ref = [predictions["edge"][:, 0]]
                edge_loss = edge_loss_func(edge_ref, gt_edge, valid_edge)
                loss = loss + args.mtl_edge_loss_weight * edge_loss
                metrics["edge_loss"] = edge_loss.item()
            if args.mtl_surface_normal and args.mtl_surface_normal_loss_weight > 0:
                surface_normal_ref = [predictions["normal"][:, 0]]
                gt_surface_normal = gt_surface_normal.permute(0, 3, 1, 2)
                surface_normal_loss = multi_scale_normal_l1_loss(
                    surface_normal_ref, gt_surface_normal, valid_surface_normal
                )
                loss = loss + args.mtl_surface_normal_loss_weight * surface_normal_loss
                metrics["surface_normal_loss"] = surface_normal_loss.item()
            if args.mtl_human_parts and args.mtl_human_parts_loss_weight > 0:
                human_parts_ref = [predictions["human_parts"][:, 0]]
                human_parts_loss = segmentation_loss_func(
                    human_parts_ref, gt_human_parts, valid_mask=None
                )
                loss = loss + args.mtl_human_parts_loss_weight * human_parts_loss
                metrics["human_parts_loss"] = human_parts_loss.item()
            if args.mtl_saliency and args.mtl_saliency_loss_weight > 0:
                saliency_ref = [predictions["saliency"][:, 0]]
                saliency_loss = saliency_loss_func(
                    saliency_ref, gt_saliency, valid_mask=None
                )
                loss = loss + args.mtl_saliency_loss_weight * saliency_loss
                metrics["saliency_loss"] = saliency_loss.item()
            if args.use_sak_distill_loss and args.distill_loss_weight > 0:
                sak_distill_loss = predictions["distill_loss_dict"]
                loss = loss + args.distill_loss_weight * sak_distill_loss["total"]
                if not isinstance(sak_distill_loss["total"], float):
                    metrics.update(
                        {"sak_distill_loss": sak_distill_loss["total"].item()}
                    )
            if not torch.is_tensor(loss):
                raise ValueError("Enable at least one supervised task loss")
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite supervised loss at step {total_steps}"
                )
            metrics.update({"total_loss": loss.item()})
            (loss / accumulation_divisor).backward()
            if args.multi_view_3D_awareness:
                loss_mv = 0
                metrics_mv = {}
                fields = [video_view_keys(v) for v in range(args.number_of_frames)]
                frames = [sample[img].to(device) for img, _, _ in fields]
                k = sample["mv_intrinsics"].to(device)
                cameras = k[:, None].expand(-1, len(frames), -1, -1)
                camera_pose = (
                    {"relative_pose": sample["mv_pose"].to(device)}
                    if len(frames) == 2
                    else {"extrinsics": sample["mv_extrinsics"].to(device)}
                )
                video = model(
                    torch.stack(frames, dim=1),
                    cameras,
                    **camera_pose,
                    **forward_options,
                )
                video_depth = video[
                    "awareness_depth" if args.threeD_aware_branch else "depth"
                ]
                # Keep the same relative weight for reference and source supervision at every view count.
                groups = [("", [0])]
                if args.use_bidirectional_loss:
                    groups.append(("_tgt", range(1, len(frames))))
                for suffix, indices in groups:
                    depth_losses, grad_losses = [], []
                    for v in indices:
                        _, depth_key, valid_key = fields[v]
                        depth = (
                            sample[depth_key].to(device) * 10.0
                        )  # NYU video depth in metres
                        valid = sample[valid_key].to(device)
                        prediction = [video_depth[:, v]]
                        if args.threeD_aware_depth_loss_weight > 0:
                            depth_losses.append(
                                depth_loss_func(
                                    prediction,
                                    depth,
                                    valid,
                                    raw_depth_loss=args.raw_depth_loss,
                                )
                            )
                        if args.threeD_aware_depth_grad_loss_weight > 0:
                            grad_losses.append(
                                depth_grad_loss_func(
                                    prediction,
                                    depth,
                                    valid,
                                    inverse_depth_loss=args.pred_inverse_depth,
                                )
                            )
                    if depth_losses:
                        value = torch.stack(depth_losses).mean()
                        loss_mv = loss_mv + args.threeD_aware_depth_loss_weight * value
                        metrics_mv["mv_depth_loss" + suffix] = value.item()
                    if grad_losses:
                        value = torch.stack(grad_losses).mean()
                        loss_mv = (
                            loss_mv + args.threeD_aware_depth_grad_loss_weight * value
                        )
                        metrics_mv["mv_depth_grad_loss" + suffix] = value.item()
                if not torch.is_tensor(loss_mv):
                    raise ValueError("Enable at least one video depth loss")
                if not torch.isfinite(loss_mv):
                    raise FloatingPointError(
                        f"Non-finite video loss at step {total_steps}"
                    )
                metrics.update(metrics_mv)
                (loss_mv / accumulation_divisor).backward()
            if print_info:
                t.set_postfix(metrics, refresh=False)
            if (i + 1) % accumulation != 0 and i + 1 != max_iter:
                continue
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 10.0, error_if_nonfinite=True
            )
            optimizer.step()
            lr_scheduler.step()
            total_steps += 1
            if print_info and (
                total_steps % args.summary_freq == 0 or total_steps == args.num_steps
            ):
                log.write(
                    {f"train/{key}": value for key, value in metrics.items()},
                    total_steps,
                )
                log.write({"lr": lr_scheduler.get_last_lr()[0]}, total_steps)
            improved_this_step = False
            if total_steps % args.val_freq == 0 and int(os.environ.get("RANK", 0)) == 0:
                print("Start validation at {}".format(total_steps))
                val_results = validate(model_without_ddp, args)
                score, mtl_results = compute_mtl_performance(val_results, args.dataset)
                improved_this_step = score > best_performance
                if improved_this_step:
                    best_performance = score
                mtl_results.update(
                    mtl_performance=score, best_performance=best_performance
                )
                print(f"Validation score {score:.4f}, best {best_performance:.4f}")
                log.write(val_results, total_steps)
                append_validation(
                    args.checkpoint_dir, "val_results.txt", val_results, total_steps
                )
                append_validation(
                    args.checkpoint_dir, "val_mtl_results.txt", mtl_results, total_steps
                )
                model.train()
            if args.distributed:
                best_tensor = torch.tensor(best_performance, device=device)
                torch.distributed.broadcast(best_tensor, src=0)
                best_performance = best_tensor.item()
                improved = torch.tensor(int(improved_this_step), device=device)
                torch.distributed.broadcast(improved, src=0)
                improved_this_step = bool(improved.item())
            if improved_this_step:
                training_checkpoints.save(
                    os.path.join(args.checkpoint_dir, "checkpoint_best.pth"),
                    model_without_ddp,
                    optimizer,
                    lr_scheduler,
                    step=total_steps,
                    epoch=epoch,
                    batch_offset=i + 1,
                    best=best_performance,
                    config=vars(args),
                )
            if (
                total_steps % args.save_latest_ckpt_freq == 0
                or total_steps >= args.num_steps
            ):
                training_checkpoints.save(
                    os.path.join(args.checkpoint_dir, "checkpoint_latest.pth"),
                    model_without_ddp,
                    optimizer,
                    lr_scheduler,
                    step=total_steps,
                    epoch=epoch,
                    batch_offset=i + 1,
                    best=best_performance,
                    config=vars(args),
                )
            if total_steps >= args.num_steps:
                print("Training done")
                return
        epoch += 1
