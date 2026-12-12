"""Run calibrated pair/multi-view or single-image inference."""

import argparse
import re
from pathlib import Path

import torch

from crossview3dmtl.cli import add_model_arguments, load_configs
from crossview3dmtl.build import build_model
from crossview3dmtl.checkpoint import load_checkpoint
from crossview3dmtl.data.manifest import InferenceDataset, read_manifest
from crossview3dmtl.inference import predict
from crossview3dmtl.utils.visualization import save_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--ref-image", type=Path)
    parser.add_argument("--target-image", type=Path)
    parser.add_argument("--ref-pose", type=Path)
    parser.add_argument("--target-pose", type=Path)
    parser.add_argument("--single-view", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--crop-pixels", type=int, default=0)
    parser.add_argument("--preprocessing", choices=["resize", "pad"], default="resize")
    parser.add_argument("--max-samples", type=int)
    args = parser.parse_args()
    config, inference = load_configs(args)
    if args.manifest and args.ref_image:
        parser.error("Use either --manifest or --ref-image")
    if args.manifest:
        samples = read_manifest(args.manifest)
    elif args.ref_image:
        if args.single_view and args.target_image:
            parser.error("--single-view uses only --ref-image")
        single = args.single_view or args.target_image is None
        views = [{"image": str(args.ref_image), "camera": args.ref_pose}]
        if not single:
            if args.ref_pose is None or args.target_pose is None:
                parser.error("Two distinct images require --ref-pose and --target-pose")
            views.append({"image": str(args.target_image), "camera": args.target_pose})
        samples = [{"views": views, "single_view": single}]
    else:
        parser.error("Provide --manifest or --ref-image")
    if args.max_samples is not None:
        if args.max_samples <= 0:
            parser.error("--max-samples must be positive")
        samples = samples[: args.max_samples]
    dataset = InferenceDataset(
        samples,
        config.model_mode,
        config.image_size,
        args.crop_pixels,
        args.preprocessing,
        single_view_count=inference.number_of_frames,
    )
    torch.set_num_threads(args.threads)
    model = build_model(config, args.device)
    load_checkpoint(model, args.checkpoint, strict=True)
    model.eval()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index in range(len(dataset)):
        sample = dataset[index]
        predictions = predict(model, sample, inference)
        scene = re.sub(r"[^A-Za-z0-9_-]", "_", sample["scene"])
        count = (
            1 if sample["single_view"] else next(iter(predictions.values())).shape[0]
        )
        for view in range(count):
            name = (
                ["ref", "tgt"][view] if config.model_mode == "pair" else f"view{view}"
            )
            prefix = args.output_dir / f"{index:06d}_{scene}_{name}"
            values = {key: value[view] for key, value in predictions.items()}
            save_predictions(prefix, values, sample["content_boxes"][view])
        print(f"[{index+1}/{len(dataset)}] {scene}", flush=True)


if __name__ == "__main__":
    main()
