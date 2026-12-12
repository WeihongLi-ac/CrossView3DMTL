"""Resolve the training recipe used to build a model and configure its trainer."""

import json
from pathlib import Path

from crossview3dmtl.config import BACKBONE_SIZES


def resolve_recipe(document, backbone=None, size=None):
    if document.get("schema_version", 1) != 1:
        raise ValueError("Unsupported config schema")
    settings = json.loads(Path(__file__).with_name("defaults.json").read_text())
    values = dict(document["training"])
    unknown = values.keys() - settings.keys()
    if unknown:
        raise ValueError("Unknown training keys: " + str(sorted(unknown)))
    settings.update(values)
    if backbone:
        settings["pretrained_type"] = backbone
    if size:
        settings["vit_type"] = "vit" + size.lower()

    encoder = settings["pretrained_type"]
    if settings["vit_type"] not in BACKBONE_SIZES.get(encoder, ()):
        raise ValueError("Unsupported backbone/size combination")
    if settings["dataset"] not in ("nyudv2", "pascal_context"):
        raise ValueError("Unsupported dataset")
    if settings["dataset"] == "pascal_context" and any(
        settings[key]
        for key in ("multi_view_3D_awareness", "threeD_aware_branch", "mtl_depth")
    ):
        raise ValueError("Pascal has no video recipe")
    if settings["inference_size"] is None:
        settings["inference_size"] = settings["image_size"]
    elif settings["inference_size"] != settings["image_size"]:
        raise ValueError(
            "Validation and training must use the configured task head resolution"
        )
    if settings["summary_freq"] < 1:
        raise ValueError("summary_freq must be positive")
    if not 0 <= settings["eval_min_depth"] < settings["eval_max_depth"]:
        raise ValueError("Evaluation requires 0 <= eval_min_depth < eval_max_depth")
    if settings["val_dataset"] != [settings["dataset"]]:
        raise ValueError("Validation must use the dataset selected by the recipe")
    if encoder in ("vggt", "da3") and any(v % 14 for v in settings["image_size"]):
        raise ValueError("VGGT and DA3 require image dimensions divisible by 14")
    if type(settings["number_of_frames"]) is not int or settings[
        "number_of_frames"
    ] not in (2, 3, 4):
        raise ValueError("number_of_frames must be 2, 3 or 4")
    if settings["use_sak_distill_loss"] and encoder != "sak":
        raise ValueError("Distillation requires the SAK backbone")
    return settings
