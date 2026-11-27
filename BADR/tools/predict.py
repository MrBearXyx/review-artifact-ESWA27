#!/usr/bin/env python3
"""Run a trained BADR model on one image and write detections in original pixels."""

import argparse
from pathlib import Path
import sys

from release_io import atomic_json, read_json


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-file", type=Path, required=True,
                        help="Dataset and architecture YAML used to train the model")
    parser.add_argument("--weights", type=Path, required=True,
                        help="Trusted training checkpoint with an ema_state (e.g. model_best.pth)")
    parser.add_argument("--input", type=Path, required=True, help="Image to read")
    parser.add_argument("--output", type=Path, required=True, help="Destination JSON")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Override MODEL.DEVICE")
    parser.add_argument("--image-id", type=int, default=0,
                        help="Integer image identity for deterministic diffusion sampling")
    parser.add_argument("--rng-file-name",
                        help="Exact file_name identity used in evaluation; defaults to input basename")
    parser.add_argument("--score-threshold", type=float, default=0.0,
                        help="Discard returned detections below this confidence (default: keep all)")
    args = parser.parse_args()
    if not 0 <= args.score_threshold <= 1:
        parser.error("--score-threshold must be in [0, 1]")
    if args.output.suffix.lower() != ".json":
        parser.error("--output must be a .json file")
    if args.output.resolve() in {p.resolve() for p in (args.input, args.weights, args.config_file)}:
        parser.error("Output must differ from the input image, checkpoint and configuration")
    return args


def load_model(args):
    from detectron2.config import CfgNode, get_cfg
    from detectron2.modeling import build_model

    from diffusiondet_dnpos import add_diffusiondet_dnpos_config
    from diffusiondet.util.model_ema import (
        EMADetectionCheckpointer, add_model_ema_configs, may_build_model_ema,
        may_get_ema_checkpointer,
    )

    cfg = get_cfg()
    add_diffusiondet_dnpos_config(cfg)
    add_model_ema_configs(cfg)
    cfg.DATALOADER.PIN_MEMORY = True
    cfg.DATALOADER.PERSISTENT_WORKERS = True
    cfg.DATALOADER.PREFETCH_FACTOR = 2
    cfg.REVISION = CfgNode({"EVAL_SEED": 104729, "EVAL_WEIGHTS": "ema"})
    cfg.merge_from_file(str(args.config_file))
    if args.device:
        cfg.MODEL.DEVICE = args.device
    if not cfg.MODEL_EMA.ENABLED or cfg.REVISION.EVAL_WEIGHTS != "ema":
        raise ValueError("Expected a BADR configuration that evaluates EMA weights")
    if cfg.TEST.AUG.ENABLED:
        raise ValueError("Single-image prediction uses the paper's single-view test transform")
    cfg.freeze()
    all_classes = read_json(ROOT / "protocol" / "classes.json")
    dataset = next((key for key in all_classes if tuple(cfg.DATASETS.TRAIN) == (f"eswa_{key}_train",)), None)
    if dataset is None:
        raise ValueError(f"No bundled class map for {cfg.DATASETS.TRAIN}")
    classes = sorted(all_classes[dataset], key=lambda c: c["id"])
    if len(classes) != cfg.MODEL.DiffusionDet.NUM_CLASSES:
        raise ValueError("Dataset class map does not match model output dimensions")

    model = build_model(cfg)
    may_build_model_ema(cfg, model)
    loader = EMADetectionCheckpointer(model, **may_get_ema_checkpointer(cfg, model))
    loader.resume_or_load(str(args.weights.resolve(strict=True)), resume=False)
    ema = model.ema_state
    if not ema.has_inited():
        raise ValueError("No ema_state found. Use a trained BADR checkpoint such as model_best.pth.")
    # Include nonpersistent buffers as well as parameters, exactly as in EMA evaluation.
    required = dict(ema.get_model_state_iterator(model))
    if required.keys() != ema.state.keys():
        raise ValueError("EMA parameter/buffer names do not match this architecture")
    for name, tensor in required.items():
        if tensor.shape != ema.state[name].shape:
            raise ValueError(f"EMA tensor shape differs for {name}; check the dataset and configuration")
    ema.apply_to(model)
    ema.clear()
    model.eval()
    return cfg, model, classes, dataset


def main():
    args = parse_args()
    import torch
    from detectron2.data import DatasetMapper

    cfg, model, classes, dataset = load_model(args)
    image = DatasetMapper(cfg, is_train=False)({
        "file_name": str(args.input.resolve(strict=True)), "image_id": args.image_id,
    })
    # Keep decoding path and RNG identity separate so moving an image is harmless.
    image["file_name"] = args.rng_file_name if args.rng_file_name is not None else args.input.name
    with torch.inference_mode():
        instances = model([image])[0]["instances"].to("cpu")
    detections = []
    for box, score, idx in zip(instances.pred_boxes.tensor.tolist(),
                               instances.scores.tolist(), instances.pred_classes.tolist()):
        if score >= args.score_threshold:
            detections.append({"category_id": classes[idx]["id"], "category": classes[idx]["name"],
                               "score": score, "bbox_xyxy": box})
    atomic_json(args.output, {
        "image": args.input.name, "height": image["height"], "width": image["width"],
        "dataset": dataset, "weights_used": "ema", "eval_seed": cfg.REVISION.EVAL_SEED,
        "rng_image_id": args.image_id, "rng_file_name": image["file_name"],
        "score_threshold": args.score_threshold, "detections": detections,
    })


if __name__ == "__main__":
    main()
