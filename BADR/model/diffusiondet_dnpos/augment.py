"""
Class-balanced Copy-Paste augmentation for Detectron2 / DiffusionDet.

Oversamples instances of rare classes by pasting them onto training images.
Instances are extracted once at initialization and cached in memory.

Usage in a custom Trainer:
    mapper = CopyPasteDatasetMapper(cfg, is_train=True)
    return build_detection_train_loader(cfg, mapper=mapper)
"""
from __future__ import annotations

import copy
import json
import logging
import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
import torchvision.transforms as tv_transforms

from detectron2.config import CfgNode as CN
from detectron2.data import detection_utils as utils
from detectron2.data import transforms as T
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.structures import BoxMode, Instances, Boxes

logger = logging.getLogger(__name__)


def add_copypaste_config(cfg):
    """Register copy-paste augmentation config keys."""
    cfg.INPUT.COPYPASTE = CN()
    cfg.INPUT.COPYPASTE.ENABLED = False
    cfg.INPUT.COPYPASTE.PROB = 0.5
    cfg.INPUT.COPYPASTE.MAX_PASTE = 5
    cfg.INPUT.COPYPASTE.RARE_CLASSES = []
    cfg.INPUT.COPYPASTE.OVERSAMPLE_FACTOR = 3.0

    cfg.INPUT.HARDNEG_CP = CN()
    cfg.INPUT.HARDNEG_CP.ENABLED = False
    cfg.INPUT.HARDNEG_CP.PROB = 0.3
    # Directory of PNG/JPEG patches (empty background crops), e.g. from scripts/build_hardneg_patches.py
    cfg.INPUT.HARDNEG_CP.PATCHES_DIR = ""


class InstanceBank:
    """Pre-extract and cache cropped instance images from the training set."""

    def __init__(self, dataset_name: str, rare_class_ids: list[int],
                 oversample_factor: float = 3.0, max_instances: int = 5000):
        self._bank: dict[int, list[np.ndarray]] = {}
        self._rare_ids = set(rare_class_ids)
        self._rng = random.Random(42)

        dicts = DatasetCatalog.get(dataset_name)
        logger.info(f"[InstanceBank] Scanning {len(dicts)} images for rare classes {rare_class_ids}")

        for d in dicts:
            if "annotations" not in d:
                continue
            img = None
            for ann in d["annotations"]:
                cat_id = ann["category_id"]
                if cat_id not in self._rare_ids:
                    continue
                if img is None:
                    img = np.array(Image.open(d["file_name"]).convert("RGB"))

                bbox = ann["bbox"]
                mode = ann.get("bbox_mode", BoxMode.XYXY_ABS)
                if mode == BoxMode.XYWH_ABS:
                    x, y, w, h = bbox
                    x2, y2 = x + w, y + h
                else:
                    x, y, x2, y2 = bbox

                x, y = max(0, int(x)), max(0, int(y))
                x2, y2 = min(img.shape[1], int(x2)), min(img.shape[0], int(y2))
                if x2 - x < 4 or y2 - y < 4:
                    continue

                crop = img[y:y2, x:x2].copy()
                self._bank.setdefault(cat_id, []).append(crop)

        total = sum(len(v) for v in self._bank.values())
        logger.info(f"[InstanceBank] Extracted {total} instance crops across {len(self._bank)} classes")

        for cid in self._bank:
            target_n = int(len(self._bank[cid]) * oversample_factor)
            target_n = min(target_n, max_instances)
            while len(self._bank[cid]) < target_n:
                self._bank[cid].append(self._rng.choice(self._bank[cid]))

    def sample(self, n: int) -> list[tuple[int, np.ndarray]]:
        """Sample n (class_id, crop) pairs, balanced across rare classes."""
        if not self._bank:
            return []
        results = []
        class_ids = list(self._bank.keys())
        for _ in range(n):
            cid = self._rng.choice(class_ids)
            crop = self._rng.choice(self._bank[cid])
            results.append((cid, crop))
        return results


class CopyPasteDatasetMapper:
    """
    Extended DiffusionDetDatasetMapper with class-balanced copy-paste.

    Pastes rare-class instances onto training images with random placement,
    scale jitter, and optional horizontal flip.
    """

    def __init__(self, cfg, is_train=True):
        if cfg.INPUT.CROP.ENABLED and is_train:
            self.crop_gen = [
                T.ResizeShortestEdge([400, 500, 600], sample_style="choice"),
                T.RandomCrop(cfg.INPUT.CROP.TYPE, cfg.INPUT.CROP.SIZE),
            ]
        else:
            self.crop_gen = None

        from diffusiondet.dataset_mapper import build_transform_gen
        self.tfm_gens = build_transform_gen(cfg, is_train)

        self.img_format = cfg.INPUT.FORMAT
        self.is_train = is_train

        if is_train and cfg.INPUT.COLOR_JITTER.ENABLED:
            self.color_jitter = tv_transforms.ColorJitter(
                brightness=cfg.INPUT.COLOR_JITTER.BRIGHTNESS,
                contrast=cfg.INPUT.COLOR_JITTER.CONTRAST,
                saturation=cfg.INPUT.COLOR_JITTER.SATURATION,
                hue=cfg.INPUT.COLOR_JITTER.HUE,
            )
        else:
            self.color_jitter = None

        self.cp_enabled = is_train and cfg.INPUT.COPYPASTE.ENABLED
        self.cp_prob = cfg.INPUT.COPYPASTE.PROB
        self.cp_max_paste = cfg.INPUT.COPYPASTE.MAX_PASTE

        self.hardneg_enabled = is_train and cfg.INPUT.HARDNEG_CP.ENABLED
        self.hardneg_prob = cfg.INPUT.HARDNEG_CP.PROB
        self.hardneg_dir = (cfg.INPUT.HARDNEG_CP.PATCHES_DIR or "").strip()
        self._hardneg_patches: list[np.ndarray] = []
        if self.hardneg_enabled:
            pdir = Path(self.hardneg_dir)
            if pdir.is_dir():
                for p in sorted(pdir.glob("*.png")) + sorted(pdir.glob("*.jpg")):
                    try:
                        self._hardneg_patches.append(np.array(Image.open(p).convert("RGB")))
                    except Exception as ex:
                        logger.warning(f"[HardNegCP] skip {p}: {ex}")
                logger.info(f"[HardNegCP] loaded {len(self._hardneg_patches)} patches from {pdir}")
            else:
                logger.warning(f"[HardNegCP] PATCHES_DIR not a directory: {pdir}")

        pseudo_path = (getattr(cfg.MODEL.DiffusionDet, "PSEUDO_LABELS_FILE", "") or "").strip()
        self.pseudo_weight = float(getattr(cfg.MODEL.DiffusionDet, "PSEUDO_LABEL_WEIGHT", 0.3))
        self._pseudo_by_id: dict = {}
        if is_train and pseudo_path:
            with open(pseudo_path, "r", encoding="utf-8") as f:
                pdata = json.load(f)
            if isinstance(pdata, list):
                for row in pdata:
                    iid = int(row["image_id"])
                    self._pseudo_by_id.setdefault(iid, []).extend(row.get("annotations", []))
            elif isinstance(pdata, dict):
                for k, v in pdata.items():
                    self._pseudo_by_id[int(k)] = list(v) if isinstance(v, list) else v
            logger.info(f"[Pseudo] loaded annotations for {len(self._pseudo_by_id)} images from {pseudo_path}")

        if self.cp_enabled:
            train_ds = cfg.DATASETS.TRAIN[0]
            meta = MetadataCatalog.get(train_ds)
            try:
                class_names = meta.thing_classes
            except AttributeError:
                class_names = self._load_classes_from_json(meta.json_file)
                meta.thing_classes = class_names
            rare_names = list(cfg.INPUT.COPYPASTE.RARE_CLASSES)
            rare_ids = []
            for name in rare_names:
                for i, cn in enumerate(class_names):
                    if cn.lower() == name.lower():
                        rare_ids.append(i)
                        break
            logger.info(f"[CopyPaste] Rare classes: {rare_names} -> IDs: {rare_ids}")
            self._instance_bank = InstanceBank(
                train_ds, rare_ids,
                oversample_factor=cfg.INPUT.COPYPASTE.OVERSAMPLE_FACTOR,
            )
        else:
            self._instance_bank = None

        self._rng = random.Random()

    def set_sample_seed(self, seed):
        """Use the revision loader's run-and-sample seed, independent of workers."""
        from revision_runtime import derived_seed
        self._rng.seed(derived_seed(seed, "paste-placement"))
        if self._instance_bank is not None:
            self._instance_bank._rng.seed(derived_seed(seed, "paste-instance"))

    @staticmethod
    def _load_classes_from_json(json_file: str) -> list[str]:
        with open(json_file) as f:
            data = json.load(f)
        cats = sorted(data.get("categories", []), key=lambda c: c["id"])
        return [c["name"] for c in cats]

    def _paste_instances(self, image: np.ndarray,
                         annos: list[dict]) -> tuple[np.ndarray, list[dict]]:
        """Paste sampled instances onto the image."""
        if self._instance_bank is None or self._rng.random() > self.cp_prob:
            return image, annos

        h, w = image.shape[:2]
        n_paste = self._rng.randint(1, self.cp_max_paste)
        samples = self._instance_bank.sample(n_paste)

        new_annos = list(annos)
        img_out = image.copy()

        for cat_id, crop in samples:
            ch, cw = crop.shape[:2]

            scale = self._rng.uniform(0.7, 1.3)
            new_h = max(4, int(ch * scale))
            new_w = max(4, int(cw * scale))
            new_h = min(new_h, h - 2)
            new_w = min(new_w, w - 2)

            resized = np.array(Image.fromarray(crop).resize((new_w, new_h), Image.BILINEAR))

            if self._rng.random() > 0.5:
                resized = resized[:, ::-1, :].copy()

            y1 = self._rng.randint(0, max(0, h - new_h))
            x1 = self._rng.randint(0, max(0, w - new_w))
            y2 = min(y1 + new_h, h)
            x2 = min(x1 + new_w, w)
            paste_h = y2 - y1
            paste_w = x2 - x1

            alpha = self._rng.uniform(0.8, 1.0)
            img_out[y1:y2, x1:x2] = (
                alpha * resized[:paste_h, :paste_w]
                + (1 - alpha) * img_out[y1:y2, x1:x2]
            ).astype(np.uint8)

            new_annos.append({
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "bbox_mode": BoxMode.XYWH_ABS,
                "category_id": cat_id,
                "iscrowd": 0,
            })

        return img_out, new_annos

    def __call__(self, dataset_dict):
        dataset_dict = copy.deepcopy(dataset_dict)
        image = utils.read_image(dataset_dict["file_name"], format=self.img_format)
        utils.check_image_size(dataset_dict, image)

        if self.is_train and self.cp_enabled and "annotations" in dataset_dict:
            image, dataset_dict["annotations"] = self._paste_instances(
                image, dataset_dict["annotations"]
            )

        if self.color_jitter is not None:
            image = np.asarray(self.color_jitter(Image.fromarray(image)))

        if self.crop_gen is None:
            image, transforms = T.apply_transform_gens(self.tfm_gens, image)
        else:
            if np.random.rand() > 0.5:
                image, transforms = T.apply_transform_gens(self.tfm_gens, image)
            else:
                image, transforms = T.apply_transform_gens(
                    self.tfm_gens[:-1] + self.crop_gen + self.tfm_gens[-1:], image
                )

        image_shape = image.shape[:2]
        if self.hardneg_enabled and self._hardneg_patches and self._rng.random() < self.hardneg_prob:
            image = self._paste_hardneg_patch(image)

        dataset_dict["image"] = torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1)))

        if not self.is_train:
            dataset_dict.pop("annotations", None)
            return dataset_dict

        if "annotations" in dataset_dict:
            for anno in dataset_dict["annotations"]:
                anno.pop("segmentation", None)
                anno.pop("keypoints", None)

            raw_annos = [obj for obj in dataset_dict.pop("annotations") if obj.get("iscrowd", 0) == 0]
            n_real = len(raw_annos)
            iid = dataset_dict.get("image_id")
            if iid is not None and iid in self._pseudo_by_id:
                raw_annos = raw_annos + copy.deepcopy(self._pseudo_by_id[iid])

            annos = [utils.transform_instance_annotations(obj, transforms, image_shape) for obj in raw_annos]
            instances = utils.annotations_to_instances(annos, image_shape)
            instances = utils.filter_empty_instances(instances)
            if iid is not None and iid in self._pseudo_by_id and len(instances) > 0:
                w = torch.ones(len(instances), dtype=torch.float32)
                if len(instances) > n_real:
                    w[n_real:] = self.pseudo_weight
                instances.set("gt_weights", w)
            dataset_dict["instances"] = instances

        return dataset_dict

    def _paste_hardneg_patch(self, image: np.ndarray) -> np.ndarray:
        patch = self._rng.choice(self._hardneg_patches)
        h, w = image.shape[:2]
        ch, cw = patch.shape[:2]
        ch = min(ch, h - 2)
        cw = min(cw, w - 2)
        if ch < 4 or cw < 4:
            return image
        patch = np.array(Image.fromarray(patch).resize((cw, ch), Image.BILINEAR))
        y1 = self._rng.randint(0, max(0, h - ch))
        x1 = self._rng.randint(0, max(0, w - cw))
        y2, x2 = y1 + ch, x1 + cw
        alpha = self._rng.uniform(0.75, 1.0)
        out = image.copy()
        out[y1:y2, x1:x2] = (alpha * patch + (1 - alpha) * out[y1:y2, x1:x2]).astype(np.uint8)
        return out
