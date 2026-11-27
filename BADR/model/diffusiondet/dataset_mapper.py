# ========================================
# Modified by Shoufa Chen
# ========================================
# Modified by Peize Sun, Rufeng Zhang
# Contact: {sunpeize, cxrfzhang}@foxmail.com
#
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
import copy
import json
import logging
from pathlib import Path

import numpy as np
import torch
from PIL import Image
import torchvision.transforms as tv_transforms

from detectron2.data import detection_utils as utils
from detectron2.data import transforms as T


__all__ = ["DiffusionDetDatasetMapper"]


def build_transform_gen(cfg, is_train):
    """
    Create a list of :class:`TransformGen` from config.
    Returns:
        list[TransformGen]
    """
    if is_train:
        min_size = cfg.INPUT.MIN_SIZE_TRAIN
        max_size = cfg.INPUT.MAX_SIZE_TRAIN
        sample_style = cfg.INPUT.MIN_SIZE_TRAIN_SAMPLING
    else:
        min_size = cfg.INPUT.MIN_SIZE_TEST
        max_size = cfg.INPUT.MAX_SIZE_TEST
        sample_style = "choice"
    if sample_style == "range":
        assert len(min_size) == 2, "more than 2 ({}) min_size(s) are provided for ranges".format(len(min_size))

    logger = logging.getLogger(__name__)
    tfm_gens = []
    if is_train:
        tfm_gens.append(T.RandomFlip())
        if cfg.INPUT.LSJ.ENABLED:
            tfm_gens.append(
                T.ResizeScale(
                    min_scale=cfg.INPUT.LSJ.MIN_SCALE,
                    max_scale=cfg.INPUT.LSJ.MAX_SCALE,
                    target_height=cfg.INPUT.LSJ.IMAGE_SIZE,
                    target_width=cfg.INPUT.LSJ.IMAGE_SIZE,
                )
            )
            tfm_gens.append(T.FixedSizeCrop(crop_size=(cfg.INPUT.LSJ.IMAGE_SIZE, cfg.INPUT.LSJ.IMAGE_SIZE)))
            logger.info("Using LSJ pipeline in DiffusionDetDatasetMapper.")
            return tfm_gens
    # ResizeShortestEdge
    tfm_gens.append(T.ResizeShortestEdge(min_size, max_size, sample_style))

    if is_train:
        logger.info("TransformGens used in training: " + str(tfm_gens))
    return tfm_gens


class DiffusionDetDatasetMapper:
    """
    A callable which takes a dataset dict in Detectron2 Dataset format,
    and map it into a format used by DiffusionDet.

    The callable currently does the following:

    1. Read the image from "file_name"
    2. Applies geometric transforms to the image and annotation
    3. Find and applies suitable cropping to the image and annotation
    4. Prepare image and annotation to Tensors
    """

    def __init__(self, cfg, is_train=True):
        if cfg.INPUT.CROP.ENABLED and is_train:
            self.crop_gen = [
                T.ResizeShortestEdge([400, 500, 600], sample_style="choice"),
                T.RandomCrop(cfg.INPUT.CROP.TYPE, cfg.INPUT.CROP.SIZE),
            ]
        else:
            self.crop_gen = None

        self.tfm_gens = build_transform_gen(cfg, is_train)
        logging.getLogger(__name__).info(
            "Full TransformGens used in training: {}, crop: {}".format(str(self.tfm_gens), str(self.crop_gen))
        )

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

        pseudo_path = (getattr(cfg.MODEL.DiffusionDet, "PSEUDO_LABELS_FILE", "") or "").strip()
        self.pseudo_weight = float(getattr(cfg.MODEL.DiffusionDet, "PSEUDO_LABEL_WEIGHT", 0.3))
        self._pseudo_by_id = {}
        if is_train and pseudo_path:
            with open(Path(pseudo_path), "r", encoding="utf-8") as f:
                pdata = json.load(f)
            if isinstance(pdata, list):
                for row in pdata:
                    iid = int(row["image_id"])
                    self._pseudo_by_id.setdefault(iid, []).extend(row.get("annotations", []))
            elif isinstance(pdata, dict):
                for k, v in pdata.items():
                    self._pseudo_by_id[int(k)] = list(v) if isinstance(v, list) else v
            logging.getLogger(__name__).info(
                f"DiffusionDetDatasetMapper: pseudo labels for {len(self._pseudo_by_id)} images from {pseudo_path}"
            )

    def __call__(self, dataset_dict):
        """
        Args:
            dataset_dict (dict): Metadata of one image, in Detectron2 Dataset format.

        Returns:
            dict: a format that builtin models in detectron2 accept
        """
        dataset_dict = copy.deepcopy(dataset_dict)  # it will be modified by code below
        image = utils.read_image(dataset_dict["file_name"], format=self.img_format)
        utils.check_image_size(dataset_dict, image)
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

        image_shape = image.shape[:2]  # h, w

        # Pytorch's dataloader is efficient on torch.Tensor due to shared-memory,
        # but not efficient on large generic data structures due to the use of pickle & mp.Queue.
        # Therefore it's important to use torch.Tensor.
        dataset_dict["image"] = torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1)))

        if not self.is_train:
            # USER: Modify this if you want to keep them for some reason.
            dataset_dict.pop("annotations", None)
            return dataset_dict

        if "annotations" in dataset_dict:
            # USER: Modify this if you want to keep them for some reason.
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
