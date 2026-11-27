import torch
from detectron2.modeling import META_ARCH_REGISTRY

from diffusiondet.detector import DiffusionDet
from diffusiondet.util.box_ops import box_cxcywh_to_xyxy
from diffusiondet.util.misc import nested_tensor_from_tensor_list


@META_ARCH_REGISTRY.register()
class DiffusionDetDNPos(DiffusionDet):
    """
    DiffusionDet variant with a positive-only denoising auxiliary branch.
    This keeps original code untouched and can be enabled by config.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        self.dnpos_enabled = cfg.MODEL.DiffusionDet.DNPOS_ENABLED
        self.dnpos_num_queries = cfg.MODEL.DiffusionDet.DNPOS_NUM_QUERIES
        self.dnpos_box_noise_scale = cfg.MODEL.DiffusionDet.DNPOS_BOX_NOISE_SCALE
        self.dnpos_loss_weight = cfg.MODEL.DiffusionDet.DNPOS_LOSS_WEIGHT
        self.dnpos_use_aux = cfg.MODEL.DiffusionDet.DNPOS_USE_AUX
        self.dnpos_fusion = bool(getattr(cfg.MODEL.DiffusionDet, "DNPOS_FUSION", False))
        from revision_runtime import derived_seed
        self._dnpos_generator = torch.Generator(device=self.device)
        self._dnpos_generator.manual_seed(derived_seed(cfg.SEED, "dnpos"))

    def _build_dnpos_boxes(self, targets, return_metadata=False):
        """Sample the training branch; optionally expose its exact diagnostic trace."""
        bs = len(targets)
        dn_boxes = torch.zeros(bs, self.dnpos_num_queries, 4, device=self.device)
        valid = False
        trace = [] if return_metadata else None
        for i, target in enumerate(targets):
            gt_boxes = target["boxes"]  # normalized cxcywh
            if gt_boxes.numel() == 0:
                # keep zero tensor for empty images; criterion will naturally yield zero positives
                if return_metadata:
                    trace.append({"coordinate_format": "normalized_cxcywh",
                                  "source_gt_indices": torch.full((self.dnpos_num_queries,), -1, dtype=torch.long, device=self.device),
                                  "boxes_preclip": dn_boxes[i].clone(), "boxes_postclip": dn_boxes[i].clone(),
                                  "clipped_mask": torch.zeros_like(dn_boxes[i], dtype=torch.bool),
                                  "repeat_counts": torch.zeros(0, dtype=torch.long, device=self.device)})
                continue
            valid = True
            num_gt = gt_boxes.shape[0]
            idx = torch.randint(0, num_gt, (self.dnpos_num_queries,), device=self.device, generator=self._dnpos_generator)
            sampled = gt_boxes[idx].clone()

            # Positive-only noise: small local jitter around GT boxes.
            noise = torch.randn(sampled.shape, dtype=sampled.dtype, device=sampled.device, generator=self._dnpos_generator)
            noise[:, :2] = noise[:, :2] * sampled[:, 2:] * self.dnpos_box_noise_scale
            noise[:, 2:] = noise[:, 2:] * sampled[:, 2:] * self.dnpos_box_noise_scale * 0.5
            sampled = sampled + noise
            if return_metadata:
                boxes_preclip = sampled.clone()
            sampled[:, :2] = sampled[:, :2].clamp(0.0, 1.0)
            sampled[:, 2:] = sampled[:, 2:].clamp(1e-4, 1.0)
            dn_boxes[i] = sampled
            if return_metadata:
                trace.append({"coordinate_format": "normalized_cxcywh",
                              "source_gt_indices": idx.clone(), "boxes_preclip": boxes_preclip,
                              "boxes_postclip": sampled.clone(), "clipped_mask": boxes_preclip != sampled,
                              "repeat_counts": torch.bincount(idx, minlength=num_gt)})
        if return_metadata:
            return dn_boxes, valid, trace
        return dn_boxes, valid

    def _weight_main_losses(self, losses):
        weighted = {}
        for k, v in losses.items():
            if k in self.criterion.weight_dict:
                weighted[k] = v * self.criterion.weight_dict[k]
            else:
                weighted[k] = v
        return weighted

    def _collect_dnpos_losses(self, dn_losses):
        out = {}
        for k, v in dn_losses.items():
            if not (
                k.startswith("loss_ce")
                or k.startswith("loss_bbox")
                or k.startswith("loss_giou")
                or k.startswith("loss_attr")
                or k.startswith("loss_iou_quality")
            ):
                continue
            scale = self.criterion.weight_dict[k] if k in self.criterion.weight_dict else 1.0
            out[f"{k}_dnpos"] = v * scale * self.dnpos_loss_weight
        return out

    @staticmethod
    def _split_stack_query_dim(stacked, num_main):
        if stacked is None:
            return None, None
        return stacked[:, :, :num_main, ...], stacked[:, :, num_main:, ...]

    @staticmethod
    def _build_fusion_attn_mask(num_main, num_dn, device):
        total = num_main + num_dn
        mask = torch.zeros((total, total), dtype=torch.bool, device=device)
        mask[:num_main, num_main:] = True
        return mask

    def _build_output_dict(
        self, outputs_class, outputs_coord, outputs_granularity, outputs_attr, outputs_hcs, outputs_iou, include_aux
    ):
        output = {"pred_logits": outputs_class[-1], "pred_boxes": outputs_coord[-1]}
        if outputs_granularity is not None:
            output["pred_granularity"] = outputs_granularity[-1]
        if outputs_attr is not None:
            output["pred_attr"] = outputs_attr[-1]
        if outputs_hcs is not None:
            for k, v in outputs_hcs.items():
                output[f"pred_hcs_{k}"] = v[-1]
        if outputs_iou is not None:
            output["pred_iou"] = outputs_iou[-1]
        if include_aux and self.deep_supervision:
            output["aux_outputs"] = [{"pred_logits": a, "pred_boxes": b} for a, b in zip(outputs_class[:-1], outputs_coord[:-1])]
            if outputs_granularity is not None:
                for i, g in enumerate(outputs_granularity[:-1]):
                    output["aux_outputs"][i]["pred_granularity"] = g
            if outputs_attr is not None:
                for i, a in enumerate(outputs_attr[:-1]):
                    output["aux_outputs"][i]["pred_attr"] = a
            if outputs_hcs is not None:
                for i in range(len(output["aux_outputs"])):
                    for k, v in outputs_hcs.items():
                        output["aux_outputs"][i][f"pred_hcs_{k}"] = v[i]
            if outputs_iou is not None:
                for i, iou in enumerate(outputs_iou[:-1]):
                    output["aux_outputs"][i]["pred_iou"] = iou
        return output

    def forward(self, batched_inputs, do_postprocess=True):
        images, images_whwh = self.preprocess_image(batched_inputs)
        if isinstance(images, (list, torch.Tensor)):
            images = nested_tensor_from_tensor_list(images)

        src = self.backbone(images.tensor)
        features = [src[f] for f in self.in_features]

        if not self.training:
            return self.ddim_sample(batched_inputs, features, images_whwh, images)

        gt_instances = [x["instances"].to(self.device) for x in batched_inputs]
        targets, x_boxes, _, t = self.prepare_targets(gt_instances, batched_inputs)
        t = t.squeeze(-1)
        x_boxes = x_boxes * images_whwh[:, None, :]

        if self.dnpos_enabled and self.dnpos_fusion:
            dn_boxes_norm, has_gt = self._build_dnpos_boxes(targets)
            if has_gt:
                dn_boxes_xyxy = box_cxcywh_to_xyxy(dn_boxes_norm) * images_whwh[:, None, :]
                num_main = x_boxes.shape[1]
                num_dn = dn_boxes_xyxy.shape[1]
                all_boxes = torch.cat((x_boxes, dn_boxes_xyxy), dim=1)
                attn_mask = self._build_fusion_attn_mask(num_main, num_dn, all_boxes.device)
                head_outputs = self.head(features, all_boxes, t, None, attn_mask=attn_mask, image_whwh=images_whwh)
                all_cls, all_box, all_gran, all_attr, all_hcs, all_iou = head_outputs
                outputs_class, dn_cls = self._split_stack_query_dim(all_cls, num_main)
                outputs_coord, dn_box = self._split_stack_query_dim(all_box, num_main)
                outputs_granularity, _ = self._split_stack_query_dim(all_gran, num_main)
                outputs_attr, dn_attr = self._split_stack_query_dim(all_attr, num_main)
                outputs_iou, dn_iou = self._split_stack_query_dim(all_iou, num_main)
                outputs_hcs = None
                dn_hcs = None
                if all_hcs is not None:
                    outputs_hcs = {}
                    dn_hcs = {}
                    for k, v in all_hcs.items():
                        outputs_hcs[k], dn_hcs[k] = self._split_stack_query_dim(v, num_main)
                output = self._build_output_dict(
                    outputs_class, outputs_coord, outputs_granularity, outputs_attr, outputs_hcs, outputs_iou, include_aux=True
                )
                dn_output = self._build_output_dict(
                    dn_cls, dn_box, None, dn_attr, dn_hcs, dn_iou, include_aux=self.dnpos_use_aux
                )
            else:
                head_outputs = self.head(features, x_boxes, t, None, image_whwh=images_whwh)
                outputs_class, outputs_coord, outputs_granularity, outputs_attr, outputs_hcs, outputs_iou = head_outputs
                output = self._build_output_dict(
                    outputs_class, outputs_coord, outputs_granularity, outputs_attr, outputs_hcs, outputs_iou, include_aux=True
                )
                dn_output = None
        else:
            head_outputs = self.head(features, x_boxes, t, None, image_whwh=images_whwh)
            outputs_class, outputs_coord, outputs_granularity, outputs_attr, outputs_hcs, outputs_iou = head_outputs
            output = self._build_output_dict(
                outputs_class, outputs_coord, outputs_granularity, outputs_attr, outputs_hcs, outputs_iou, include_aux=True
            )
            dn_output = None

        loss_dict = self._weight_main_losses(self.criterion(output, targets))

        if self.dnpos_enabled:
            if self.dnpos_fusion:
                if dn_output is not None:
                    dn_losses = self.criterion(dn_output, targets)
                    loss_dict.update(self._collect_dnpos_losses(dn_losses))
            else:
                dn_boxes_norm, has_gt = self._build_dnpos_boxes(targets)
                if has_gt:
                    dn_boxes_xyxy = box_cxcywh_to_xyxy(dn_boxes_norm) * images_whwh[:, None, :]
                    from revision_runtime import isolated_torch_generator
                    with isolated_torch_generator(self._dnpos_generator):
                        dn_head_outputs = self.head(features, dn_boxes_xyxy, t, None, image_whwh=images_whwh)
                        dn_cls, dn_box, _, dn_attr, dn_hcs, dn_iou = dn_head_outputs
                        dn_output = self._build_output_dict(
                            dn_cls, dn_box, None, dn_attr, dn_hcs, dn_iou, include_aux=self.dnpos_use_aux
                        )
                        dn_losses = self.criterion(dn_output, targets)
                    loss_dict.update(self._collect_dnpos_losses(dn_losses))

        return loss_dict
