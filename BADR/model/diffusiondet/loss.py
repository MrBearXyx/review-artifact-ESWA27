# ========================================
# Modified by Shoufa Chen
# ========================================
# Modified by Peize Sun, Rufeng Zhang
# Contact: {sunpeize, cxrfzhang}@foxmail.com
#
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
DiffusionDet model and criterion classes.
"""
import json
import torch
import torch.nn.functional as F
from torch import nn
from fvcore.nn import sigmoid_focal_loss_jit
import torchvision.ops as ops
from .util import box_ops
from .util.misc import get_world_size, is_dist_avail_and_initialized
from .util.box_ops import box_cxcywh_to_xyxy, box_xyxy_to_cxcywh, generalized_box_iou


class SetCriterionDynamicK(nn.Module):
    """ This class computes the loss for DiffusionDet.
    The process happens in two steps:
        1) we compute dynamic-k assignments between ground truth boxes and model outputs
        2) we supervise each pair of matched ground-truth / prediction (supervise class and box)
    """
    def __init__(self, cfg, num_classes, matcher, weight_dict, eos_coef, losses, use_focal):
        """ Create the criterion.
        Parameters:
            num_classes: number of object categories, omitting the special no-object category
            matcher: module able to compute a matching between targets and proposals
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            eos_coef: relative classification weight applied to the no-object category
            losses: list of all the losses to be applied. See get_loss for list of available losses.
        """
        super().__init__()
        self.cfg = cfg
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.eos_coef = eos_coef
        self.losses = losses
        self.use_focal = use_focal
        self.use_fed_loss = cfg.MODEL.DiffusionDet.USE_FED_LOSS
        self.use_vfl = cfg.MODEL.DiffusionDet.USE_VFL
        self.use_seesaw = cfg.MODEL.DiffusionDet.USE_SEESAW
        self.pu_enabled = cfg.MODEL.DiffusionDet.MISSING_LABEL_PU_ENABLED
        self.pu_score_tau = float(cfg.MODEL.DiffusionDet.PU_SCORE_TAU)
        self.pu_max_gt_iou = float(cfg.MODEL.DiffusionDet.PU_MAX_GT_IOU)
        self.pu_neg_discount = float(cfg.MODEL.DiffusionDet.PU_NEG_DISCOUNT)
        self.vfl_alpha = float(cfg.MODEL.DiffusionDet.VFL_ALPHA)
        self.vfl_gamma = float(cfg.MODEL.DiffusionDet.VFL_GAMMA)
        self.seesaw_p = float(cfg.MODEL.DiffusionDet.SEESAW_P)
        self.seesaw_q = float(cfg.MODEL.DiffusionDet.SEESAW_Q)
        self.attr_enabled = getattr(cfg.MODEL.DiffusionDet, "ATTR_HEAD_ENABLED", False)
        self.iou_quality_enabled = bool(getattr(cfg.MODEL.DiffusionDet, "IOU_QUALITY_ENABLED", False))
        self.hcs_enabled = bool(getattr(cfg.MODEL.DiffusionDet, "HCS_ENABLED", False))
        self.hcs_mode = str(getattr(cfg.MODEL.DiffusionDet, "HCS_MODE", "flat"))
        self.hcs_uncertainty = bool(getattr(cfg.MODEL.DiffusionDet, "HCS_UNCERTAINTY", False))
        self.hcs_uncert_min_weight = float(getattr(cfg.MODEL.DiffusionDet, "HCS_UNCERT_MIN_WEIGHT", 0.2))
        self.hcs_has_hierarchy = self.hcs_enabled and self.hcs_mode in ("hierarchy", "uncertainty")
        if self.hcs_has_hierarchy:
            hpath = (getattr(cfg.MODEL.DiffusionDet, "HCS_HIERARCHY_FILE", "") or "").strip()
            if not hpath:
                raise ValueError("HCS hierarchy mode requires MODEL.DiffusionDet.HCS_HIERARCHY_FILE")
            with open(hpath, "r", encoding="utf-8") as f:
                hdata = json.load(f)
            self.register_buffer("hcs_fine_to_mid", torch.tensor(hdata["fine_to_mid"], dtype=torch.long))
            self.register_buffer("hcs_fine_to_coarse", torch.tensor(hdata["fine_to_coarse"], dtype=torch.long))
            self.hcs_num_mid = len(hdata["mid_labels"])
            self.hcs_num_coarse = len(hdata["coarse_labels"])
        self.attr_targets = None  # [K, A] float buffer
        if self.attr_enabled:
            attr_file = (getattr(cfg.MODEL.DiffusionDet, "ATTR_DECOMP_FILE", "") or "").strip()
            if attr_file:
                try:
                    import yaml
                    from pathlib import Path
                    with open(Path(attr_file), "r", encoding="utf-8") as f:
                        spec = yaml.safe_load(f)
                    mat = torch.tensor(spec["targets"], dtype=torch.float32)
                    assert mat.shape[0] == num_classes, f"attr targets rows {mat.shape[0]} != num_classes {num_classes}"
                    self.register_buffer("attr_targets", mat)
                except Exception as e:
                    raise RuntimeError(f"Failed to load ATTR_DECOMP_FILE={attr_file}: {e}") from e
        self.granularity_enabled = cfg.MODEL.DiffusionDet.GRANULARITY_ENABLED
        self.granularity_router_enabled = cfg.MODEL.DiffusionDet.GRANULARITY_ROUTER_ENABLED and self.granularity_enabled
        self.granularity_router_supervised = cfg.MODEL.DiffusionDet.GRANULARITY_ROUTER_SUPERVISED
        self.granularity_entropy_weight = cfg.MODEL.DiffusionDet.GRANULARITY_ENTROPY_WEIGHT
        self.granularity_num_experts = cfg.MODEL.DiffusionDet.GRANULARITY_NUM_EXPERTS
        if self.use_fed_loss:
            self.fed_loss_num_classes = 50
            from detectron2.data.detection_utils import get_fed_loss_cls_weights
            cls_weight_fun = lambda: get_fed_loss_cls_weights(dataset_names=cfg.DATASETS.TRAIN, freq_weight_power=cfg.MODEL.ROI_BOX_HEAD.FED_LOSS_FREQ_WEIGHT_POWER)  # noqa
            fed_loss_cls_weights = cls_weight_fun()
            assert (
                    len(fed_loss_cls_weights) == self.num_classes
            ), "Please check the provided fed_loss_cls_weights. Their size should match num_classes"
            self.register_buffer("fed_loss_cls_weights", fed_loss_cls_weights)

        if self.use_focal:
            self.focal_loss_alpha = cfg.MODEL.DiffusionDet.ALPHA
            self.focal_loss_gamma = cfg.MODEL.DiffusionDet.GAMMA
        else:
            empty_weight = torch.ones(self.num_classes + 1)
            empty_weight[-1] = self.eos_coef
            self.register_buffer('empty_weight', empty_weight)

        self.seesaw_cb_weight = None
        if self.use_seesaw:
            freq_path = (getattr(cfg.MODEL.DiffusionDet, "CLASS_FREQ_FILE", "") or "").strip()
            if not freq_path:
                raise ValueError("USE_SEESAW=True requires MODEL.DiffusionDet.CLASS_FREQ_FILE")
            import json
            from pathlib import Path
            with open(Path(freq_path), "r", encoding="utf-8") as f:
                fdata = json.load(f)
            counts = torch.tensor(fdata["counts"], dtype=torch.float32)
            counts = counts.clamp(min=1.0)
            beta = 0.9999
            eff_num = 1.0 - torch.pow(beta, counts)
            cb = (1.0 - beta) / eff_num
            cb = cb / cb.mean()
            cb = torch.pow(cb, self.seesaw_p).clamp(max=10.0)
            self.seesaw_cb_weight = cb

    # copy-paste from https://github.com/facebookresearch/detectron2/blob/main/detectron2/modeling/roi_heads/fast_rcnn.py#L356
    def get_fed_loss_classes(self, gt_classes, num_fed_loss_classes, num_classes, weight):
        """
        Args:
            gt_classes: a long tensor of shape R that contains the gt class label of each proposal.
            num_fed_loss_classes: minimum number of classes to keep when calculating federated loss.
            Will sample negative classes if number of unique gt_classes is smaller than this value.
            num_classes: number of foreground classes
            weight: probabilities used to sample negative classes
        Returns:
            Tensor:
                classes to keep when calculating the federated loss, including both unique gt
                classes and sampled negative classes.
        """
        unique_gt_classes = torch.unique(gt_classes)
        prob = unique_gt_classes.new_ones(num_classes + 1).float()
        prob[-1] = 0
        if len(unique_gt_classes) < num_fed_loss_classes:
            prob[:num_classes] = weight.float().clone()
            prob[unique_gt_classes] = 0
            sampled_negative_classes = torch.multinomial(
                prob, num_fed_loss_classes - len(unique_gt_classes), replacement=False
            )
            fed_loss_classes = torch.cat([unique_gt_classes, sampled_negative_classes])
        else:
            fed_loss_classes = unique_gt_classes
        return fed_loss_classes

    def loss_labels(self, outputs, targets, indices, num_boxes, log=False):
        """Classification loss (NLL)
        targets dicts must contain the key "labels" containing a tensor of dim [nb_target_boxes]
        """
        assert 'pred_logits' in outputs
        src_logits = outputs['pred_logits'].float()
        pred_boxes = outputs.get("pred_boxes")
        if pred_boxes is not None:
            pred_boxes = pred_boxes.float()
        batch_size = len(targets)
        num_queries = src_logits.shape[1]

        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                      dtype=torch.int64, device=src_logits.device)
        src_logits_list = []
        target_classes_o_list = []
        for batch_idx in range(batch_size):
            valid_query = self._get_query_indices(indices[batch_idx][0])
            gt_multi_idx = indices[batch_idx][1]
            if len(gt_multi_idx) == 0:
                continue
            bz_src_logits = src_logits[batch_idx]
            target_classes_o = targets[batch_idx]["labels"]
            target_classes[batch_idx, valid_query] = target_classes_o[gt_multi_idx]

            src_logits_list.append(bz_src_logits[valid_query])
            target_classes_o_list.append(target_classes_o[gt_multi_idx])

        if self.use_focal or self.use_fed_loss or self.use_vfl or self.use_seesaw:
            num_boxes = torch.cat(target_classes_o_list).shape[0] if len(target_classes_o_list) != 0 else 1

            target_classes_onehot = torch.zeros([src_logits.shape[0], src_logits.shape[1], self.num_classes + 1],
                                                  dtype=src_logits.dtype, layout=src_logits.layout,
                                                  device=src_logits.device)
            target_classes_onehot.scatter_(2, target_classes.unsqueeze(-1), 1)

            gt_classes = torch.argmax(target_classes_onehot, dim=-1)
            target_classes_onehot_fg = target_classes_onehot[:, :, :-1]

            # Plain focal supervision needs neither IoU targets nor host-side query loops.
            target_soft = target_classes_onehot_fg
            if self.use_vfl:
                target_soft = torch.zeros_like(target_classes_onehot_fg)
                if pred_boxes is not None:
                    for batch_idx in range(batch_size):
                        valid_query = self._get_query_indices(indices[batch_idx][0])
                        gt_multi_idx = indices[batch_idx][1]
                        if len(gt_multi_idx) == 0:
                            continue
                        pb = pred_boxes[batch_idx][valid_query]
                        gt_xyxy = targets[batch_idx]["boxes_xyxy"][gt_multi_idx]
                        iou = torch.diag(ops.box_iou(pb, gt_xyxy)).clamp(0.0, 1.0)
                        labels = targets[batch_idx]["labels"][gt_multi_idx]
                        target_soft[batch_idx, valid_query, :] = 0
                        target_soft[batch_idx, valid_query, labels] = iou.to(target_soft.dtype)
            max_iou_to_gt = None
            if self.pu_enabled and pred_boxes is not None:
                max_iou_to_gt = torch.zeros(batch_size, num_queries, device=src_logits.device, dtype=src_logits.dtype)
                for batch_idx in range(batch_size):
                    gt_xyxy = targets[batch_idx]["boxes_xyxy"]
                    if gt_xyxy.numel():
                        max_iou_to_gt[batch_idx] = ops.box_iou(pred_boxes[batch_idx], gt_xyxy).max(dim=1).values

            src_logits_flat = src_logits.flatten(0, 1)
            target_fg_flat = target_soft.flatten(0, 1)
            target_hard_flat = target_classes_onehot_fg.flatten(0, 1)

            if self.use_vfl:
                pred_sigmoid = src_logits_flat.sigmoid()
                focal_weight = target_fg_flat * (target_fg_flat > 0).float() + (
                    self.vfl_alpha * pred_sigmoid.pow(self.vfl_gamma) * (1.0 - target_fg_flat)
                )
                cls_loss = F.binary_cross_entropy_with_logits(src_logits_flat, target_fg_flat, reduction="none") * focal_weight
            elif self.use_focal:
                cls_loss = sigmoid_focal_loss_jit(
                    src_logits_flat, target_hard_flat, alpha=self.focal_loss_alpha, gamma=self.focal_loss_gamma, reduction="none"
                )
            else:
                cls_loss = F.binary_cross_entropy_with_logits(src_logits_flat, target_hard_flat, reduction="none")

            if self.use_seesaw and self.seesaw_cb_weight is not None:
                w = self.seesaw_cb_weight.view(1, -1).to(cls_loss.device)
                pos_mask = target_hard_flat > 0.5
                cls_loss = cls_loss * (pos_mask.float() * w + (1.0 - pos_mask.float()))

            if self.pu_enabled and pred_boxes is not None:
                pred_sig_all = src_logits.sigmoid()
                max_score, _ = pred_sig_all.max(dim=-1)
                unmatched = target_classes_onehot_fg.sum(dim=-1) < 0.5
                pu_mask = unmatched & (max_score > self.pu_score_tau) & (max_iou_to_gt < self.pu_max_gt_iou)
                pu_flat = pu_mask.reshape(-1, 1).expand_as(cls_loss)
                cls_loss = cls_loss * torch.where(pu_flat, torch.full_like(cls_loss, self.pu_neg_discount), torch.ones_like(cls_loss))

            B, Q, C = src_logits.shape
            if self.hcs_uncertainty and "pred_hcs_z_norm" in outputs:
                z_norm = outputs["pred_hcs_z_norm"].clamp(0.0, 1.0).detach()
                u_w = self.hcs_uncert_min_weight + (1.0 - self.hcs_uncert_min_weight) * z_norm
                cls_loss = (cls_loss.view(B, Q, -1) * u_w.unsqueeze(-1)).view(-1, C)

            if any("gt_weights" in t for t in targets if isinstance(t, dict)):
                wq = torch.ones(B, Q, 1, device=cls_loss.device, dtype=cls_loss.dtype)
                for batch_idx in range(B):
                    valid_query = self._get_query_indices(indices[batch_idx][0])
                    gt_multi_idx = indices[batch_idx][1]
                    if len(gt_multi_idx) == 0:
                        continue
                    gw = targets[batch_idx]["gt_weights"][gt_multi_idx].to(cls_loss.device)
                    wq[batch_idx, valid_query, 0] = gw
                cls_loss = (cls_loss.view(B, Q, -1) * wq).view(-1, C)

            gt_classes_flat = gt_classes.flatten(0, 1)
            if self.use_fed_loss:
                K = self.num_classes
                N = src_logits_flat.shape[0]
                fed_loss_classes = self.get_fed_loss_classes(
                    gt_classes_flat,
                    num_fed_loss_classes=self.fed_loss_num_classes,
                    num_classes=K,
                    weight=self.fed_loss_cls_weights,
                )
                fed_loss_classes_mask = fed_loss_classes.new_zeros(K + 1)
                fed_loss_classes_mask[fed_loss_classes] = 1
                fed_loss_classes_mask = fed_loss_classes_mask[:K]
                weight = fed_loss_classes_mask.view(1, K).expand(N, K).float()

                loss_ce = torch.sum(cls_loss * weight) / num_boxes
            else:
                loss_ce = torch.sum(cls_loss) / num_boxes

            losses = {'loss_ce': loss_ce}
        else:
            raise NotImplementedError

        return losses

    def loss_hcs_hierarchy(self, outputs, targets, indices, num_boxes, log=False):
        if not self.hcs_has_hierarchy:
            z = outputs["pred_logits"].sum() * 0
            return {"loss_hcs_mid": z, "loss_hcs_coarse": z, "loss_hcs_consistency": z}
        if "pred_hcs_logits_mid" not in outputs or "pred_hcs_logits_coarse" not in outputs:
            z = outputs["pred_logits"].sum() * 0
            return {"loss_hcs_mid": z, "loss_hcs_coarse": z, "loss_hcs_consistency": z}

        logits_fine = outputs["pred_logits"]
        logits_mid = outputs["pred_hcs_logits_mid"]
        logits_coarse = outputs["pred_hcs_logits_coarse"]
        mid_losses = []
        coarse_losses = []
        consistency_losses = []

        for batch_idx in range(len(targets)):
            valid_query = self._get_query_indices(indices[batch_idx][0])
            gt_multi_idx = indices[batch_idx][1]
            if len(gt_multi_idx) == 0:
                continue
            fine_labels = targets[batch_idx]["labels"][gt_multi_idx]
            mid_labels = self.hcs_fine_to_mid[fine_labels]
            coarse_labels = self.hcs_fine_to_coarse[fine_labels]

            pred_mid = logits_mid[batch_idx][valid_query]
            pred_coarse = logits_coarse[batch_idx][valid_query]
            pred_fine = logits_fine[batch_idx][valid_query]

            mid_losses.append(F.cross_entropy(pred_mid, mid_labels, reduction="mean"))
            coarse_losses.append(F.cross_entropy(pred_coarse, coarse_labels, reduction="mean"))

            fine_prob = pred_fine.sigmoid()
            agg_mid = torch.zeros(pred_fine.shape[0], self.hcs_num_mid, device=pred_fine.device, dtype=pred_fine.dtype)
            agg_coarse = torch.zeros(
                pred_fine.shape[0], self.hcs_num_coarse, device=pred_fine.device, dtype=pred_fine.dtype
            )
            for fine_idx in range(self.num_classes):
                agg_mid[:, self.hcs_fine_to_mid[fine_idx]] += fine_prob[:, fine_idx]
                agg_coarse[:, self.hcs_fine_to_coarse[fine_idx]] += fine_prob[:, fine_idx]
            agg_mid = (agg_mid / agg_mid.sum(dim=-1, keepdim=True).clamp_min(1e-6)).clamp(1e-6, 1.0)
            agg_coarse = (agg_coarse / agg_coarse.sum(dim=-1, keepdim=True).clamp_min(1e-6)).clamp(1e-6, 1.0)
            mid_prob = logits_mid[batch_idx][valid_query].softmax(dim=-1).clamp(1e-6, 1.0)
            coarse_prob = logits_coarse[batch_idx][valid_query].softmax(dim=-1).clamp(1e-6, 1.0)
            kl_mid = F.kl_div(mid_prob.log(), agg_mid, reduction="batchmean")
            kl_coarse = F.kl_div(coarse_prob.log(), agg_coarse, reduction="batchmean")
            consistency_losses.append(0.5 * (kl_mid + kl_coarse))

        if len(mid_losses) == 0:
            z = logits_fine.sum() * 0
            return {"loss_hcs_mid": z, "loss_hcs_coarse": z, "loss_hcs_consistency": z}

        return {
            "loss_hcs_mid": torch.stack(mid_losses).mean(),
            "loss_hcs_coarse": torch.stack(coarse_losses).mean(),
            "loss_hcs_consistency": torch.stack(consistency_losses).mean(),
        }

    def loss_iou_quality(self, outputs, targets, indices, num_boxes, log=False):
        if not self.iou_quality_enabled or "pred_iou" not in outputs:
            z = outputs["pred_logits"].sum() * 0
            return {"loss_iou_quality": z}
        pred_iou = outputs["pred_iou"].squeeze(-1)
        pred_boxes = outputs.get("pred_boxes")
        losses_vec = []
        for batch_idx in range(len(targets)):
            valid_query = self._get_query_indices(indices[batch_idx][0])
            gt_multi_idx = indices[batch_idx][1]
            if len(gt_multi_idx) == 0:
                continue
            pr = pred_iou[batch_idx, valid_query]
            pb = pred_boxes[batch_idx][valid_query]
            gt_xyxy = targets[batch_idx]["boxes_xyxy"][gt_multi_idx]
            target_iou = torch.diag(ops.box_iou(pb, gt_xyxy)).clamp(0.0, 1.0)
            losses_vec.append(F.binary_cross_entropy_with_logits(pr, target_iou, reduction="mean"))
        if not losses_vec:
            z = pred_iou.sum() * 0
            return {"loss_iou_quality": z}
        return {"loss_iou_quality": torch.stack(losses_vec).mean()}

    def loss_attr(self, outputs, targets, indices, num_boxes, log=False):
        if not self.attr_enabled or self.attr_targets is None or "pred_attr" not in outputs:
            z = outputs["pred_logits"].sum() * 0
            return {"loss_attr": z}
        pred = outputs["pred_attr"]
        tgt_mat = self.attr_targets.to(pred.device)
        losses_vec = []
        for batch_idx in range(len(targets)):
            valid_query = self._get_query_indices(indices[batch_idx][0])
            gt_multi_idx = indices[batch_idx][1]
            if len(gt_multi_idx) == 0:
                continue
            labs = targets[batch_idx]["labels"][gt_multi_idx].long()
            attr_tgt = tgt_mat[labs]
            pr = pred[batch_idx, valid_query]
            losses_vec.append(F.binary_cross_entropy_with_logits(pr, attr_tgt, reduction="mean"))
        if not losses_vec:
            z = outputs["pred_attr"].sum() * 0
            return {"loss_attr": z}
        return {"loss_attr": torch.stack(losses_vec).mean()}

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        """Compute the losses related to the bounding boxes, the L1 regression loss and the GIoU loss
           targets dicts must contain the key "boxes" containing a tensor of dim [nb_target_boxes, 4]
           The target boxes are expected in format (center_x, center_y, w, h), normalized by the image size.
        """
        with torch.autocast(device_type=outputs["pred_boxes"].device.type, enabled=False):
            assert 'pred_boxes' in outputs
            # idx = self._get_src_permutation_idx(indices)
            src_boxes = outputs['pred_boxes'].float()

            batch_size = len(targets)
            pred_box_list = []
            pred_norm_box_list = []
            tgt_box_list = []
            tgt_box_xyxy_list = []
            gw_list = []
            for batch_idx in range(batch_size):
                valid_query = self._get_query_indices(indices[batch_idx][0])
                gt_multi_idx = indices[batch_idx][1]
                if len(gt_multi_idx) == 0:
                    continue
                bz_image_whwh = targets[batch_idx]['image_size_xyxy'].float()
                bz_src_boxes = src_boxes[batch_idx]
                bz_target_boxes = targets[batch_idx]["boxes"].float()  # normalized (cx, cy, w, h)
                bz_target_boxes_xyxy = targets[batch_idx]["boxes_xyxy"].float()  # absolute (x1, y1, x2, y2)
                pred_box_list.append(bz_src_boxes[valid_query])
                pred_norm_box_list.append(bz_src_boxes[valid_query] / bz_image_whwh)  # normalize (x1, y1, x2, y2)
                tgt_box_list.append(bz_target_boxes[gt_multi_idx])
                tgt_box_xyxy_list.append(bz_target_boxes_xyxy[gt_multi_idx])
                gw_list.append(targets[batch_idx]["gt_weights"][gt_multi_idx].to(bz_src_boxes.device))

            if len(pred_box_list) != 0:
                src_boxes = torch.cat(pred_box_list)
                src_boxes_norm = torch.cat(pred_norm_box_list)  # normalized (x1, y1, x2, y2)
                target_boxes = torch.cat(tgt_box_list)
                target_boxes_abs_xyxy = torch.cat(tgt_box_xyxy_list)
                gw = torch.cat(gw_list).to(dtype=src_boxes.dtype).clamp(min=1e-6)
                num_boxes = src_boxes.shape[0]

                losses = {}
                # require normalized (x1, y1, x2, y2)
                loss_bbox = F.l1_loss(src_boxes_norm, box_cxcywh_to_xyxy(target_boxes), reduction='none')
                losses['loss_bbox'] = (loss_bbox * gw.view(-1, 1)).sum() / gw.sum().clamp(min=1e-6)

                # loss_giou = giou_loss(box_ops.box_cxcywh_to_xyxy(src_boxes), box_ops.box_cxcywh_to_xyxy(target_boxes))
                loss_giou = 1 - torch.diag(box_ops.generalized_box_iou(src_boxes, target_boxes_abs_xyxy))
                losses['loss_giou'] = (loss_giou * gw).sum() / gw.sum().clamp(min=1e-6)
            else:
                losses = {'loss_bbox': src_boxes.sum() * 0,
                          'loss_giou': src_boxes.sum() * 0}

            return losses

    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def loss_granularity(self, outputs, targets, indices, num_boxes):
        if "pred_granularity" not in outputs:
            z = outputs["pred_logits"].sum() * 0
            return {"loss_granularity": z, "loss_granularity_entropy": z}
        pred_granularity = outputs["pred_granularity"]
        pred_list = []
        tgt_list = []
        for batch_idx in range(len(targets)):
            valid_query = self._get_query_indices(indices[batch_idx][0])
            gt_multi_idx = indices[batch_idx][1]
            if len(gt_multi_idx) == 0 or "granularity" not in targets[batch_idx]:
                continue
            pred_list.append(pred_granularity[batch_idx][valid_query])
            tgt_list.append(targets[batch_idx]["granularity"][gt_multi_idx])

        if len(pred_list) == 0:
            z = pred_granularity.sum() * 0
            return {"loss_granularity": z, "loss_granularity_entropy": z}

        pred_prob = torch.cat(pred_list).clamp(1e-6, 1.0 - 1e-6)
        if self.granularity_num_experts <= 2:
            pred_prob_1d = pred_prob.squeeze(-1)
            if self.granularity_router_supervised:
                tgt = torch.cat(tgt_list).float()
                loss_router = F.binary_cross_entropy(pred_prob_1d, tgt, reduction="mean")
            else:
                loss_router = pred_prob_1d.sum() * 0
            entropy = -(pred_prob_1d * torch.log(pred_prob_1d) + (1.0 - pred_prob_1d) * torch.log(1.0 - pred_prob_1d)).mean()
        else:
            pred_prob = pred_prob / pred_prob.sum(dim=-1, keepdim=True)
            if self.granularity_router_supervised:
                tgt = torch.cat(tgt_list).long()
                loss_router = F.nll_loss(torch.log(pred_prob), tgt, reduction="mean")
            else:
                loss_router = pred_prob.sum() * 0
            entropy = -(pred_prob * torch.log(pred_prob)).sum(dim=-1).mean()
        return {
            "loss_granularity": loss_router,
            "loss_granularity_entropy": -entropy,
        }

    @staticmethod
    def _get_query_indices(src_idx):
        if src_idx.dtype == torch.bool:
            return src_idx.nonzero(as_tuple=False).squeeze(1)
        return src_idx

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {
            'labels': self.loss_labels,
            'boxes': self.loss_boxes,
        }
        if self.attr_enabled:
            loss_map['attr'] = self.loss_attr
        if self.iou_quality_enabled:
            loss_map['iou_quality'] = self.loss_iou_quality
        if self.granularity_router_enabled:
            loss_map['granularity'] = self.loss_granularity
        if self.hcs_has_hierarchy:
            loss_map['hcs_hierarchy'] = self.loss_hcs_hierarchy
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    def forward(self, outputs, targets):
        """ This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
        """
        outputs_without_aux = {k: v for k, v in outputs.items() if k != 'aux_outputs'}

        # Retrieve the matching between the outputs of the last layer and the targets
        indices, _ = self.matcher(outputs_without_aux, targets)

        # Compute the average number of target boxes accross all nodes, for normalization purposes
        num_boxes = sum(len(t["labels"]) for t in targets)
        num_boxes = torch.as_tensor([num_boxes], dtype=torch.float, device=next(iter(outputs.values())).device)
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()

        # Compute all the requested losses
        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_boxes))

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if 'aux_outputs' in outputs:
            for i, aux_outputs in enumerate(outputs['aux_outputs']):
                indices, _ = self.matcher(aux_outputs, targets)
                for loss in self.losses:
                    if loss == 'masks':
                        # Intermediate masks losses are too costly to compute, we ignore them.
                        continue
                    kwargs = {}
                    if loss == 'labels':
                        # Logging is enabled only for the last layer
                        kwargs = {'log': False}
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_boxes, **kwargs)
                    l_dict = {k + f'_{i}': v for k, v in l_dict.items()}
                    losses.update(l_dict)

        return losses


class HungarianMatcherDynamicK(nn.Module):
    """This class computes an assignment between the targets and the predictions of the network
    For efficiency reasons, the targets don't include the no_object. Because of this, in general,
    there are more predictions than targets. In this case, we do a 1-to-k (dynamic) matching of the best predictions,
    while the others are un-matched (and thus treated as non-objects).
    """
    def __init__(self, cfg, cost_class: float = 1, cost_bbox: float = 1, cost_giou: float = 1, cost_mask: float = 1, use_focal: bool = False):
        """Creates the matcher
        Params:
            cost_class: This is the relative weight of the classification error in the matching cost
            cost_bbox: This is the relative weight of the L1 error of the bounding box coordinates in the matching cost
            cost_giou: This is the relative weight of the giou loss of the bounding box in the matching cost
        """
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou
        self.use_focal = use_focal
        self.use_fed_loss = cfg.MODEL.DiffusionDet.USE_FED_LOSS
        self.ota_k = cfg.MODEL.DiffusionDet.OTA_K
        self.granularity_enabled = cfg.MODEL.DiffusionDet.GRANULARITY_ENABLED
        self.granularity_num_experts = cfg.MODEL.DiffusionDet.GRANULARITY_NUM_EXPERTS
        self.part_center_radius = cfg.MODEL.DiffusionDet.GRANULARITY_PART_CENTER_RADIUS
        self.whole_center_radius = cfg.MODEL.DiffusionDet.GRANULARITY_WHOLE_CENTER_RADIUS
        self.part_cost_bbox_scale = cfg.MODEL.DiffusionDet.GRANULARITY_PART_COST_BBOX_SCALE
        self.whole_cost_bbox_scale = cfg.MODEL.DiffusionDet.GRANULARITY_WHOLE_COST_BBOX_SCALE
        self.part_cost_giou_scale = cfg.MODEL.DiffusionDet.GRANULARITY_PART_COST_GIOU_SCALE
        self.whole_cost_giou_scale = cfg.MODEL.DiffusionDet.GRANULARITY_WHOLE_COST_GIOU_SCALE
        if self.use_focal:
            self.focal_loss_alpha = cfg.MODEL.DiffusionDet.ALPHA
            self.focal_loss_gamma = cfg.MODEL.DiffusionDet.GAMMA
        assert cost_class != 0 or cost_bbox != 0 or cost_giou != 0,  "all costs cant be 0"

    def forward(self, outputs, targets):
        """ simOTA for detr"""
        with torch.no_grad(), torch.autocast(device_type=outputs["pred_boxes"].device.type, enabled=False):
            bs, num_queries = outputs["pred_logits"].shape[:2]
            # We flatten to compute the cost matrices in a batch
            if self.use_focal or self.use_fed_loss:
                out_prob = outputs["pred_logits"].float().sigmoid()  # [batch_size, num_queries, num_classes]
                out_bbox = outputs["pred_boxes"].float()  # [batch_size,  num_queries, 4]
            else:
                out_prob = outputs["pred_logits"].float().softmax(-1)  # [batch_size, num_queries, num_classes]
                out_bbox = outputs["pred_boxes"].float()  # [batch_size, num_queries, 4]

            indices = []
            matched_ids = []
            assert bs == len(targets)
            for batch_idx in range(bs):
                bz_boxes = out_bbox[batch_idx]  # [num_proposals, 4]
                bz_out_prob = out_prob[batch_idx]
                bz_tgt_ids = targets[batch_idx]["labels"]
                num_insts = len(bz_tgt_ids)
                if num_insts == 0:  # empty object in key frame
                    non_valid = torch.zeros(bz_out_prob.shape[0]).to(bz_out_prob) > 0
                    indices_batchi = (non_valid, torch.arange(0, 0).to(bz_out_prob))
                    matched_qidx = torch.arange(0, 0).to(bz_out_prob)
                    indices.append(indices_batchi)
                    matched_ids.append(matched_qidx)
                    continue

                bz_gtboxs = targets[batch_idx]['boxes'].float()  # [num_gt, 4] normalized (cx, xy, w, h)
                bz_gtboxs_abs_xyxy = targets[batch_idx]['boxes_xyxy'].float()
                bz_granularity = targets[batch_idx].get("granularity", None)
                fg_mask, is_in_boxes_and_center = self.get_in_boxes_info(
                    box_xyxy_to_cxcywh(bz_boxes),  # absolute (cx, cy, w, h)
                    box_xyxy_to_cxcywh(bz_gtboxs_abs_xyxy),  # absolute (cx, cy, w, h)
                    expanded_strides=32,
                    granularity=bz_granularity,
                )

                pair_wise_ious = ops.box_iou(bz_boxes, bz_gtboxs_abs_xyxy)

                # Compute the classification cost.
                if self.use_focal:
                    alpha = self.focal_loss_alpha
                    gamma = self.focal_loss_gamma
                    neg_cost_class = (1 - alpha) * (bz_out_prob ** gamma) * (-(1 - bz_out_prob + 1e-8).log())
                    pos_cost_class = alpha * ((1 - bz_out_prob) ** gamma) * (-(bz_out_prob + 1e-8).log())
                    cost_class = pos_cost_class[:, bz_tgt_ids] - neg_cost_class[:, bz_tgt_ids]
                elif self.use_fed_loss:
                    # focal loss degenerates to naive one
                    neg_cost_class = (-(1 - bz_out_prob + 1e-8).log())
                    pos_cost_class = (-(bz_out_prob + 1e-8).log())
                    cost_class = pos_cost_class[:, bz_tgt_ids] - neg_cost_class[:, bz_tgt_ids]
                else:
                    cost_class = -bz_out_prob[:, bz_tgt_ids]

                # Compute the L1 cost between boxes
                # image_size_out = torch.cat([v["image_size_xyxy"].unsqueeze(0) for v in targets])
                # image_size_out = image_size_out.unsqueeze(1).repeat(1, num_queries, 1).flatten(0, 1)
                # image_size_tgt = torch.cat([v["image_size_xyxy_tgt"] for v in targets])

                bz_image_size_out = targets[batch_idx]['image_size_xyxy'].float()
                bz_image_size_tgt = targets[batch_idx]['image_size_xyxy_tgt'].float()

                bz_out_bbox_ = bz_boxes / bz_image_size_out  # normalize (x1, y1, x2, y2)
                bz_tgt_bbox_ = bz_gtboxs_abs_xyxy / bz_image_size_tgt  # normalize (x1, y1, x2, y2)
                cost_bbox = torch.cdist(bz_out_bbox_, bz_tgt_bbox_, p=1)

                cost_giou = -generalized_box_iou(bz_boxes, bz_gtboxs_abs_xyxy)
                if self.granularity_enabled and bz_granularity is not None and len(bz_granularity) > 0:
                    if self.granularity_num_experts <= 2:
                        part_mask = bz_granularity > 0.5
                        whole_mask = ~part_mask
                    else:
                        part_mask = bz_granularity < 2
                        whole_mask = bz_granularity == 2
                    if part_mask.any():
                        cost_bbox[:, part_mask] *= self.part_cost_bbox_scale
                        cost_giou[:, part_mask] *= self.part_cost_giou_scale
                    if whole_mask.any():
                        cost_bbox[:, whole_mask] *= self.whole_cost_bbox_scale
                        cost_giou[:, whole_mask] *= self.whole_cost_giou_scale

                # Final cost matrix
                cost = self.cost_bbox * cost_bbox + self.cost_class * cost_class + self.cost_giou * cost_giou + 100.0 * (~is_in_boxes_and_center)
                # cost = (cost_class + 3.0 * cost_giou + 100.0 * (~is_in_boxes_and_center))  # [num_query,num_gt]
                cost[~fg_mask] = cost[~fg_mask] + 10000.0

                # if bz_gtboxs.shape[0]>0:
                indices_batchi, matched_qidx = self.dynamic_k_matching(cost, pair_wise_ious, bz_gtboxs.shape[0])

                indices.append(indices_batchi)
                matched_ids.append(matched_qidx)

        return indices, matched_ids

    def get_in_boxes_info(self, boxes, target_gts, expanded_strides, granularity=None):
        xy_target_gts = box_cxcywh_to_xyxy(target_gts)  # (x1, y1, x2, y2)

        anchor_center_x = boxes[:, 0].unsqueeze(1)
        anchor_center_y = boxes[:, 1].unsqueeze(1)

        # whether the center of each anchor is inside a gt box
        b_l = anchor_center_x > xy_target_gts[:, 0].unsqueeze(0)
        b_r = anchor_center_x < xy_target_gts[:, 2].unsqueeze(0)
        b_t = anchor_center_y > xy_target_gts[:, 1].unsqueeze(0)
        b_b = anchor_center_y < xy_target_gts[:, 3].unsqueeze(0)
        # (b_l.long()+b_r.long()+b_t.long()+b_b.long())==4 [300,num_gt] ,
        is_in_boxes = ((b_l.long() + b_r.long() + b_t.long() + b_b.long()) == 4)
        is_in_boxes_all = is_in_boxes.sum(1) > 0  # [num_query]
        # in fixed center
        if self.granularity_enabled and granularity is not None and len(granularity) == target_gts.shape[0]:
            if self.granularity_num_experts <= 2:
                center_radius = torch.where(
                    granularity > 0.5,
                    torch.full_like(granularity, self.part_center_radius),
                    torch.full_like(granularity, self.whole_center_radius),
                )
            else:
                granularity_float = granularity.float()
                center_radius = torch.where(
                    granularity_float < 2.0,
                    torch.full_like(granularity_float, self.part_center_radius),
                    torch.full_like(granularity_float, self.whole_center_radius),
                )
        else:
            center_radius = torch.full((target_gts.shape[0],), self.whole_center_radius, device=target_gts.device)
        # Modified to self-adapted sampling --- the center size depends on the size of the gt boxes
        # https://github.com/dulucas/UVO_Challenge/blob/main/Track1/detection/mmdet/core/bbox/assigners/rpn_sim_ota_assigner.py#L212
        gt_w = (xy_target_gts[:, 2] - xy_target_gts[:, 0])
        gt_h = (xy_target_gts[:, 3] - xy_target_gts[:, 1])
        b_l = anchor_center_x > (target_gts[:, 0] - (center_radius * gt_w)).unsqueeze(0)
        b_r = anchor_center_x < (target_gts[:, 0] + (center_radius * gt_w)).unsqueeze(0)
        b_t = anchor_center_y > (target_gts[:, 1] - (center_radius * gt_h)).unsqueeze(0)
        b_b = anchor_center_y < (target_gts[:, 1] + (center_radius * gt_h)).unsqueeze(0)

        is_in_centers = ((b_l.long() + b_r.long() + b_t.long() + b_b.long()) == 4)
        is_in_centers_all = is_in_centers.sum(1) > 0

        is_in_boxes_anchor = is_in_boxes_all | is_in_centers_all
        is_in_boxes_and_center = (is_in_boxes & is_in_centers)

        return is_in_boxes_anchor, is_in_boxes_and_center

    def dynamic_k_matching(self, cost, pair_wise_ious, num_gt):
        from .revision_matching import dynamic_k_assign
        return dynamic_k_assign(cost, pair_wise_ious, num_gt, self.ota_k)
