# ========================================
# Modified by Shoufa Chen
# ========================================
# Modified by Peize Sun, Rufeng Zhang
# Contact: {sunpeize, cxrfzhang}@foxmail.com
#
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
DiffusionDet Transformer class.

Copy-paste from torch.nn.Transformer with modifications:
    * positional encodings are passed in MHattention
    * extra LN at the end of encoder is removed
    * decoder returns a stack of activations from all decoding layers
"""
import copy
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn, Tensor
import torch.nn.functional as F

from detectron2.modeling.poolers import ROIPooler
from detectron2.structures import Boxes
from .hyperbolic import HierarchicalPoincareClassifier, PoincareClassifier, UncertaintyModule

_DEFAULT_SCALE_CLAMP = math.log(100000.0 / 16)


def _normalized_box_geometry(bboxes, image_whwh=None, normalization="envelope"):
    """Normalize using proposal envelope or each unpadded, transformed image."""
    bboxes = bboxes.float()
    widths = (bboxes[..., 2] - bboxes[..., 0]).clamp(min=1e-6)
    heights = (bboxes[..., 3] - bboxes[..., 1]).clamp(min=1e-6)
    ctr_x = bboxes[..., 0] + 0.5 * widths
    ctr_y = bboxes[..., 1] + 0.5 * heights
    if normalization == "envelope":
        img_w = bboxes[..., 2].amax(dim=1, keepdim=True).clamp(min=1.0)
        img_h = bboxes[..., 3].amax(dim=1, keepdim=True).clamp(min=1.0)
    elif normalization == "image":
        if image_whwh is None or image_whwh.shape != (bboxes.shape[0], 4):
            raise ValueError("image normalization requires real per-image [W,H,W,H] sizes")
        img_w = image_whwh[:, 0:1].to(bboxes).clamp(min=1.0)
        img_h = image_whwh[:, 1:2].to(bboxes).clamp(min=1.0)
    else:
        raise ValueError(f"Unknown BOX_POS_NORMALIZATION: {normalization}")
    return torch.stack((ctr_x / img_w, ctr_y / img_h, widths / img_w, heights / img_h), dim=-1)


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class GaussianFourierProjection(nn.Module):
    """Gaussian random features for encoding time steps."""

    def __init__(self, embed_dim, scale=30.):
        super().__init__()
        # Randomly sample weights during initialization. These weights are fixed
        # during optimization and are not trainable.
        self.W = nn.Parameter(torch.randn(embed_dim // 2) * scale, requires_grad=False)

    def forward(self, x):
        x_proj = x[:, None] * self.W[None, :] * 2 * np.pi
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)


class Dense(nn.Module):
    """A fully connected layer that reshapes outputs to feature maps."""

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.dense = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.dense(x)


class DynamicHead(nn.Module):

    def __init__(self, cfg, roi_input_shape):
        super().__init__()

        # Build RoI.
        box_pooler = self._init_box_pooler(cfg, roi_input_shape)
        self.box_pooler = box_pooler
        
        # Build heads.
        num_classes = cfg.MODEL.DiffusionDet.NUM_CLASSES
        d_model = cfg.MODEL.DiffusionDet.HIDDEN_DIM
        dim_feedforward = cfg.MODEL.DiffusionDet.DIM_FEEDFORWARD
        nhead = cfg.MODEL.DiffusionDet.NHEADS
        dropout = cfg.MODEL.DiffusionDet.DROPOUT
        activation = cfg.MODEL.DiffusionDet.ACTIVATION
        num_heads = cfg.MODEL.DiffusionDet.NUM_HEADS
        rcnn_head = RCNNHead(cfg, d_model, num_classes, dim_feedforward, nhead, dropout, activation)
        self.head_series = _get_clones(rcnn_head, num_heads)
        for idx, head in enumerate(self.head_series):
            head.analysis_head_index = idx
        self.num_heads = num_heads
        self.attn_analysis_metadata = {}
        self.return_intermediate = cfg.MODEL.DiffusionDet.DEEP_SUPERVISION
        self.granularity_router_enabled = cfg.MODEL.DiffusionDet.GRANULARITY_ENABLED and cfg.MODEL.DiffusionDet.GRANULARITY_ROUTER_ENABLED
        self.attr_head_enabled = getattr(cfg.MODEL.DiffusionDet, "ATTR_HEAD_ENABLED", False)
        self.iou_quality_enabled = bool(getattr(cfg.MODEL.DiffusionDet, "IOU_QUALITY_ENABLED", False))

        # Gaussian random feature embedding layer for time
        self.d_model = d_model
        time_dim = d_model * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(d_model),
            nn.Linear(d_model, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )

        # Init parameters.
        self.use_focal = cfg.MODEL.DiffusionDet.USE_FOCAL
        self.use_fed_loss = cfg.MODEL.DiffusionDet.USE_FED_LOSS
        self.num_classes = num_classes
        if self.use_focal or self.use_fed_loss:
            prior_prob = cfg.MODEL.DiffusionDet.PRIOR_PROB
            self.bias_value = -math.log((1 - prior_prob) / prior_prob)
        self._reset_parameters()

    def _reset_parameters(self):
        # init all parameters.
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

            # initialize the bias for focal loss and fed loss.
            if self.use_focal or self.use_fed_loss:
                if p.shape[-1] == self.num_classes or p.shape[-1] == self.num_classes + 1:
                    nn.init.constant_(p, self.bias_value)

    @staticmethod
    def _init_box_pooler(cfg, input_shape):

        in_features = cfg.MODEL.ROI_HEADS.IN_FEATURES
        pooler_resolution = cfg.MODEL.ROI_BOX_HEAD.POOLER_RESOLUTION
        pooler_scales = tuple(1.0 / input_shape[k].stride for k in in_features)
        sampling_ratio = cfg.MODEL.ROI_BOX_HEAD.POOLER_SAMPLING_RATIO
        pooler_type = cfg.MODEL.ROI_BOX_HEAD.POOLER_TYPE

        # If StandardROIHeads is applied on multiple feature maps (as in FPN),
        # then we share the same predictors and therefore the channel counts must be the same
        in_channels = [input_shape[f].channels for f in in_features]
        # Check all channel counts are equal
        assert len(set(in_channels)) == 1, in_channels

        box_pooler = ROIPooler(
            output_size=pooler_resolution,
            scales=pooler_scales,
            sampling_ratio=sampling_ratio,
            pooler_type=pooler_type,
        )
        return box_pooler

    def forward(self, features, init_bboxes, t, init_features, attn_mask=None, image_whwh=None):
        # assert t shape (batch_size)
        time = self.time_mlp(t)

        inter_class_logits = []
        inter_pred_bboxes = []
        inter_granularity_probs = []
        inter_attr_logits = []
        inter_hcs = []
        inter_iou_preds = []

        bs = len(features[0])
        bboxes = init_bboxes
        num_boxes = bboxes.shape[1]

        if init_features is not None:
            init_features = init_features[None].repeat(1, bs, 1)
            proposal_features = init_features.clone()
        else:
            proposal_features = None
        
        for head_idx, rcnn_head in enumerate(self.head_series):
            if getattr(rcnn_head, "attention_analysis_enabled", False):
                rcnn_head.analysis_context = dict(getattr(self, "attn_analysis_metadata", {}) or {})
                rcnn_head.analysis_context["head_index"] = head_idx
            class_logits, pred_bboxes, proposal_features, granularity_probs, attr_logits, hcs_outputs, iou_pred = rcnn_head(
                features, bboxes, proposal_features, self.box_pooler, time, attn_mask=attn_mask, image_whwh=image_whwh
            )
            if self.return_intermediate:
                inter_class_logits.append(class_logits)
                inter_pred_bboxes.append(pred_bboxes)
                if self.granularity_router_enabled:
                    inter_granularity_probs.append(granularity_probs)
                if self.attr_head_enabled and attr_logits is not None:
                    inter_attr_logits.append(attr_logits)
                if hcs_outputs is not None:
                    inter_hcs.append(hcs_outputs)
                if self.iou_quality_enabled and iou_pred is not None:
                    inter_iou_preds.append(iou_pred)
            bboxes = pred_bboxes.detach()

        if self.return_intermediate:
            out = [torch.stack(inter_class_logits), torch.stack(inter_pred_bboxes)]
            if self.granularity_router_enabled:
                out.append(torch.stack(inter_granularity_probs))
            else:
                out.append(None)
            if self.attr_head_enabled and len(inter_attr_logits) > 0:
                out.append(torch.stack(inter_attr_logits))
            else:
                out.append(None)
            if len(inter_hcs) > 0:
                hcs_out = {}
                for key in inter_hcs[0].keys():
                    hcs_out[key] = torch.stack([d[key] for d in inter_hcs], dim=0)
                out.append(hcs_out)
            else:
                out.append(None)
            if self.iou_quality_enabled and len(inter_iou_preds) > 0:
                out.append(torch.stack(inter_iou_preds))
            else:
                out.append(None)
            return tuple(out)

        out = [class_logits[None], pred_bboxes[None]]
        if self.granularity_router_enabled:
            out.append(granularity_probs[None])
        else:
            out.append(None)
        if self.attr_head_enabled and attr_logits is not None:
            out.append(attr_logits[None])
        else:
            out.append(None)
        if hcs_outputs is not None:
            out.append({k: v[None] for k, v in hcs_outputs.items()})
        else:
            out.append(None)
        if self.iou_quality_enabled and iou_pred is not None:
            out.append(iou_pred[None])
        else:
            out.append(None)
        return tuple(out)

class BoxPositionEmbedding(nn.Module):
    def __init__(self, d_model, mode="mlp", num_freqs=16, normalization="envelope", cross_modulation=False):
        super().__init__()
        self.mode = mode
        self.num_freqs = int(num_freqs)
        self.normalization = normalization
        self.d_model = d_model
        if mode not in {"mlp", "sine", "conditional"}:
            raise ValueError(f"Unsupported BOX_POS_MODE: {mode}")
        if mode == "sine":
            if d_model % 8:
                raise ValueError("Sine box encoding requires hidden dimension divisible by 8")
            self.mlp = nn.Linear(d_model, d_model)
        else:
            input_dim = 4 if mode == "mlp" else 4 * self.num_freqs * 2
            self.mlp = nn.Sequential(nn.Linear(input_dim, d_model), nn.ReLU(inplace=True), nn.Linear(d_model, d_model))
        self.cross_proj = nn.Linear(d_model, d_model) if cross_modulation else None

    def _encode_conditional(self, pos):
        freqs = torch.pow(pos.new_tensor(2.0), torch.arange(self.num_freqs, device=pos.device, dtype=pos.dtype))
        expanded = pos.unsqueeze(-1) * math.pi * freqs
        return torch.cat((expanded.sin(), expanded.cos()), dim=-1).flatten(-2)

    def _encode_sine(self, pos):
        per_coordinate = self.d_model // 4
        dimensions = torch.arange(per_coordinate, device=pos.device, dtype=pos.dtype)
        frequencies = 10000.0 ** (2 * torch.div(dimensions, 2, rounding_mode="floor") / per_coordinate)
        phase = pos.unsqueeze(-1) * (2 * math.pi) / frequencies
        encoded = torch.stack((phase[..., 0::2].sin(), phase[..., 1::2].cos()), dim=-1)
        return encoded.flatten(-2).flatten(-2)

    def forward(self, bboxes, image_whwh=None):
        pos = _normalized_box_geometry(bboxes, image_whwh, self.normalization)
        if self.mode == "conditional":
            pos = self._encode_conditional(pos)
        elif self.mode == "sine":
            pos = self._encode_sine(pos)
        return self.mlp(pos)

    def cross_modulation(self, pos_embed):
        if self.cross_proj is None:
            raise RuntimeError("Cross modulation was not enabled in this model")
        return self.cross_proj(pos_embed)


class FallbackMSDeformAttn(nn.Module):
    def __init__(self, d_model=256, n_levels=4, n_heads=8, n_points=4):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model must be divisible by n_heads, got {d_model}/{n_heads}")
        self.d_model = d_model
        self.n_levels = n_levels
        self.n_heads = n_heads
        self.n_points = n_points
        self.d_per_head = d_model // n_heads
        self.sampling_offsets = nn.Linear(d_model, n_heads * n_levels * n_points * 2)
        self.attention_weights = nn.Linear(d_model, n_heads * n_levels * n_points)
        self.value_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, d_model)
        nn.init.constant_(self.sampling_offsets.weight, 0.0)
        nn.init.constant_(self.sampling_offsets.bias, 0.0)
        nn.init.constant_(self.attention_weights.weight, 0.0)
        nn.init.constant_(self.attention_weights.bias, 0.0)
        nn.init.xavier_uniform_(self.value_proj.weight)
        nn.init.constant_(self.value_proj.bias, 0.0)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.constant_(self.output_proj.bias, 0.0)

    def forward(self, query, reference_points, input_flatten, input_spatial_shapes, input_level_start_index, input_padding_mask=None):
        n, len_q, _ = query.shape
        value = self.value_proj(input_flatten)
        if input_padding_mask is not None:
            value = value.masked_fill(input_padding_mask[..., None], 0.0)
        value = value.view(n, -1, self.n_heads, self.d_per_head)

        sampling_offsets = self.sampling_offsets(query).view(
            n, len_q, self.n_heads, self.n_levels, self.n_points, 2
        )
        attention_weights = self.attention_weights(query).view(
            n, len_q, self.n_heads, self.n_levels * self.n_points
        )
        attention_weights = F.softmax(attention_weights, -1).view(
            n, len_q, self.n_heads, self.n_levels, self.n_points
        )

        reference_points = reference_points.to(dtype=query.dtype)
        if reference_points.shape[-1] != 2:
            reference_points = reference_points[..., :2]
        offset_normalizer = torch.stack(
            [input_spatial_shapes[..., 1], input_spatial_shapes[..., 0]], -1
        )
        sampling_locations = reference_points[:, :, None, :, None, :] + sampling_offsets / offset_normalizer[
            None, None, None, :, None, :
        ]

        output = value.new_zeros((n, len_q, self.n_heads, self.d_per_head))
        for lvl, (h, w) in enumerate(input_spatial_shapes.tolist()):
            start = int(input_level_start_index[lvl])
            length = int(h * w)
            value_l = value[:, start : start + length].reshape(n, h, w, self.n_heads, self.d_per_head)
            value_l = value_l.permute(0, 3, 4, 1, 2).reshape(n * self.n_heads, self.d_per_head, h, w)

            grid = sampling_locations[:, :, :, lvl].permute(0, 2, 1, 3, 4).reshape(
                n * self.n_heads, len_q, self.n_points, 2
            )
            grid = grid.to(dtype=value_l.dtype)
            grid = grid * 2.0 - 1.0
            sampled = F.grid_sample(
                value_l,
                grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )
            sampled = sampled.view(n, self.n_heads, self.d_per_head, len_q, self.n_points).permute(
                0, 3, 1, 4, 2
            )
            weights = attention_weights[:, :, :, lvl].unsqueeze(-1)
            output = output + (sampled * weights).sum(dim=3)

        output = output.reshape(n, len_q, self.d_model)
        return self.output_proj(output)


class DeformableCrossAttn(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.enabled = bool(getattr(cfg.MODEL.DiffusionDet, "DEFORMABLE_CROSS_ATTN_ENABLED", False))
        self.d_model = cfg.MODEL.DiffusionDet.HIDDEN_DIM
        self.n_levels = len(cfg.MODEL.ROI_HEADS.IN_FEATURES)
        self.n_heads = cfg.MODEL.DiffusionDet.NHEADS
        self.n_points = int(getattr(cfg.MODEL.DiffusionDet, "DEFORMABLE_CROSS_N_POINTS", 4))
        self.ref_mode = str(getattr(cfg.MODEL.DiffusionDet, "DEFORMABLE_REF_MODE", "2d")).lower()
        self.use_image_size = bool(getattr(cfg.MODEL.DiffusionDet, "DEFORMABLE_REF_USE_IMAGE_SIZE", False))
        self.ref_clamp = bool(getattr(cfg.MODEL.DiffusionDet, "DEFORMABLE_REF_CLAMP", True))
        self.debug_log_interval = int(getattr(cfg.MODEL.DiffusionDet, "DEFORMABLE_DEBUG_LOG_INTERVAL", 0))
        self._forward_calls = 0
        self.input_proj = nn.ModuleList([nn.Conv2d(self.d_model, self.d_model, kernel_size=1) for _ in range(self.n_levels)])
        self.level_embed = nn.Parameter(torch.zeros(self.n_levels, self.d_model))
        nn.init.normal_(self.level_embed, mean=0.0, std=0.02)

        self.ms_deform_attn = None
        if self.enabled:
            try:
                from models.dab_deformable_detr.ops.modules.ms_deform_attn import MSDeformAttn as attn_cls
            except (ImportError, OSError):
                attn_cls = FallbackMSDeformAttn
            self.ms_deform_attn = attn_cls(
                d_model=self.d_model,
                n_levels=self.n_levels,
                n_heads=self.n_heads,
                n_points=self.n_points,
            )

    def _flatten_features(self, features):
        flatten = []
        spatial_shapes = []
        for lvl, feat in enumerate(features):
            feat = self.input_proj[lvl](feat)
            bs, _, h, w = feat.shape
            spatial_shapes.append((h, w))
            feat_flat = feat.flatten(2).transpose(1, 2) + self.level_embed[lvl].view(1, 1, -1)
            flatten.append(feat_flat)
        input_flatten = torch.cat(flatten, dim=1)
        spatial_shapes = torch.as_tensor(spatial_shapes, dtype=torch.long, device=input_flatten.device)
        level_start_index = torch.cat(
            (
                spatial_shapes.new_zeros((1,)),
                (spatial_shapes[:, 0] * spatial_shapes[:, 1]).cumsum(0)[:-1],
            ),
            dim=0,
        )
        return input_flatten, spatial_shapes, level_start_index

    def _build_references(self, bboxes, image_wh=None):
        if self.use_image_size and image_wh is not None:
            image_wh = image_wh.clamp(min=1.0).to(dtype=bboxes.dtype, device=bboxes.device)
            ctr_x = (bboxes[..., 0] + bboxes[..., 2]) * 0.5 / image_wh[:, None, 0]
            ctr_y = (bboxes[..., 1] + bboxes[..., 3]) * 0.5 / image_wh[:, None, 1]
            widths = (bboxes[..., 2] - bboxes[..., 0]).clamp(min=1e-6) / image_wh[:, None, 0]
            heights = (bboxes[..., 3] - bboxes[..., 1]).clamp(min=1e-6) / image_wh[:, None, 1]
            references = torch.stack((ctr_x, ctr_y, widths, heights), dim=-1)
        else:
            references = _normalized_box_geometry(bboxes)
        if self.ref_clamp:
            references = references.clamp(0.0, 1.0)
        if self.ref_mode == "4d":
            return references.unsqueeze(2).repeat(1, 1, self.n_levels, 1)
        return references[..., :2].unsqueeze(2).repeat(1, 1, self.n_levels, 1)

    def forward(self, query, bboxes, features, image_wh=None):
        if not self.enabled:
            raise RuntimeError("DeformableCrossAttn was called while disabled.")
        input_flatten, spatial_shapes, level_start_index = self._flatten_features(features)
        references = self._build_references(bboxes, image_wh=image_wh).to(dtype=query.dtype)
        self._forward_calls += 1
        if self.debug_log_interval > 0 and self._forward_calls % self.debug_log_interval == 0:
            ref_min = float(references.min().item())
            ref_max = float(references.max().item())
            out_ratio = float(((references < 0.0) | (references > 1.0)).float().mean().item())
            print(
                f"[DeformableCrossAttn] calls={self._forward_calls} mode={self.ref_mode} "
                f"use_image_size={self.use_image_size} ref_min={ref_min:.4f} ref_max={ref_max:.4f} out_ratio={out_ratio:.6f}"
            )
        return self.ms_deform_attn(query, references, input_flatten, spatial_shapes, level_start_index)


class RCNNHead(nn.Module):

    def __init__(self, cfg, d_model, num_classes, dim_feedforward=2048, nhead=8, dropout=0.1, activation="relu",
                 scale_clamp: float = _DEFAULT_SCALE_CLAMP, bbox_weights=(2.0, 2.0, 1.0, 1.0)):
        super().__init__()

        self.d_model = d_model

        # dynamic.
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.inst_interact = DynamicConv(cfg)
        self.deformable_cross_attn = DeformableCrossAttn(cfg)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)

        # block time mlp
        self.block_time_mlp = nn.Sequential(nn.SiLU(), nn.Linear(d_model * 4, d_model * 2))

        # cls.
        num_cls = cfg.MODEL.DiffusionDet.NUM_CLS
        cls_module = list()
        for _ in range(num_cls):
            cls_module.append(nn.Linear(d_model, d_model, False))
            cls_module.append(nn.LayerNorm(d_model))
            cls_module.append(nn.ReLU(inplace=True))
        self.cls_module = nn.ModuleList(cls_module)

        # reg.
        num_reg = cfg.MODEL.DiffusionDet.NUM_REG
        reg_module = list()
        for _ in range(num_reg):
            reg_module.append(nn.Linear(d_model, d_model, False))
            reg_module.append(nn.LayerNorm(d_model))
            reg_module.append(nn.ReLU(inplace=True))
        self.reg_module = nn.ModuleList(reg_module)
        
        # pred.
        self.use_focal = cfg.MODEL.DiffusionDet.USE_FOCAL
        self.use_fed_loss = cfg.MODEL.DiffusionDet.USE_FED_LOSS
        self.hcs_enabled = bool(getattr(cfg.MODEL.DiffusionDet, "HCS_ENABLED", False))
        self.hcs_mode = str(getattr(cfg.MODEL.DiffusionDet, "HCS_MODE", "flat"))
        self.hcs_uncertainty = bool(getattr(cfg.MODEL.DiffusionDet, "HCS_UNCERTAINTY", False))
        self.box_pos_enabled = cfg.MODEL.DiffusionDet.BOX_POS_ENABLED
        self.box_pos_mode = str(getattr(cfg.MODEL.DiffusionDet, "BOX_POS_MODE", "mlp")).lower()
        self.box_pos_scale = float(getattr(cfg.MODEL.DiffusionDet, "BOX_POS_SCALE", 1.0))
        self.box_pos_cross_modulation = bool(getattr(cfg.MODEL.DiffusionDet, "BOX_POS_CROSS_MODULATION", False))
        self.box_pos_embed = (
            BoxPositionEmbedding(
                d_model,
                mode=self.box_pos_mode,
                num_freqs=getattr(cfg.MODEL.DiffusionDet, "BOX_POS_NUM_FREQS", 16),
                normalization=cfg.MODEL.DiffusionDet.BOX_POS_NORMALIZATION,
                cross_modulation=self.box_pos_cross_modulation,
            )
            if self.box_pos_enabled
            else None
        )
        self.attention_analysis_enabled = bool(getattr(cfg.MODEL.DiffusionDet, "ATTENTION_ANALYSIS_ENABLED", False))
        self.attention_analysis_dump_dir = str(getattr(cfg.MODEL.DiffusionDet, "ATTENTION_ANALYSIS_DUMP_DIR", "") or "")
        self.attention_analysis_max_dumps = int(getattr(cfg.MODEL.DiffusionDet, "ATTENTION_ANALYSIS_MAX_DUMPS", 0) or 0)
        self.box_pos_intervention = str(getattr(cfg.MODEL.DiffusionDet, "BOX_POS_INTERVENTION", "none") or "none").lower()
        self.analysis_head_index = -1
        self.analysis_context = {}
        self._attention_dump_count = 0
        self.deformable_cross_attn_enabled = bool(
            getattr(cfg.MODEL.DiffusionDet, "DEFORMABLE_CROSS_ATTN_ENABLED", False)
        )
        self.granularity_router_enabled = cfg.MODEL.DiffusionDet.GRANULARITY_ENABLED and cfg.MODEL.DiffusionDet.GRANULARITY_ROUTER_ENABLED
        self.granularity_num_experts = cfg.MODEL.DiffusionDet.GRANULARITY_NUM_EXPERTS
        self.attr_head_enabled = getattr(cfg.MODEL.DiffusionDet, "ATTR_HEAD_ENABLED", False)
        attr_n = int(getattr(cfg.MODEL.DiffusionDet, "ATTR_NUM_LOGITS", 0) or 0)
        attr_file = getattr(cfg.MODEL.DiffusionDet, "ATTR_DECOMP_FILE", "") or ""
        if self.attr_head_enabled and attr_n <= 0 and attr_file:
            try:
                import yaml
                from pathlib import Path
                with open(Path(attr_file), "r", encoding="utf-8") as f:
                    spec = yaml.safe_load(f)
                attr_n = int(spec.get("num_attr", 0))
            except Exception:
                attr_n = 0
        self.attr_num_logits = attr_n if self.attr_head_enabled else 0
        self.attr_proj = (
            nn.Linear(d_model, self.attr_num_logits) if self.attr_head_enabled and self.attr_num_logits > 0 else None
        )
        out_classes = num_classes if (self.use_focal or self.use_fed_loss) else (num_classes + 1)
        self.class_logits = nn.Linear(d_model, out_classes)
        self.hcs_classifier = None
        self.hcs_uncertainty_module = None
        if self.hcs_enabled:
            hcs_kwargs = dict(
                in_dim=d_model,
                embed_dim=int(getattr(cfg.MODEL.DiffusionDet, "HCS_EMBED_DIM", 128)),
                curvature=float(getattr(cfg.MODEL.DiffusionDet, "HCS_CURVATURE", 1.0)),
                temperature=float(getattr(cfg.MODEL.DiffusionDet, "HCS_TEMPERATURE", 0.05)),
                anchor_init_path=str(getattr(cfg.MODEL.DiffusionDet, "HCS_ANCHOR_INIT", "") or ""),
            )
            if self.hcs_mode in ("hierarchy", "uncertainty"):
                hierarchy_file = str(getattr(cfg.MODEL.DiffusionDet, "HCS_HIERARCHY_FILE", "") or "")
                if not hierarchy_file:
                    raise ValueError("HCS_MODE hierarchy/uncertainty requires MODEL.DiffusionDet.HCS_HIERARCHY_FILE")
                # Fine labels are indexed [0..num_classes-1].
                fine_labels = [str(i) for i in range(num_classes)]
                self.hcs_classifier = HierarchicalPoincareClassifier(
                    fine_labels=fine_labels,
                    hierarchy_path=hierarchy_file,
                    **hcs_kwargs,
                )
            else:
                self.hcs_classifier = PoincareClassifier(num_classes=num_classes, **hcs_kwargs)
            if self.hcs_uncertainty or self.hcs_mode == "uncertainty":
                self.hcs_uncertainty_module = UncertaintyModule()
        self.bboxes_delta = nn.Linear(d_model, 4)
        if self.granularity_router_enabled:
            self.class_logits_part = nn.Linear(d_model, out_classes)
            self.class_logits_whole = nn.Linear(d_model, out_classes)
            self.bboxes_delta_part = nn.Linear(d_model, 4)
            self.bboxes_delta_whole = nn.Linear(d_model, 4)
            if self.granularity_num_experts >= 3:
                self.class_logits_body = nn.Linear(d_model, out_classes)
                self.class_logits_scene = nn.Linear(d_model, out_classes)
                self.bboxes_delta_body = nn.Linear(d_model, 4)
                self.bboxes_delta_scene = nn.Linear(d_model, 4)
            self.granularity_router = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.ReLU(inplace=True),
                nn.Linear(d_model, 1 if self.granularity_num_experts <= 2 else self.granularity_num_experts),
            )
        self.scale_clamp = scale_clamp
        self.bbox_weights = bbox_weights
        self.iou_quality_enabled = bool(getattr(cfg.MODEL.DiffusionDet, "IOU_QUALITY_ENABLED", False))
        self.iou_head = (
            nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.ReLU(inplace=True),
                nn.Linear(d_model, 1),
            )
            if self.iou_quality_enabled
            else None
        )

    @staticmethod
    def _estimate_image_wh(features, pooler, bboxes):
        scales = getattr(pooler, "scales", None)
        if scales and len(scales) > 0 and float(scales[0]) > 0:
            stride = 1.0 / float(scales[0])
            feat_h, feat_w = features[0].shape[-2:]
            image_wh = bboxes.new_tensor([feat_w * stride, feat_h * stride], dtype=bboxes.dtype)
            return image_wh.unsqueeze(0).repeat(bboxes.shape[0], 1)
        # Fallback to proposal envelope when pooler scale is unavailable.
        return bboxes[..., 2:4].amax(dim=1).clamp(min=1.0)

    def _dump_attention_analysis(self, attn_weights, bboxes, box_pos_n):
        if attn_weights is None or not self.attention_analysis_dump_dir:
            return
        if self.attention_analysis_max_dumps > 0 and self._attention_dump_count >= self.attention_analysis_max_dumps:
            return
        dump_dir = Path(self.attention_analysis_dump_dir)
        dump_dir.mkdir(parents=True, exist_ok=True)
        ctx = dict(getattr(self, "analysis_context", {}) or {})
        head_index = int(ctx.get("head_index", self.analysis_head_index))
        image_id = str(ctx.get("image_id", "unknown"))
        time_step = str(ctx.get("time_step", "unknown"))
        seq = self._attention_dump_count
        safe_image = image_id.replace("/", "_")
        path = dump_dir / f"attn_img{safe_image}_t{time_step}_h{head_index:02d}_{seq:04d}.pt"
        payload = {
            "attention": attn_weights.detach().cpu(),
            "boxes": bboxes.detach().cpu(),
            "box_pos": None if box_pos_n is None else box_pos_n.detach().cpu(),
            "box_pos_enabled": bool(self.box_pos_enabled),
            "box_pos_intervention": self.box_pos_intervention,
            "head_index": head_index,
            "image_id": ctx.get("image_id"),
            "file_name": ctx.get("file_name"),
            "time_step": ctx.get("time_step"),
        }
        torch.save(payload, path)
        self._attention_dump_count += 1

    def forward(self, features, bboxes, pro_features, pooler, time_emb, attn_mask=None, image_whwh=None):
        """
        :param bboxes: (N, nr_boxes, 4)
        :param pro_features: (N, nr_boxes, d_model)
        """

        N, nr_boxes = bboxes.shape[:2]
        
        roi_features = None
        if not self.deformable_cross_attn_enabled:
            proposal_boxes = [Boxes(bboxes[b]) for b in range(N)]
            roi_features = pooler(features, proposal_boxes)
            if pro_features is None:
                pro_features = roi_features.view(N, nr_boxes, self.d_model, -1).mean(-1)
            roi_features = roi_features.view(N * nr_boxes, self.d_model, -1).permute(2, 0, 1)
        elif pro_features is None:
            pro_features = bboxes.new_zeros((N, nr_boxes, self.d_model), dtype=features[0].dtype)

        # self_att.
        pro_features = pro_features.view(N, nr_boxes, self.d_model).permute(1, 0, 2)
        box_pos_n = None
        attn_weights = None
        if self.box_pos_enabled:
            box_pos_n = self.box_pos_embed(bboxes, image_whwh) * self.box_pos_scale
            if self.box_pos_intervention == "zero":
                box_pos_n = torch.zeros_like(box_pos_n)
            elif self.box_pos_intervention == "shuffle" and box_pos_n.shape[1] > 1:
                perms = [torch.randperm(box_pos_n.shape[1], device=box_pos_n.device) for _ in range(box_pos_n.shape[0])]
                box_pos_n = torch.stack([box_pos_n[b, perms[b]] for b in range(box_pos_n.shape[0])], dim=0)
            elif self.box_pos_intervention not in {"none", "shuffle", "zero"}:
                raise ValueError(f"Unsupported BOX_POS_INTERVENTION: {self.box_pos_intervention}")
            box_pos = box_pos_n.permute(1, 0, 2)
            attn_query = pro_features + box_pos
            attn_key = pro_features + box_pos
            if self.attention_analysis_enabled:
                pro_features2, attn_weights = self.self_attn(
                    attn_query,
                    attn_key,
                    value=pro_features,
                    attn_mask=attn_mask,
                    need_weights=True,
                    average_attn_weights=False,
                )
            else:
                pro_features2 = self.self_attn(attn_query, attn_key, value=pro_features, attn_mask=attn_mask, need_weights=False)[0]
        else:
            if self.attention_analysis_enabled:
                pro_features2, attn_weights = self.self_attn(
                    pro_features,
                    pro_features,
                    value=pro_features,
                    attn_mask=attn_mask,
                    need_weights=True,
                    average_attn_weights=False,
                )
            else:
                pro_features2 = self.self_attn(pro_features, pro_features, value=pro_features, attn_mask=attn_mask, need_weights=False)[0]
        if self.attention_analysis_enabled:
            self._dump_attention_analysis(attn_weights, bboxes, box_pos_n)
        pro_features = pro_features + self.dropout1(pro_features2)
        pro_features = self.norm1(pro_features)

        # inst_interact.
        pro_features_n = pro_features.view(nr_boxes, N, self.d_model).permute(1, 0, 2)
        pro_features = pro_features_n.reshape(1, N * nr_boxes, self.d_model)
        if self.box_pos_enabled and self.box_pos_mode == "conditional" and self.box_pos_cross_modulation and box_pos_n is not None:
            cross_pos = self.box_pos_embed.cross_modulation(box_pos_n)
        else:
            cross_pos = None
        if self.deformable_cross_attn_enabled:
            cross_query = pro_features_n
            if cross_pos is not None:
                cross_query = cross_query + cross_pos
            image_wh = self._estimate_image_wh(features, pooler, bboxes)
            pro_features2 = self.deformable_cross_attn(
                cross_query,
                bboxes,
                features,
                image_wh=image_wh,
            ).reshape(1, N * nr_boxes, self.d_model)
        else:
            cross_pos_flat = None if cross_pos is None else cross_pos.reshape(1, N * nr_boxes, self.d_model)
            pro_features2 = self.inst_interact(pro_features, roi_features, pos_embed=cross_pos_flat)
        pro_features = pro_features + self.dropout2(pro_features2)
        obj_features = self.norm2(pro_features)

        # obj_feature.
        obj_features2 = self.linear2(self.dropout(self.activation(self.linear1(obj_features))))
        obj_features = obj_features + self.dropout3(obj_features2)
        obj_features = self.norm3(obj_features)
        
        fc_feature = obj_features.transpose(0, 1).reshape(N * nr_boxes, -1)

        scale_shift = self.block_time_mlp(time_emb)
        scale_shift = torch.repeat_interleave(scale_shift, nr_boxes, dim=0)
        scale, shift = scale_shift.chunk(2, dim=1)
        fc_feature = fc_feature * (scale + 1) + shift

        cls_feature = fc_feature.clone()
        reg_feature = fc_feature.clone()
        for cls_layer in self.cls_module:
            cls_feature = cls_layer(cls_feature)
        for reg_layer in self.reg_module:
            reg_feature = reg_layer(reg_feature)
        hcs_outputs = None
        if self.granularity_router_enabled:
            logits_part = self.class_logits_part(cls_feature)
            deltas_part = self.bboxes_delta_part(reg_feature)
            if self.granularity_num_experts <= 2:
                logits_whole = self.class_logits_whole(cls_feature)
                deltas_whole = self.bboxes_delta_whole(reg_feature)
                p_part = torch.sigmoid(self.granularity_router(fc_feature))
                class_logits = p_part * logits_part + (1.0 - p_part) * logits_whole
                bboxes_deltas = p_part * deltas_part + (1.0 - p_part) * deltas_whole
                granularity_probs = p_part
            else:
                logits_body = self.class_logits_body(cls_feature)
                logits_scene = self.class_logits_scene(cls_feature)
                deltas_body = self.bboxes_delta_body(reg_feature)
                deltas_scene = self.bboxes_delta_scene(reg_feature)
                router_logits = self.granularity_router(fc_feature)
                granularity_probs = F.softmax(router_logits, dim=-1)
                class_logits = (
                    granularity_probs[:, 0:1] * logits_part
                    + granularity_probs[:, 1:2] * logits_body
                    + granularity_probs[:, 2:3] * logits_scene
                )
                bboxes_deltas = (
                    granularity_probs[:, 0:1] * deltas_part
                    + granularity_probs[:, 1:2] * deltas_body
                    + granularity_probs[:, 2:3] * deltas_scene
                )
        else:
            class_logits = self.class_logits(cls_feature)
            bboxes_deltas = self.bboxes_delta(reg_feature)
            granularity_probs = fc_feature.new_full((fc_feature.shape[0], 1), 0.5)
        if self.hcs_enabled and self.hcs_classifier is not None:
            if self.hcs_mode in ("hierarchy", "uncertainty"):
                hcs_outputs = self.hcs_classifier(cls_feature)
                class_logits = hcs_outputs["logits_fine"]
            else:
                logits, z_hyper, z_norm = self.hcs_classifier(cls_feature)
                class_logits = logits
                hcs_outputs = {"z_hyper": z_hyper, "z_norm": z_norm}
            if self.hcs_uncertainty_module is not None:
                z_norm = hcs_outputs["z_norm"]
                hcs_outputs["uncertainty"] = self.hcs_uncertainty_module.uncertainty_from_norm(z_norm)
        pred_bboxes = self.apply_deltas(bboxes_deltas, bboxes.view(-1, 4))

        class_logits = class_logits.view(N, nr_boxes, -1)
        pred_bboxes = pred_bboxes.view(N, nr_boxes, -1)
        granularity_probs = granularity_probs.view(N, nr_boxes, -1)
        if self.attr_proj is not None:
            attr_logits = self.attr_proj(cls_feature).view(N, nr_boxes, -1)
        else:
            attr_logits = None
        if hcs_outputs is not None:
            hcs_outputs = {k: v.view(N, nr_boxes, -1) for k, v in hcs_outputs.items()}
        iou_pred = (
            self.iou_head(reg_feature).view(N, nr_boxes, 1)
            if self.iou_quality_enabled and self.iou_head is not None
            else None
        )
        return class_logits, pred_bboxes, obj_features, granularity_probs, attr_logits, hcs_outputs, iou_pred

    def apply_deltas(self, deltas, boxes):
        """
        Apply transformation `deltas` (dx, dy, dw, dh) to `boxes`.

        Args:
            deltas (Tensor): transformation deltas of shape (N, k*4), where k >= 1.
                deltas[i] represents k potentially different class-specific
                box transformations for the single box boxes[i].
            boxes (Tensor): boxes to transform, of shape (N, 4)
        """
        # Exponentials and large image coordinates overflow readily in FP16.
        with torch.autocast(device_type=deltas.device.type, enabled=False):
            deltas = deltas.float()
            boxes = boxes.float()

            widths = boxes[:, 2] - boxes[:, 0]
            heights = boxes[:, 3] - boxes[:, 1]
            ctr_x = boxes[:, 0] + 0.5 * widths
            ctr_y = boxes[:, 1] + 0.5 * heights

            wx, wy, ww, wh = self.bbox_weights
            dx = deltas[:, 0::4] / wx
            dy = deltas[:, 1::4] / wy
            dw = deltas[:, 2::4] / ww
            dh = deltas[:, 3::4] / wh

            # Prevent sending too large values into torch.exp()
            dw = torch.clamp(dw, max=self.scale_clamp)
            dh = torch.clamp(dh, max=self.scale_clamp)

            pred_ctr_x = dx * widths[:, None] + ctr_x[:, None]
            pred_ctr_y = dy * heights[:, None] + ctr_y[:, None]
            pred_w = torch.exp(dw) * widths[:, None]
            pred_h = torch.exp(dh) * heights[:, None]

            pred_boxes = torch.zeros_like(deltas)
            pred_boxes[:, 0::4] = pred_ctr_x - 0.5 * pred_w  # x1
            pred_boxes[:, 1::4] = pred_ctr_y - 0.5 * pred_h  # y1
            pred_boxes[:, 2::4] = pred_ctr_x + 0.5 * pred_w  # x2
            pred_boxes[:, 3::4] = pred_ctr_y + 0.5 * pred_h  # y2

            return pred_boxes


class DynamicConv(nn.Module):

    def __init__(self, cfg):
        super().__init__()

        self.hidden_dim = cfg.MODEL.DiffusionDet.HIDDEN_DIM
        self.dim_dynamic = cfg.MODEL.DiffusionDet.DIM_DYNAMIC
        self.num_dynamic = cfg.MODEL.DiffusionDet.NUM_DYNAMIC
        self.num_params = self.hidden_dim * self.dim_dynamic
        self.box_pos_mode = str(getattr(cfg.MODEL.DiffusionDet, "BOX_POS_MODE", "mlp")).lower()
        self.use_cross_modulation = bool(
            cfg.MODEL.DiffusionDet.BOX_POS_ENABLED
            and getattr(cfg.MODEL.DiffusionDet, "BOX_POS_CROSS_MODULATION", False)
            and self.box_pos_mode == "conditional"
        )
        dynamic_in_dim = self.hidden_dim * 2 if self.use_cross_modulation else self.hidden_dim
        self.dynamic_layer = nn.Linear(dynamic_in_dim, self.num_dynamic * self.num_params)

        self.norm1 = nn.LayerNorm(self.dim_dynamic)
        self.norm2 = nn.LayerNorm(self.hidden_dim)

        self.activation = nn.ReLU(inplace=True)

        pooler_resolution = cfg.MODEL.ROI_BOX_HEAD.POOLER_RESOLUTION
        num_output = self.hidden_dim * pooler_resolution ** 2
        self.out_layer = nn.Linear(num_output, self.hidden_dim)
        self.norm3 = nn.LayerNorm(self.hidden_dim)

    def forward(self, pro_features, roi_features, pos_embed=None):
        '''
        pro_features: (1,  N * nr_boxes, self.d_model)
        roi_features: (49, N * nr_boxes, self.d_model)
        '''
        features = roi_features.permute(1, 0, 2)
        dynamic_input = pro_features
        if self.use_cross_modulation and pos_embed is not None:
            dynamic_input = torch.cat((pro_features, pos_embed), dim=-1)
        parameters = self.dynamic_layer(dynamic_input).permute(1, 0, 2)

        param1 = parameters[:, :, :self.num_params].view(-1, self.hidden_dim, self.dim_dynamic)
        param2 = parameters[:, :, self.num_params:].view(-1, self.dim_dynamic, self.hidden_dim)

        features = torch.bmm(features, param1)
        features = self.norm1(features)
        features = self.activation(features)

        features = torch.bmm(features, param2)
        features = self.norm2(features)
        features = self.activation(features)

        features = features.flatten(1)
        features = self.out_layer(features)
        features = self.norm3(features)
        features = self.activation(features)

        return features


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def _get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")
