# ========================================
# Modified by Shoufa Chen
# ========================================
# Modified by Peize Sun, Rufeng Zhang
# Contact: {sunpeize, cxrfzhang}@foxmail.com
#
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
from detectron2.config import CfgNode as CN


def add_diffusiondet_config(cfg):
    """
    Add config for DiffusionDet
    """
    cfg.MODEL.DiffusionDet = CN()
    cfg.MODEL.DiffusionDet.NUM_CLASSES = 80
    cfg.MODEL.DiffusionDet.NUM_PROPOSALS = 300

    # RCNN Head.
    cfg.MODEL.DiffusionDet.NHEADS = 8
    cfg.MODEL.DiffusionDet.DROPOUT = 0.0
    cfg.MODEL.DiffusionDet.DIM_FEEDFORWARD = 2048
    cfg.MODEL.DiffusionDet.ACTIVATION = 'relu'
    cfg.MODEL.DiffusionDet.HIDDEN_DIM = 256
    cfg.MODEL.DiffusionDet.NUM_CLS = 1
    cfg.MODEL.DiffusionDet.NUM_REG = 3
    cfg.MODEL.DiffusionDet.NUM_HEADS = 6
    cfg.MODEL.DiffusionDet.BOX_POS_ENABLED = False
    cfg.MODEL.DiffusionDet.BOX_POS_MODE = "mlp"  # mlp / sine / conditional
    cfg.MODEL.DiffusionDet.BOX_POS_NORMALIZATION = "envelope"
    cfg.MODEL.DiffusionDet.BOX_POS_SCALE = 1.0
    cfg.MODEL.DiffusionDet.BOX_POS_NUM_FREQS = 16
    cfg.MODEL.DiffusionDet.BOX_POS_CROSS_MODULATION = False
    # Analysis-only switches. They are off by default and should not affect
    # normal training/evaluation unless explicitly enabled from a script/CLI.
    cfg.MODEL.DiffusionDet.ATTENTION_ANALYSIS_ENABLED = False
    cfg.MODEL.DiffusionDet.ATTENTION_ANALYSIS_DUMP_DIR = ""
    cfg.MODEL.DiffusionDet.ATTENTION_ANALYSIS_MAX_DUMPS = 0
    cfg.MODEL.DiffusionDet.BOX_POS_INTERVENTION = "none"  # none / shuffle / zero
    cfg.MODEL.DiffusionDet.DEFORMABLE_CROSS_ATTN_ENABLED = False
    cfg.MODEL.DiffusionDet.DEFORMABLE_CROSS_N_POINTS = 4
    cfg.MODEL.DiffusionDet.DEFORMABLE_REF_MODE = "2d"  # 2d / 4d
    cfg.MODEL.DiffusionDet.DEFORMABLE_REF_USE_IMAGE_SIZE = False
    cfg.MODEL.DiffusionDet.DEFORMABLE_REF_CLAMP = True
    cfg.MODEL.DiffusionDet.DEFORMABLE_DEBUG_LOG_INTERVAL = 0
    cfg.MODEL.DiffusionDet.HCS_ENABLED = False
    cfg.MODEL.DiffusionDet.HCS_MODE = "flat"  # flat / hierarchy / uncertainty
    cfg.MODEL.DiffusionDet.HCS_EMBED_DIM = 128
    cfg.MODEL.DiffusionDet.HCS_CURVATURE = 1.0
    cfg.MODEL.DiffusionDet.HCS_TEMPERATURE = 0.05
    cfg.MODEL.DiffusionDet.HCS_ANCHOR_INIT = ""
    cfg.MODEL.DiffusionDet.HCS_HIERARCHY_FILE = ""
    cfg.MODEL.DiffusionDet.HCS_UNCERTAINTY = False
    cfg.MODEL.DiffusionDet.HCS_CONTRASTIVE_WEIGHT = 0.3
    cfg.MODEL.DiffusionDet.HCS_MID_WEIGHT = 0.3
    cfg.MODEL.DiffusionDet.HCS_COARSE_WEIGHT = 0.2
    cfg.MODEL.DiffusionDet.HCS_CONSIST_WEIGHT = 0.1
    cfg.MODEL.DiffusionDet.HCS_UNCERT_MIN_WEIGHT = 0.2

    # Dynamic Conv.
    cfg.MODEL.DiffusionDet.NUM_DYNAMIC = 2
    cfg.MODEL.DiffusionDet.DIM_DYNAMIC = 64

    # Loss.
    cfg.MODEL.DiffusionDet.CLASS_WEIGHT = 2.0
    cfg.MODEL.DiffusionDet.GIOU_WEIGHT = 2.0
    cfg.MODEL.DiffusionDet.L1_WEIGHT = 5.0
    cfg.MODEL.DiffusionDet.DEEP_SUPERVISION = True
    cfg.MODEL.DiffusionDet.NO_OBJECT_WEIGHT = 0.1

    # Focal Loss.
    cfg.MODEL.DiffusionDet.USE_FOCAL = True
    cfg.MODEL.DiffusionDet.USE_FED_LOSS = False
    cfg.MODEL.DiffusionDet.ALPHA = 0.25
    cfg.MODEL.DiffusionDet.GAMMA = 2.0
    cfg.MODEL.DiffusionDet.PRIOR_PROB = 0.01

    # Dynamic K
    cfg.MODEL.DiffusionDet.OTA_K = 5

    # Granularity-aware MVP (A+B+weak C), off by default for easy rollback.
    cfg.MODEL.DiffusionDet.GRANULARITY_ENABLED = False
    cfg.MODEL.DiffusionDet.GRANULARITY_MODE = "dataset_prior"  # dataset_prior / heuristic / learned
    cfg.MODEL.DiffusionDet.GRANULARITY_PART_CENTER_RADIUS = 1.5
    cfg.MODEL.DiffusionDet.GRANULARITY_WHOLE_CENTER_RADIUS = 2.5
    cfg.MODEL.DiffusionDet.GRANULARITY_PART_COST_BBOX_SCALE = 1.2
    cfg.MODEL.DiffusionDet.GRANULARITY_WHOLE_COST_BBOX_SCALE = 0.9
    cfg.MODEL.DiffusionDet.GRANULARITY_PART_COST_GIOU_SCALE = 0.8
    cfg.MODEL.DiffusionDet.GRANULARITY_WHOLE_COST_GIOU_SCALE = 1.1
    cfg.MODEL.DiffusionDet.GRANULARITY_PART_AREA_RATIO_THR = 0.03
    cfg.MODEL.DiffusionDet.GRANULARITY_ROUTER_ENABLED = False
    cfg.MODEL.DiffusionDet.GRANULARITY_NUM_EXPERTS = 2
    cfg.MODEL.DiffusionDet.GRANULARITY_ROUTER_SUPERVISED = True
    cfg.MODEL.DiffusionDet.GRANULARITY_ROUTER_LOSS_WEIGHT = 0.2
    cfg.MODEL.DiffusionDet.GRANULARITY_ENTROPY_WEIGHT = 0.01

    # Seesaw / class-balanced focal (long-tail). JSON file: {"freq": [f0,...,f_{K-1}]} counts or probs.
    cfg.MODEL.DiffusionDet.USE_SEESAW = False
    cfg.MODEL.DiffusionDet.SEESAW_P = 0.8
    cfg.MODEL.DiffusionDet.SEESAW_Q = 2.0
    cfg.MODEL.DiffusionDet.CLASS_FREQ_FILE = ""

    # Varifocal-style classification loss
    cfg.MODEL.DiffusionDet.USE_VFL = False
    cfg.MODEL.DiffusionDet.VFL_ALPHA = 0.75
    cfg.MODEL.DiffusionDet.VFL_GAMMA = 2.0

    # Missing-label PU: discount cls loss on unmatched high-score low-IoU queries
    cfg.MODEL.DiffusionDet.MISSING_LABEL_PU_ENABLED = False
    cfg.MODEL.DiffusionDet.PU_SCORE_TAU = 0.7
    cfg.MODEL.DiffusionDet.PU_MAX_GT_IOU = 0.1
    cfg.MODEL.DiffusionDet.PU_NEG_DISCOUNT = 0.3

    # Auxiliary attribute head (multi-label), ATTR_DECOMP_FILE = YAML with num_attr + targets matrix
    cfg.MODEL.DiffusionDet.ATTR_HEAD_ENABLED = False
    cfg.MODEL.DiffusionDet.ATTR_LOSS_WEIGHT = 0.2
    cfg.MODEL.DiffusionDet.ATTR_DECOMP_FILE = ""
    cfg.MODEL.DiffusionDet.ATTR_NUM_LOGITS = 0  # 0 = infer from file at build time

    # Optional pseudo labels (merged at train time; used with CopyPasteDatasetMapper or DiffusionDetDatasetMapper)
    cfg.MODEL.DiffusionDet.PSEUDO_LABELS_FILE = ""
    cfg.MODEL.DiffusionDet.PSEUDO_LABEL_WEIGHT = 0.3

    # Diffusion
    cfg.MODEL.DiffusionDet.SNR_SCALE = 2.0
    cfg.MODEL.DiffusionDet.SAMPLE_STEP = 1

    # Inference
    cfg.MODEL.DiffusionDet.USE_NMS = True

    # IoU / localization quality branch (score calibration at inference)
    cfg.MODEL.DiffusionDet.IOU_QUALITY_ENABLED = False
    cfg.MODEL.DiffusionDet.IOU_QUALITY_WEIGHT = 1.0
    cfg.MODEL.DiffusionDet.IOU_QUALITY_ALPHA = 0.5

    # Swin Backbones
    cfg.MODEL.SWIN = CN()
    cfg.MODEL.SWIN.SIZE = 'B'  # 'T', 'S', 'B'
    cfg.MODEL.SWIN.USE_CHECKPOINT = False
    cfg.MODEL.SWIN.OUT_FEATURES = (0, 1, 2, 3)  # modify

    # Optimizer.
    cfg.SOLVER.OPTIMIZER = "ADAMW"
    cfg.SOLVER.BACKBONE_MULTIPLIER = 1.0

    # Input augmentation.
    cfg.INPUT.COLOR_JITTER = CN()
    cfg.INPUT.COLOR_JITTER.ENABLED = False
    cfg.INPUT.COLOR_JITTER.BRIGHTNESS = 0.4
    cfg.INPUT.COLOR_JITTER.CONTRAST = 0.4
    cfg.INPUT.COLOR_JITTER.SATURATION = 0.4
    cfg.INPUT.COLOR_JITTER.HUE = 0.1
    cfg.INPUT.LSJ = CN()
    cfg.INPUT.LSJ.ENABLED = False
    cfg.INPUT.LSJ.IMAGE_SIZE = 1024
    cfg.INPUT.LSJ.MIN_SCALE = 0.1
    cfg.INPUT.LSJ.MAX_SCALE = 2.0

    # TTA.
    cfg.TEST.AUG.MIN_SIZES = (400, 500, 600, 640, 700, 900, 1000, 1100, 1200, 1300, 1400, 1800, 800)
    cfg.TEST.AUG.CVPODS_TTA = True
    cfg.TEST.AUG.SCALE_FILTER = True
    # Inference calibration (SLB / long-tail)
    cfg.TEST.LOGIT_ADJUST_PRIOR_FILE = ""
    cfg.TEST.LOGIT_ADJUST_TAU = 0.0
    cfg.TEST.PER_CLASS_SCORE_THRESH = []
    cfg.TEST.MAX_PER_IMAGE = -1

    cfg.TEST.AUG.SCALE_RANGES = ([96, 10000], [96, 10000], 
                                 [64, 10000], [64, 10000],
                                 [64, 10000], [0, 10000],
                                 [0, 10000], [0, 256],
                                 [0, 256], [0, 192],
                                 [0, 192], [0, 96],
                                 [0, 10000])
