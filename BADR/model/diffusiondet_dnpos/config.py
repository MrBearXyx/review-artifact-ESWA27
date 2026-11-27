from diffusiondet.config import add_diffusiondet_config
from .augment import add_copypaste_config


def add_diffusiondet_dnpos_config(cfg):
    add_diffusiondet_config(cfg)

    cfg.MODEL.DiffusionDet.DNPOS_ENABLED = False
    cfg.MODEL.DiffusionDet.DNPOS_NUM_QUERIES = 100
    cfg.MODEL.DiffusionDet.DNPOS_BOX_NOISE_SCALE = 0.2
    cfg.MODEL.DiffusionDet.DNPOS_LOSS_WEIGHT = 0.5
    cfg.MODEL.DiffusionDet.DNPOS_USE_AUX = False
    cfg.MODEL.DiffusionDet.DNPOS_FUSION = False

    add_copypaste_config(cfg)
