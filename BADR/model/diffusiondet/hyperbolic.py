import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn


def _safe_norm(x: torch.Tensor, dim: int = -1, keepdim: bool = True, eps: float = 1e-9) -> torch.Tensor:
    return torch.linalg.norm(x, dim=dim, keepdim=keepdim).clamp_min(eps)


def project_to_poincare_ball(x: torch.Tensor, c: float, eps: float = 1e-5) -> torch.Tensor:
    max_norm = (1.0 / (c ** 0.5)) - eps
    norm = _safe_norm(x, keepdim=True)
    scale = torch.where(norm > max_norm, max_norm / norm, torch.ones_like(norm))
    return x * scale


def expmap0(v: torch.Tensor, c: float) -> torch.Tensor:
    sqrt_c = c ** 0.5
    v_norm = _safe_norm(v, keepdim=True)
    out = torch.tanh(sqrt_c * v_norm) * v / (sqrt_c * v_norm)
    return project_to_poincare_ball(out, c)


def poincare_distance(x: torch.Tensor, y: torch.Tensor, c: float) -> torch.Tensor:
    x2 = torch.sum(x * x, dim=-1, keepdim=True)
    y2 = torch.sum(y * y, dim=-1, keepdim=True)
    diff2 = torch.sum((x - y) * (x - y), dim=-1, keepdim=True)
    denom = ((1.0 - c * x2).clamp_min(1e-8) * (1.0 - c * y2).clamp_min(1e-8)).clamp_min(1e-8)
    z = 1.0 + 2.0 * c * diff2 / denom
    z = z.clamp_min(1.0 + 1e-7)
    dist = torch.acosh(z) / (c ** 0.5)
    return dist.squeeze(-1)


class PoincareClassifier(nn.Module):
    """Flat hyperbolic classifier with class anchors in the Poincare ball."""

    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        embed_dim: int = 128,
        curvature: float = 1.0,
        temperature: float = 0.05,
        anchor_init_path: str = "",
    ):
        super().__init__()
        self.in_dim = in_dim
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.curvature = float(curvature)
        self.temperature = float(temperature)

        self.proj = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.ReLU(inplace=True),
            nn.Linear(in_dim, embed_dim),
        )
        self.class_anchors = nn.Parameter(torch.randn(num_classes, embed_dim) * 0.01)
        self._maybe_load_anchor_init(anchor_init_path)

    def _maybe_load_anchor_init(self, anchor_init_path: str) -> None:
        if not anchor_init_path:
            return
        path = Path(anchor_init_path)
        if not path.exists():
            raise FileNotFoundError(f"HCS anchor file does not exist: {anchor_init_path}")
        payload = torch.load(path, map_location="cpu")
        anchors = payload["anchors"] if isinstance(payload, dict) and "anchors" in payload else payload
        if anchors.shape != self.class_anchors.shape:
            raise ValueError(
                f"HCS anchor shape mismatch, expected {tuple(self.class_anchors.shape)} got {tuple(anchors.shape)}"
            )
        with torch.no_grad():
            self.class_anchors.copy_(anchors.float())

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_euclid = self.proj(x)
        z_hyper = expmap0(z_euclid, self.curvature)

        anchors_hyper = expmap0(self.class_anchors, self.curvature)
        dists = poincare_distance(
            z_hyper.unsqueeze(1).expand(-1, self.num_classes, -1),
            anchors_hyper.unsqueeze(0).expand(z_hyper.shape[0], -1, -1),
            self.curvature,
        )
        logits = -dists / self.temperature
        norms = _safe_norm(z_hyper, keepdim=False)
        return logits, z_hyper, norms


@dataclass
class HierarchyLevel:
    name: str
    labels: List[str]
    fine_to_level: torch.Tensor


def load_hierarchy(path: str) -> Dict[str, List[str]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class HierarchicalPoincareClassifier(nn.Module):
    """Three-level hyperbolic classifier for coarse/mid/fine prediction."""

    def __init__(
        self,
        in_dim: int,
        fine_labels: List[str],
        hierarchy_path: str,
        embed_dim: int = 128,
        curvature: float = 1.0,
        temperature: float = 0.05,
        anchor_init_path: str = "",
    ):
        super().__init__()
        self.in_dim = in_dim
        self.fine_labels = fine_labels
        self.embed_dim = embed_dim
        self.curvature = float(curvature)
        self.temperature = float(temperature)

        hierarchy = load_hierarchy(hierarchy_path)
        coarse_labels = hierarchy["coarse_labels"]
        mid_labels = hierarchy["mid_labels"]
        fine_to_mid = hierarchy["fine_to_mid"]
        fine_to_coarse = hierarchy["fine_to_coarse"]

        self.register_buffer("fine_to_mid", torch.tensor(fine_to_mid, dtype=torch.long))
        self.register_buffer("fine_to_coarse", torch.tensor(fine_to_coarse, dtype=torch.long))

        self.proj = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.ReLU(inplace=True),
            nn.Linear(in_dim, embed_dim),
        )
        self.fine_anchors = nn.Parameter(torch.randn(len(fine_labels), embed_dim) * 0.01)
        self.mid_anchors = nn.Parameter(torch.randn(len(mid_labels), embed_dim) * 0.01)
        self.coarse_anchors = nn.Parameter(torch.randn(len(coarse_labels), embed_dim) * 0.01)
        self._maybe_load_anchor_init(anchor_init_path)

    def _maybe_load_anchor_init(self, anchor_init_path: str) -> None:
        if not anchor_init_path:
            return
        path = Path(anchor_init_path)
        if not path.exists():
            raise FileNotFoundError(f"HCS anchor file does not exist: {anchor_init_path}")
        payload = torch.load(path, map_location="cpu")
        if not isinstance(payload, dict):
            raise ValueError("Hierarchical anchor init must be a dict with fine/mid/coarse keys.")
        with torch.no_grad():
            for key, param in [("fine", self.fine_anchors), ("mid", self.mid_anchors), ("coarse", self.coarse_anchors)]:
                if key not in payload:
                    continue
                arr = payload[key].float()
                if arr.shape != param.shape:
                    raise ValueError(f"Anchor shape mismatch for {key}, expected {tuple(param.shape)} got {tuple(arr.shape)}")
                param.copy_(arr)

    def _distance_logits(self, z_hyper: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
        anchors_hyper = expmap0(anchors, self.curvature)
        d = poincare_distance(
            z_hyper.unsqueeze(1).expand(-1, anchors_hyper.shape[0], -1),
            anchors_hyper.unsqueeze(0).expand(z_hyper.shape[0], -1, -1),
            self.curvature,
        )
        return -d / self.temperature

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        z_euclid = self.proj(x)
        z_hyper = expmap0(z_euclid, self.curvature)
        out = {
            "z_hyper": z_hyper,
            "z_norm": _safe_norm(z_hyper, keepdim=False),
            "logits_fine": self._distance_logits(z_hyper, self.fine_anchors),
            "logits_mid": self._distance_logits(z_hyper, self.mid_anchors),
            "logits_coarse": self._distance_logits(z_hyper, self.coarse_anchors),
        }
        return out


class UncertaintyModule(nn.Module):
    """Norm-based uncertainty and coarse/mid/fine fallback."""

    def __init__(self, fine_threshold: float = 0.4, mid_threshold: float = 0.6):
        super().__init__()
        self.fine_threshold = float(fine_threshold)
        self.mid_threshold = float(mid_threshold)

    def uncertainty_from_norm(self, z_norm: torch.Tensor) -> torch.Tensor:
        return (1.0 - z_norm).clamp(0.0, 1.0)

    def predict_level(self, z_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        unc = self.uncertainty_from_norm(z_norm)
        use_fine = unc < self.fine_threshold
        use_mid = (unc >= self.fine_threshold) & (unc < self.mid_threshold)
        use_coarse = unc >= self.mid_threshold
        return use_fine, use_mid, use_coarse

    def uncertainty_weight(self, z_norm: torch.Tensor, min_weight: float = 0.2) -> torch.Tensor:
        # Larger norm implies more confident fine-grained classification.
        w = z_norm.clamp(0.0, 1.0)
        return (min_weight + (1.0 - min_weight) * w).detach()
