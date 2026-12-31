"""CPU-capable end-to-end binary transformer fine-tuning."""

import torch
import torch.nn.functional as F
import math
from numbers import Real


def binary_loss(logits, labels, mode, positive_weight=1.0, gamma=2.0):
    if logits.shape != labels.shape:
        raise ValueError("Logits and labels must align")
    if (
        not logits.numel()
        or not torch.isfinite(logits).all().item()
        or not torch.isfinite(labels).all().item()
        or not ((labels == 0) | (labels == 1)).all().item()
    ):
        raise ValueError("Finite logits and binary reference labels required")
    if mode == "bce":
        return F.binary_cross_entropy_with_logits(logits, labels)
    if mode == "weighted_bce":
        if (
            isinstance(positive_weight, bool)
            or not isinstance(positive_weight, Real)
            or not math.isfinite(positive_weight)
            or positive_weight <= 0
        ):
            raise ValueError("Invalid positive weight")
        return F.binary_cross_entropy_with_logits(
            logits, labels, pos_weight=logits.new_tensor(positive_weight)
        )
    if mode == "focal":
        if (
            isinstance(gamma, bool)
            or not isinstance(gamma, Real)
            or not math.isfinite(gamma)
            or gamma < 0
        ):
            raise ValueError("Invalid gamma")
        ce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        return ((-torch.expm1(-ce)).pow(gamma) * ce).mean()
    raise ValueError("Unknown loss")
