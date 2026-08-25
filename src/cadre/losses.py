"""Retrieval-side auxiliary losses with independently testable contracts."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def language_correlation_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    num_languages: int,
    eps: float = 1e-5,
) -> torch.Tensor:
    """LANCER's mean absolute feature/language correlation.

    This follows the released implementation: sample covariance and variance,
    one-hot language labels, then the mean absolute standardized correlation.
    """
    if features.ndim != 2 or labels.ndim != 1:
        raise ValueError("features must be [batch, dim] and labels [batch]")
    if features.size(0) != labels.size(0) or features.size(0) < 2:
        raise ValueError("features/labels need the same batch size >= 2")
    z = F.one_hot(labels, num_languages).to(features.dtype)
    xc = features - features.mean(0, keepdim=True)
    zc = z - z.mean(0, keepdim=True)
    cov = xc.T @ zc / (features.size(0) - 1)
    var_x = torch.var(features, dim=0, unbiased=True)
    var_z = torch.var(z, dim=0, unbiased=True)
    corr = cov / (torch.sqrt(var_x[:, None] * var_z[None, :]) + eps)
    return corr.abs().mean()
