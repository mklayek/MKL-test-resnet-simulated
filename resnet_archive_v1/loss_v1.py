"""
Loss functions for GPR B-scan VAE.
- Dice Loss for structural preservation: soft Dice on pred vs target (overlap/contour).
- KLD: VAE regularization. Total loss = DiceLoss + beta * KLD. Epsilon for numerical stability.
ARCHIVE _v1: pre-split version.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_dice_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    epsilon: float = 1e-6,
    reduce: bool = True,
) -> torch.Tensor:
    """
    Soft Dice Loss for continuous outputs (suitable for regression).
    pred, target: (N, C, H, W) in [0, 1] or similar range.
    """
    pred = pred.contiguous().view(pred.size(0), -1)
    target = target.contiguous().view(target.size(0), -1)
    intersection = (pred * target).sum(dim=1)
    union = pred.sum(dim=1) + target.sum(dim=1) + epsilon
    dice = (2.0 * intersection + epsilon) / union
    loss = 1.0 - dice
    if reduce:
        return loss.mean()
    return loss


def kld_loss(mu: torch.Tensor, log_var: torch.Tensor, reduce: bool = True) -> torch.Tensor:
    """KL divergence from N(mu, sigma^2) to N(0, 1). log_var clamped for numerical stability."""
    log_var = torch.clamp(log_var, -20.0, 20.0)
    kld = -0.5 * (1 + log_var - mu.pow(2) - log_var.exp())
    if reduce:
        return kld.sum(dim=1).mean()
    return kld.sum(dim=1)


class GPRVAELoss(nn.Module):
    """
    Combined loss: Dice Loss (structural preservation) + beta * KLD.
    Dice aligns predicted and target B-scan structure; beta weights the VAE regularizer.
    """

    def __init__(self, beta: float = 0.001, dice_epsilon: float = 1e-6):
        super().__init__()
        self.beta = beta
        self.dice_epsilon = dice_epsilon

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mu: torch.Tensor,
        log_var: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dice = soft_dice_loss(pred, target, epsilon=self.dice_epsilon)
        kld = kld_loss(mu, log_var)
        total = dice + self.beta * kld
        return total, dice, kld
