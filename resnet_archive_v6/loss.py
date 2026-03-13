"""
Loss functions for GPR B-scan VAE.
- Dice Loss for structural preservation: soft Dice on pred vs target (overlap/contour).
- KLD: VAE regularization. Total loss = DiceLoss + beta * KLD. Epsilon for numerical stability.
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


def weighted_soft_dice_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """
    Soft Dice with spatial weight. weight: (1, 1, H, W) or broadcastable.
    Gives more importance to high-weight regions (e.g. hyperbola in lower part of B-scan).
    """
    pred = pred.contiguous()
    target = target.contiguous()
    w = weight.expand_as(pred)
    pred_flat = (pred * w).view(pred.size(0), -1)
    target_flat = (target * w).view(target.size(0), -1)
    inter = (pred * target * w).view(pred.size(0), -1).sum(dim=1)
    union = pred_flat.sum(dim=1) + target_flat.sum(dim=1) + epsilon
    dice = (2.0 * inter + epsilon) / union
    return (1.0 - dice).mean()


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


class GPRSplitLoss(nn.Module):
    """
    Split loss: target branch (Dice + KLD vs labels) + background branch (L1 residual).
    - target_loss: soft_dice(target_out, label) + weight_kld * KLD(mu, log_var).
    - background_loss: L1(background_out, (input - target_out).clamp(0, 1)) so background learns residual.
    When hyperbola_region_weight > 1, Dice is weighted so the lower part of the image (hyperbola region) matters more.
    Returns (total, target_loss, background_loss, dice, kld) for logging.
    """

    def __init__(
        self,
        weight_target: float = 1.0,
        weight_background: float = 0.5,
        weight_kld: float = 0.001,
        dice_epsilon: float = 1e-6,
        hyperbola_region_weight: float = 1.0,
        hyperbola_region_fraction: float = 0.6,
        direct_wave_region_fraction: float = 0.0,
        direct_wave_region_weight: float = 1.0,
    ):
        super().__init__()
        self.weight_target = weight_target
        self.weight_background = weight_background
        self.weight_kld = weight_kld
        self.dice_epsilon = dice_epsilon
        self.hyperbola_region_weight = hyperbola_region_weight
        self.hyperbola_region_fraction = hyperbola_region_fraction
        self.direct_wave_region_fraction = direct_wave_region_fraction
        self.direct_wave_region_weight = direct_wave_region_weight
        self._weight_cache = None
        self._weight_cache_shape = None

    def _get_hyperbola_weight(self, device: torch.device, H: int, W: int) -> torch.Tensor:
        """(1, 1, H, W): downweight top (direct wave), weight 1.0 middle, upweight bottom (hyperbola)."""
        if (
            self._weight_cache is not None
            and self._weight_cache_shape == (H, W)
            and self._weight_cache.device == device
        ):
            return self._weight_cache
        row = torch.linspace(0, 1, H, device=device, dtype=torch.float32)  # 0 = top, 1 = bottom
        w = torch.ones(1, 1, H, W, device=device, dtype=torch.float32)
        if self.direct_wave_region_fraction > 0:
            top_mask = row < self.direct_wave_region_fraction
            w[:, :, top_mask, :] = self.direct_wave_region_weight
        thresh = 1.0 - self.hyperbola_region_fraction
        bottom_mask = row >= thresh
        w[:, :, bottom_mask, :] = self.hyperbola_region_weight
        self._weight_cache = w
        self._weight_cache_shape = (H, W)
        return w

    def forward(
        self,
        target_out: torch.Tensor,
        background_out: torch.Tensor,
        input_raw: torch.Tensor,
        label: torch.Tensor,
        mu: torch.Tensor,
        log_var: torch.Tensor,
        clutter: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _, _, H, W = target_out.shape
        use_weighted = (
            (self.hyperbola_region_weight is not None and self.hyperbola_region_weight > 1.0)
            or (self.direct_wave_region_fraction > 0)
        )
        if use_weighted:
            weight = self._get_hyperbola_weight(target_out.device, H, W)
            dice = weighted_soft_dice_loss(
                target_out, label, weight, epsilon=self.dice_epsilon
            )
        else:
            dice = soft_dice_loss(target_out, label, epsilon=self.dice_epsilon)
        kld = kld_loss(mu, log_var)
        target_loss = dice + self.weight_kld * kld
        # When clutter is provided and non-zero, background branch learns clutter; else residual
        if clutter is not None and clutter.numel() > 0:
            has_clutter = clutter.view(clutter.size(0), -1).max(dim=1, keepdim=True)[0].view(clutter.size(0), 1, 1, 1).expand_as(clutter)
            residual = (input_raw - target_out).clamp(0.0, 1.0)
            background_target = torch.where(has_clutter > 1e-6, clutter, residual)
        else:
            background_target = (input_raw - target_out).clamp(0.0, 1.0)
        background_loss = F.l1_loss(background_out, background_target)
        total = self.weight_target * target_loss + self.weight_background * background_loss
        return total, target_loss, background_loss, dice, kld
