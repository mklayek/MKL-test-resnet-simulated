"""
Target muted crop: zero the top (muted/blank) region of the target tensor T.

When building D = T + C + N, the target component T (hyperbola) can have its top
rows zeroed so the top of the B-scan is dominated by real clutter C rather than
synthetic direct wave. Use apply_target_muted_crop(T, n_mute) before adding T to C.
"""

from __future__ import annotations

import numpy as np


def apply_target_muted_crop(
    target: np.ndarray,
    n_mute: int | None = None,
    mute_fraction: float | None = None,
) -> np.ndarray:
    """
    Zero the top muted rows of the target tensor (in-place or copy).

    Args:
        target: 2D array (time_steps, num_traces), e.g. hyperbola-only or direct+hyperbola.
        n_mute: Number of top rows to zero. If set, mute_fraction is ignored.
        mute_fraction: Fraction of height to zero (e.g. 0.2 = top 20%). Used only if n_mute is None.

    Returns:
        The same array with top rows zeroed (modified in place if possible).
    """
    if target.size == 0:
        return target
    H = target.shape[0]
    if n_mute is None:
        if mute_fraction is not None and 0 <= mute_fraction < 1:
            n_mute = int(round(H * mute_fraction))
        else:
            n_mute = 0
    n_mute = max(0, min(n_mute, H))
    target[:n_mute, :] = 0.0
    return target


def crop_target_muted_region(
    target: np.ndarray,
    n_mute: int | None = None,
    mute_fraction: float | None = None,
    copy: bool = True,
) -> np.ndarray:
    """
    Return target with top muted rows zeroed (optionally copy).

    Args:
        target: 2D (time_steps, num_traces).
        n_mute: Number of top rows to zero.
        mute_fraction: Fraction of height to zero if n_mute is None.
        copy: If True, return a copy so original is unchanged; else modify in place.

    Returns:
        Target with T[:n_mute, :] = 0.
    """
    if copy:
        target = target.copy()
    return apply_target_muted_crop(target, n_mute=n_mute, mute_fraction=mute_fraction)
