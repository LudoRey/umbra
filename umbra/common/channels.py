"""Handling images that may or may not carry a trailing channel axis."""
from typing import Literal

import numpy as np


def broadcast_over_channels(pixel_map: np.ndarray, img: np.ndarray) -> np.ndarray:
    """Reshape a per-pixel map so that it broadcasts over the channels of ``img``, if it has any."""
    return pixel_map.reshape(*pixel_map.shape, *(1,) * (img.ndim - pixel_map.ndim))


def grayscale(img: np.ndarray, method: Literal["green", "mean"] = "green") -> np.ndarray:
    """
    The green channel of ``img`` or the mean of its channels, or ``img`` itself when it has none. Only the mean is a copy.

    Each channel saturates over a different area, and the mean mixes their edges. The green channel has only one.
    """
    if img.ndim == 2:
        return img
    return img.mean(axis=2) if method == "mean" else img[..., 1]
