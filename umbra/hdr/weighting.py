"""How much each stack contributes to each pixel of the composite."""
import cv2
import numpy as np

from umbra.common import channels


def in_range(img: np.ndarray, low: float, high: float) -> np.ndarray:
    """Mask of the pixels whose every channel lies strictly within ``[low, high]``."""
    lowest, highest = _channel_bounds(img)
    return (lowest > low) & (highest < high)


def feathered_weights(valid: np.ndarray, feathering: float) -> np.ndarray:
    """
    Weight of each pixel of the mask ``valid``, rising from 0 to 1 over ``feathering`` pixels from its edge.

    The weight is the distance to the nearest pixel outside ``valid``, divided by ``feathering``
    and capped at 1, so every pixel outside ``valid`` weighs exactly 0. A feathering of 0 gives ``valid`` itself.
    """
    if feathering == 0:
        return valid.astype(np.float32)
    distance = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return np.minimum(distance / feathering, 1)


def _channel_bounds(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The per-pixel minimum and maximum over the channels, which a mono image does not have."""
    if img.ndim == 2:
        return img, img
    return img.min(axis=2), img.max(axis=2)


def running_composite(hdr_img: np.ndarray, sum_weights: np.ndarray) -> np.ndarray:
    """Normalize the partial composite for display, leaving the pixels no stack has covered yet black."""
    weights = channels.broadcast_over_channels(sum_weights, hdr_img)
    return np.divide(hdr_img, weights, out=np.zeros_like(hdr_img), where=weights > 0)
