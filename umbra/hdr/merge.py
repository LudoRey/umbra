"""How the sun-registered and moon-registered composites are merged across the moon's limb."""
import numpy as np

from umbra.common import channels, coords, disk
from umbra.hdr import weighting


def merge(
    sun_img: np.ndarray,
    moon_img: np.ndarray,
    center: np.ndarray,
    radius: float,
    moon_mask_margin: float,
    low_threshold: float,
    percentile: float = 90,
) -> np.ndarray:
    """
    Merge the sun-registered and moon-registered composites across the moon's limb.

    Inside the moon mask of the reference image, the sun-registered composite is the shortest stack
    alone, which shows the reference image's moon with the noise of a single frame. The
    moon-registered composite takes over there, with the weight of :func:`moon_weights`.

    Parameters
    ----------
    sun_img, moon_img : np.ndarray
        The sun-registered and moon-registered composites, of shape (H, W) or (H, W, C), on the
        brightness scale of the shortest stack.
    center : np.ndarray
        The (x, y) position of the reference image's moon.
    radius : float
        The moon radius, in pixels.
    moon_mask_margin : float
        How far past ``radius`` the moon mask extends, in pixels.
    low_threshold : float
        The level below which the shortest stack is rejected, in pixel values.
    percentile : float
        The percentile of the sun-registered composite's brightness, over the last pixel of the moon
        mask, from which the sun-registered composite is used alone.

    Returns
    -------
    merged_img : np.ndarray
        The merged image, of the same shape as the composites.
    """
    weights = moon_weights(sun_img, center, radius, moon_mask_margin, low_threshold, percentile)
    weights = channels.broadcast_over_channels(weights, sun_img)
    return weights * moon_img + (1 - weights) * sun_img


def moon_weights(
    sun_img: np.ndarray,
    center: np.ndarray,
    radius: float,
    moon_mask_margin: float,
    low_threshold: float,
    percentile: float = 90,
) -> np.ndarray:
    """
    The weight of the moon-registered composite in :func:`merge`: the product of
    :func:`distance_weights` and :func:`brightness_weights`.
    """
    region = coords.Region.from_shape(sun_img.shape[:2])
    return (distance_weights(center, radius, moon_mask_margin, region)
            * brightness_weights(sun_img, center, radius, moon_mask_margin, low_threshold, percentile))


def distance_weights(center: np.ndarray, radius: float, moon_mask_margin: float, region: coords.Region) -> np.ndarray:
    """1 at ``radius``, falling linearly to 0 at ``radius + moon_mask_margin``."""
    return disk.smooth_disk(center, radius, region, moon_mask_margin)


def brightness_weights(
    sun_img: np.ndarray,
    center: np.ndarray,
    radius: float,
    moon_mask_margin: float,
    low_threshold: float,
    percentile: float = 90,
) -> np.ndarray:
    """
    1 where the sun-registered composite is at or below ``low_threshold``, 0 from :func:`fade_threshold`,
    linear in between.

    Brightness is the lowest channel, as in :func:`umbra.hdr.weighting.in_range`.
    """
    brightness, _ = weighting.channel_bounds(sun_img)
    fade = fade_threshold(sun_img, center, radius, moon_mask_margin, percentile)
    if fade > low_threshold:
        return np.clip((fade - brightness) / (fade - low_threshold), 0, 1)
    # The corona at the mask's border is below the low threshold: the fade narrows to a step at it.
    return (brightness <= low_threshold).astype(np.float32)


def fade_threshold(
    sun_img: np.ndarray,
    center: np.ndarray,
    radius: float,
    moon_mask_margin: float,
    percentile: float = 90,
) -> float:
    """
    The ``percentile`` of the sun-registered composite's brightness over the last pixel of the moon mask.

    The brightness weight has reached 0 there for most pixels, so the merge leaves no edge at the
    mask's border. Prominences are brighter than the corona around them and cover few angles, so a
    percentile below theirs ignores them.
    """
    brightness, _ = weighting.channel_bounds(sun_img)
    distances = disk.distance_map(center, coords.Region.from_shape(sun_img.shape[:2]))
    edge = (distances >= radius + moon_mask_margin - 1) & (distances < radius + moon_mask_margin)
    return float(np.percentile(brightness[edge], percentile))
