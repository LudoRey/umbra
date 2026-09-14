from collections.abc import Sequence
from pathlib import Path
from typing import cast

import astropy.io.fits
import numpy as np

from umbra.common import channels, context, coords, fits, imageio
from umbra.common.disk import binary_disk
from umbra.common.polar import angle_map, radius_map
from umbra.common.terminal import cprint
from umbra.hdr import equalization, io, weighting

# In the sun-registered stacks, some pixels near the moon were covered by the moon in every frame of
# their group, so the stack holds the moon there. A disk of this many moon radii, centred on the mean
# moon position, contains all of them. The brightness fit ignores it, and only inside it may a pixel
# be left uncovered by every stack.
MOON_RADIUS_FACTOR = 1.15


def compose(
    filepaths: Sequence[Path],
    headers: Sequence[astropy.io.fits.Header],
    low_threshold: float,
    low_smoothness: float,
    high_threshold: float,
    high_smoothness: float,
    equalization_params: Sequence[equalization.EqualizationParams] | None = None,
) -> tuple[np.ndarray, astropy.io.fits.Header, list[equalization.EqualizationParams]]:
    """
    Combine per-exposure stacks of one alignment into a single HDR image.

    Each stack sees only part of the corona: the longest exposure saturates over the inner
    corona, the shortest drowns the outer corona in noise. Walking from the longest exposure
    to the shortest, every stack is put on the brightness scale of the one before it and added
    to a weighted average, so that each pixel is drawn from the exposures that recorded it
    within their usable range.

    Parameters
    ----------
    filepaths : sequence of paths
        The stacks, longest exposure first.
    headers : sequence of headers
        The header of each stack.
    low_threshold, low_smoothness, high_threshold, high_smoothness : float
        The weighting parameters, in pixel values.
    equalization_params : sequence of EqualizationParams or None
        For each stack after the first, the parameters that put it on the brightness of the previous one.
        None fits them with :func:`umbra.hdr.equalization.fit`.

    Returns
    -------
    hdr_img : np.ndarray
        The composite, on the brightness scale of the longest exposure.
    header : astropy.io.fits.Header
        The header common to the stacks, with their mean moon geometry.
    equalization_params : list of EqualizationParams
        The parameters used for each stack after the first.
    """
    shape = fits.extract_shape(headers[0])
    geometry = io.read_moon_geometry(headers, filepaths[0].parent)
    exposure_times = io.read_exposure_times(headers, filepaths)

    center = np.array([geometry["MOON-X"], geometry["MOON-Y"]])
    moon_radius = cast(float, geometry["MOON-R"])
    moon_mask = binary_disk(center, MOON_RADIUS_FACTOR * moon_radius, coords.Region.from_shape(shape))
    img_theta = angle_map(center[0], center[1], shape=shape[:2])
    # The angular variation fades to zero from the limb inwards, to avoid a discontinuity at the center.
    img_damping = np.clip(radius_map(center[0], center[1], shape=shape[:2]) / moon_radius, 0, 1)
    cprint(f"Only pixels between {low_threshold:.5f} and {high_threshold:.5f} will be kept.")

    num_stacks = len(filepaths)
    hdr_img = np.zeros(shape, dtype=np.float32)
    sum_weights = np.zeros(shape[:2], dtype=np.float32)
    previous_mean = np.inf
    img_y, valid_y = None, None
    used_params: list[equalization.EqualizationParams] = []
    for index, filepath in enumerate(filepaths):
        cprint(f"Compositing {filepath.name} ({index + 1}/{num_stacks}):", style="bold", color="cyan")
        img_x, _ = imageio.read(filepath)

        # The groups were sorted by keyword value, never by measured brightness. Check the two agree
        # before fitting this stack onto a scale that could not represent it.
        current_mean = float(img_x.mean())
        if current_mean >= previous_mean:
            raise ValueError(
                f"{filepath.name} (mean {current_mean:.5f}) is not fainter than {filepaths[index-1].name} "
                f"(mean {previous_mean:.5f}): the stacks are not sorted by decreasing exposure. Group by a "
                "keyword whose sort order matches irradiance, such as the exposure time.")
        previous_mean = current_mean

        if index == 0:
            longest_over_moon = img_x[moon_mask]
        valid_x = weighting.in_range(img_x, low_threshold, high_threshold)
        # Each end of the ladder keeps the pixels no other stack measures: the longest exposure its
        # dark ones, the shortest its bright ones. The fit mask above still rejects both.
        low = (0.0, 0.0) if index == 0 else (low_threshold, low_smoothness)
        high = (1.0, 0.0) if index == num_stacks - 1 else (high_threshold, high_smoothness)
        weights = weighting.saturation_weighting(img_x, *low, *high)
        weights = weights * exposure_times[index]
        context.checkstate()

        # The longest exposure anchors the brightness scale, so there is nothing to fit it onto.
        if index > 0:
            if equalization_params is None:
                assert img_y is not None and valid_y is not None
                cprint("Fitting the brightness onto the previous stack...", end=" ", flush=True)
                params = equalization.fit(img_x, img_y, img_theta, valid_x & valid_y & ~moon_mask, center)
                print("Done.")
            else:
                params = equalization_params[index - 1]
            img_x = equalization.apply(img_x, params, img_theta, img_damping)
            used_params.append(params)
            context.checkstate()

        hdr_img += channels.broadcast_over_channels(weights, img_x) * img_x
        sum_weights += weights
        context.emit_image(weighting.running_composite(hdr_img, sum_weights))
        cprint(f"Composited {filepath.name} ({index + 1}/{num_stacks}).", color="green")

        # The equalized stack carries the reference scale forward: it is what the next one is fitted onto.
        img_y, valid_y = img_x, valid_x

    uncovered = sum_weights == 0
    num_uncovered = int(np.count_nonzero(uncovered & ~moon_mask))
    if num_uncovered:
        raise ValueError(
            f"{num_uncovered} pixels fall outside the usable range of every stack: saturated in the longer "
            "exposures and below the noise floor in the shorter ones. Widen the gap between the weighting "
            "thresholds, or shoot an intermediate exposure.")
    # An uncovered pixel holds the moon in the short stacks and saturates the long ones. It lies inside
    # the moon of the merged image, because the reference frame comes from the shortest group, so the
    # merge replaces it. The longest exposure's value only keeps it finite and no darker than the moon.
    hdr_img[uncovered] = longest_over_moon[uncovered[moon_mask]]
    sum_weights[uncovered] = 1
    hdr_img /= channels.broadcast_over_channels(sum_weights, hdr_img)

    return hdr_img, fits.combine([fits.intersect(headers), geometry]), used_params
