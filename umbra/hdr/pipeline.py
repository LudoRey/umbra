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


def compose(
    filepaths: Sequence[Path],
    headers: Sequence[astropy.io.fits.Header],
    low_threshold: float,
    high_threshold: float,
    mask_feathering: float,
    moon_mask_margin: float | None,
    equalization_params: Sequence[equalization.EqualizationParams] | None = None,
) -> tuple[np.ndarray, astropy.io.fits.Header, list[equalization.EqualizationParams]]:
    """
    Combine per-exposure stacks of one alignment into a single HDR image.

    Each stack sees only part of the corona: the longest exposure saturates over the inner
    corona, the shortest drowns the outer corona in noise. Walking from the longest exposure
    to the shortest, every stack is put on the brightness scale of the one before it and added
    to a weighted average, so that each pixel is drawn from the exposures that recorded it
    within their usable range. A stack's weight fades in over ``mask_feathering`` pixels from the
    edge of that range, so that no seam shows where the composite switches exposures.

    Parameters
    ----------
    filepaths : sequence of paths
        The stacks, longest exposure first.
    headers : sequence of headers
        The header of each stack.
    low_threshold, high_threshold : float
        The range a pixel must lie in to be used, in pixel values. The longest exposure keeps the
        pixels below it and the shortest those above it, since no other stack measures them.
    mask_feathering : float
        How far a stack's weight takes to reach full strength from the edge of its valid mask.
    moon_mask_margin : float or None
        For sun-registered stacks, how far past its ``MOON-R`` each stack's moon mask extends. The
        shortest stack is used inside its own, and the longer ones neither inside theirs nor inside the
        shortest's. None for moon-registered stacks, whose moon is the one to keep.
    equalization_params : sequence of EqualizationParams or None
        For each stack after the first, the parameters that put it on the brightness of the previous one.
        None fits them with :func:`umbra.hdr.equalization.fit`.

    Returns
    -------
    hdr_img : np.ndarray
        The composite, on the brightness scale of the longest exposure.
    header : astropy.io.fits.Header
        The header common to the stacks, with the moon geometry of the shortest. For sun-registered
        stacks, that is the moon of the reference image, the one the composite shows.
    equalization_params : list of EqualizationParams
        The parameters used for each stack after the first.
    """
    shape = fits.extract_shape(headers[0])
    geometry = io.read_moon_geometry(headers[-1], filepaths[-1])
    exposure_times = io.read_exposure_times(headers, filepaths)

    center = np.array([geometry["MOON-X"], geometry["MOON-Y"]])
    moon_radius = cast(float, geometry["MOON-R"])
    img_theta = angle_map(center[0], center[1], shape=shape[:2])
    # The angular variation fades to zero from the limb inwards, to avoid a discontinuity at the center.
    img_damping = np.clip(radius_map(center[0], center[1], shape=shape[:2]) / moon_radius, 0, 1)
    cprint(f"Only pixels between {low_threshold:.5f} and {high_threshold:.5f} will be kept.")

    num_stacks = len(filepaths)
    hdr_img = np.zeros(shape, dtype=np.float32)
    sum_weights = np.zeros(shape[:2], dtype=np.float32)
    previous_mean = np.inf
    img_y, valid_y = None, None
    shortest_moon_mask = None if moon_mask_margin is None else moon_mask(headers[-1], moon_mask_margin, shape)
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

        # Each end of the ladder keeps the pixels no other stack measures: the longest exposure its
        # dark ones, the shortest its bright ones. The fit still rejects them, since the neighbouring
        # stack, darker or brighter still, does not keep them.
        low = -np.inf if index == 0 else low_threshold
        high = np.inf if index == num_stacks - 1 else high_threshold
        valid_x = weighting.in_range(img_x, low, high)
        if moon_mask_margin is not None:
            assert shortest_moon_mask is not None
            # The shortest exposure keeps its moon, the reference image's, so that some stack covers every
            # pixel near the moon. The longer ones each show the moon of their group reference, which they
            # leave out, and leave it the whole of its moon: where the moon moved between the two, they
            # hold corona there, which would mix with its moon. Their weights then fade in from its moon's
            # edge, over a stack that stays valid on both sides.
            if index == num_stacks - 1:
                valid_x |= shortest_moon_mask
            else:
                valid_x &= ~moon_mask(headers[index], moon_mask_margin, shape) & ~shortest_moon_mask
        weights = weighting.feathered_weights(valid_x, mask_feathering) * exposure_times[index]
        context.checkstate()

        # The longest exposure anchors the brightness scale, so there is nothing to fit it onto.
        if index > 0:
            if equalization_params is None:
                assert img_y is not None and valid_y is not None
                cprint("Fitting the brightness onto the previous stack...", end=" ", flush=True)
                params = equalization.fit(img_x, img_y, img_theta, valid_x & valid_y, center)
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

    num_zero_weight = int(np.count_nonzero(sum_weights == 0))
    if num_zero_weight:
        raise ValueError(
            f"{num_zero_weight} pixels have zero weight in every stack: saturated in the longer "
            "exposures and below the noise floor in the shorter ones. Widen the gap between the weighting "
            "thresholds.")
    hdr_img /= channels.broadcast_over_channels(sum_weights, hdr_img)

    return hdr_img, fits.combine([fits.intersect(headers), geometry]), used_params


def moon_mask(header: astropy.io.fits.Header, moon_mask_margin: float, shape: tuple[int, ...]) -> np.ndarray:
    """
    The pixels a sun-registered stack holds no corona at: the moon of its group reference, ``moon_mask_margin`` wider.
    """
    center = np.array([header["MOON-X"], header["MOON-Y"]])
    return binary_disk(center, cast(float, header["MOON-R"]) + moon_mask_margin, coords.Region.from_shape(shape))
