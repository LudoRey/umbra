from collections.abc import Sequence
from pathlib import Path
from typing import cast

import astropy.io.fits
import numpy as np

from umbra.common import channels, context, coords, fits, imageio
from umbra.common.disk import binary_disk
from umbra.common.polar import angle_map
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
        For sun-registered stacks, how far past ``MOON-R`` the moon masks extend. The shortest stack is
        kept inside its own, the longer ones are rejected inside theirs and the shortest's. None for
        moon-registered stacks.
    equalization_params : sequence of EqualizationParams or None
        For each stack after the first, the parameters that put it on the brightness of the previous one.
        None fits them with :func:`umbra.hdr.equalization.fit`.

    Returns
    -------
    hdr_img : np.ndarray
        The composite, on the brightness scale of the shortest exposure, clipped to [0, 1]. Wherever the
        shortest stack is used alone, the composite is that stack, up to the angular factor of its fit.
    header : astropy.io.fits.Header
        The header common to the stacks, with the moon geometry of the shortest. For sun-registered
        stacks, that is the moon of the reference image, the one the composite shows.
    equalization_params : list of EqualizationParams
        The parameters used for each stack after the first.
    """
    shape = fits.extract_shape(headers[0])
    geometry = io.read_moon_geometry(headers[-1], filepaths[-1])
    total_exposures = io.read_total_exposures(headers, filepaths)

    center = np.array([geometry["MOON-X"], geometry["MOON-Y"]])
    img_theta = angle_map(center[0], center[1], shape=shape[:2])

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

        current_mean = float(img_x.mean())
        if current_mean >= previous_mean:
            raise ValueError(
                f"{filepath.name} (mean {current_mean:.5f}) is not fainter than {filepaths[index-1].name} "
                f"(mean {previous_mean:.5f}): the stacks are not sorted by decreasing exposure. Group by a "
                "keyword whose sort order matches irradiance, such as the exposure time.")
        previous_mean = current_mean

        low = -np.inf if index == 0 else low_threshold
        high = np.inf if index == num_stacks - 1 else high_threshold
        valid_x = weighting.in_range(img_x, low, high)
        if moon_mask_margin is not None:
            assert shortest_moon_mask is not None
            # Only the shortest stack shows the reference image's moon.
            if index == num_stacks - 1:
                valid_x |= shortest_moon_mask
            else:
                valid_x &= ~moon_mask(headers[index], moon_mask_margin, shape) & ~shortest_moon_mask
        weights = weighting.feathered_weights(valid_x, mask_feathering) * total_exposures[index]
        context.checkstate()

        if index > 0:
            if equalization_params is None:
                assert img_y is not None and valid_y is not None
                cprint("Fitting the brightness onto the previous stack...", end=" ", flush=True)
                params = equalization.fit(img_x, img_y, img_theta, valid_x & valid_y, center)
                print("Done.")
            else:
                params = equalization_params[index - 1]
            img_x = equalization.apply(img_x, params, img_theta)
            used_params.append(params)
            context.checkstate()

        hdr_img += channels.broadcast_over_channels(weights, img_x) * img_x
        sum_weights += weights
        context.emit_image(weighting.running_composite(hdr_img, sum_weights))
        cprint(f"Composited {filepath.name} ({index + 1}/{num_stacks}).", color="green")
        img_y, valid_y = img_x, valid_x

    num_zero_weight = int(np.count_nonzero(sum_weights == 0))
    if num_zero_weight:
        raise ValueError(
            f"{num_zero_weight} pixels have zero weight in every stack: saturated in the longer "
            "exposures and below the noise floor in the shorter ones. Widen the gap between the weighting "
            "thresholds.")
    hdr_img /= channels.broadcast_over_channels(sum_weights, hdr_img)
    # Every stack was fitted onto the longest exposure; inverting the shortest stack's scale brings them onto its own.
    shortest = used_params[-1]
    hdr_img = equalization.apply(
        hdr_img, equalization.EqualizationParams(1 / shortest.scale, shortest.pedestal, None), img_theta)
    np.clip(hdr_img, 0, 1, out=hdr_img)

    return hdr_img, fits.combine([fits.intersect(headers), geometry]), used_params


def moon_mask(header: astropy.io.fits.Header, moon_mask_margin: float, shape: tuple[int, ...]) -> np.ndarray:
    """The moon of a sun-registered stack's group reference, ``moon_mask_margin`` wider."""
    center = np.array([header["MOON-X"], header["MOON-Y"]])
    return binary_disk(center, cast(float, header["MOON-R"]) + moon_mask_margin, coords.Region.from_shape(shape))
