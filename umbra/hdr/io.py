"""Metadata read from the per-exposure stacks that feed the composition."""
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import astropy.io.fits
import numpy as np

from umbra.common import coords, fits, imageio
from umbra.common.disk import binary_disk
from umbra.common.terminal import cprint


# Read in order; the first keyword a stack carries wins.
EXPOSURE_KEYWORDS = ("EXPTIME", "EXPOSURE")

MOON_KEYWORDS = ("MOON-X", "MOON-Y", "MOON-R")

HDR_MOON_FILENAME = "hdr_moon.fits"
HDR_SUN_FILENAME = "hdr_sun.fits"


def list_stacks(stacks_dir: str, group_keywords: Sequence[str]) -> tuple[list[Path], list[astropy.io.fits.Header]]:
    """The stacks of ``stacks_dir``, longest exposure first, with their headers."""
    filepath_to_header = {p: imageio.read_header(p) for p in imageio.list_files(stacks_dir, extensions=imageio.extensions.FITS)}
    grouped_filepaths = fits.group_filepaths(filepath_to_header, group_keywords)
    # Groups come in ascending keyword order; compositing runs the other way, from the longest
    # exposure down. That the keyword order really is exposure order is checked as each stack is read.
    filepaths = single_filepaths(grouped_filepaths, group_keywords, stacks_dir)[::-1]
    if len(filepaths) < 2:
        raise ValueError(
            f"HDR composition needs at least two stacks, found {len(filepaths)} in {stacks_dir}. "
            "Group the images by an exposure keyword during integration to produce one stack per exposure.")
    return filepaths, [filepath_to_header[p] for p in filepaths]


def single_filepaths(
    grouped_filepaths: dict[tuple[str, ...], list[Path]],
    group_keywords: Sequence[str],
    stacks_dir: str,
) -> list[Path]:
    """
    The one stack of each group, in the order :func:`fits.group_filepaths` returned them.

    Integration writes exactly one stack per group, so a group holding anything else means stale
    files are sitting next to the real ones.
    """
    filepaths = []
    for group_values, group_filepaths in grouped_filepaths.items():
        if len(group_filepaths) != 1:
            group_name = fits.format_group_name(group_values, group_keywords)
            raise ValueError(
                f"Expected one stack per group in {stacks_dir}, found {len(group_filepaths)} for group "
                f"{group_name or '(ungrouped)'}: {', '.join(p.name for p in group_filepaths)}.")
        filepaths.append(group_filepaths[0])
    return filepaths


def measure_black_and_white_points(filepaths: Sequence[Path], moon_interior_factor: float = 0.5) -> tuple[float, float]:
    """
    The two levels the stacks span, read off the ends of ``filepaths``, longest exposure first.

    Only the values in between mean anything: the white point is where the imaging system clips,
    the black point is where the images sit when they hold no signal. The white point is the
    maximum of the longest exposure, which clips over the inner corona. The black point is the
    median inside the moon's disk of the shortest exposure, the one place that holds nothing to
    record: no corona by construction, and no earthshine at that exposure. The frame at large
    would not do, since registration pads it with zeros, and neither would a minimum, which lands
    on the deepest noise excursion or on a dead pixel.

    The disk is shrunk by ``moon_interior_factor`` to keep out the limb, where scattered light and
    any residual registration error sit.
    """
    white_point = float(imageio.read(filepaths[0])[0].max())

    img, header = imageio.read(filepaths[-1])
    center = np.array([header["MOON-X"], header["MOON-Y"]])
    radius = moon_interior_factor * cast(float, header["MOON-R"])
    interior = binary_disk(center, radius, coords.Region.from_shape(img.shape))
    black_point = float(np.median(img[interior]))
    return black_point, white_point


def read_exposure_times(headers: Sequence[astropy.io.fits.Header], filepaths: Sequence[Path]) -> list[float]:
    """
    Read the exposure time of each stack, falling back to equal times when any stack lacks one.

    Exposure time alone, not the exposure-gain product: raising the gain amplifies signal and
    noise together and buys no photons.
    """
    exposure_times = []
    for header, filepath in zip(headers, filepaths):
        value = next((header[keyword] for keyword in EXPOSURE_KEYWORDS if keyword in header), None)
        if value is None:
            cprint(f"{filepath.name} records no exposure time ({' or '.join(EXPOSURE_KEYWORDS)}): "
                   "weighting every stack equally instead.", color="yellow")
            return [1.0] * len(headers)
        exposure_times.append(float(cast(float, value)))
    return exposure_times


def read_moon_geometry(headers: Sequence[astropy.io.fits.Header], stacks_dir: Path | str) -> astropy.io.fits.Header:
    """
    The moon's mean position and largest radius across the stacks.

    In the moon-registered stacks the moon sits at the reference position. In the sun-registered
    stacks each position is already a mean over a group, and the result is the mean over the capture.
    The radius is the largest because every detection falls short of the real limb: scattered light
    shrinks the moon in the long exposures, and the short ones are clipped.
    """
    geometry = fits.aggregate(headers, {"MOON-X": np.mean, "MOON-Y": np.mean, "MOON-R": np.max})
    missing = [keyword for keyword in MOON_KEYWORDS if keyword not in geometry]
    if missing:
        raise ValueError(f"The stacks in {stacks_dir} carry no moon geometry ({', '.join(missing)}); "
                         "they were not produced by the integration step.")
    return geometry
