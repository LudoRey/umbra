import math
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path

import numpy as np

from umbra.common import channels, fits, imageio
from umbra.common.terminal import cprint
from umbra.registration import moon

def select_reference(
    grouped_filepaths: dict[tuple[str, ...], list[Path]],
    filepath_to_header: dict[Path, fits.Header],
    group_keywords: Sequence[str],
) -> str:
    """Returns the middle image (by timestamp) from the darkest exposure group."""
    cprint("Selecting reference image:", style="bold", color="cyan")
    group_keyword_values, group_filepaths = next(iter(grouped_filepaths.items()))
    try:
        sorted_filepaths = sorted(group_filepaths, key=lambda p: fits.extract_timestamp(filepath_to_header[p]))
    except ValueError:
        sorted_filepaths = sorted(group_filepaths) # fallback to sorting by filename if no timestamps are found
    middle_filepath = sorted_filepaths[len(sorted_filepaths) // 2]
    group_identifier = format_group_identifier(group_keyword_values, group_keywords)
    print(f"Selected reference image: {middle_filepath.name}" + (f" ({group_identifier})" if group_identifier else ""))
    cprint(f"Reference image selected successfully.", color="green")
    return middle_filepath.name

def select_anchors(
    grouped_filepaths: dict[tuple[str, ...], list[Path]],
    filepath_to_header: dict[Path, fits.Header],
    group_keywords: Sequence[str],
) -> list[str]:
    """Selects two anchor images, far apart in time but well and similarly exposed.

    The best pair maximizes `time_apart * sqrt(ring_level) * sqrt(exposure_ratio) * unclipped_area`, where
    - `ring_level` is the brightness of the ring around the moon in the longer exposure: low if it is too short to saturate the ring.
    - `exposure_ratio` is that of the shorter exposure to the longer one: low if they differ.
    - `unclipped_area` is the fraction of the longer exposure below its ring level: low if it is too long, and saturated far from the moon.

    The square roots are because the first two measure light, and the signal-to-noise ratio follows the square root of the light collected.

    The ring is measured once per group, on the middle image. Images without one, such as contact shots, are skipped.
    """
    cprint("Selecting anchor images:", style="bold", color="cyan")
    timestamps = {p: fits.extract_timestamp(header) for p, header in filepath_to_header.items()}
    exposures = {p: fits.extract_exposure_time(header) for p, header in filepath_to_header.items()}

    print("Measuring the brightness of each exposure group...", end=" ", flush=True)
    ring_levels: dict[Path, float] = {}
    unclipped_areas: dict[Path, float] = {}
    for group_filepaths in grouped_filepaths.values():
        middle_filepath = sorted(group_filepaths, key=lambda p: timestamps[p])[len(group_filepaths) // 2]
        ring = measure_ring(middle_filepath)
        if ring is not None:
            ring_level, unclipped_area = ring
            ring_levels.update({p: ring_level for p in group_filepaths})
            unclipped_areas.update({p: unclipped_area for p in group_filepaths})
    print("Done.")

    def score(pair: tuple[Path, Path]) -> float:
        shorter, longer = sorted(pair, key=lambda p: exposures[p])
        time_apart = abs(timestamps[longer] - timestamps[shorter])
        ring_level = ring_levels[longer]
        exposure_ratio = exposures[shorter] / exposures[longer]
        unclipped_area = unclipped_areas[longer]
        return time_apart * math.sqrt(ring_level) * math.sqrt(exposure_ratio) * unclipped_area

    has_ring: dict[Path, bool] = {}
    for pair in sorted(combinations(ring_levels.keys(), 2), key=score, reverse=True):
        for filepath in pair:
            if filepath not in has_ring:
                has_ring[filepath] = measure_ring(filepath) is not None
        if all(has_ring[p] for p in pair):
            first, last = sorted(pair, key=lambda p: timestamps[p])
            print(f"Selected anchor images ({timestamps[last] - timestamps[first]:.0f} s apart):")
            for filepath in (first, last):
                group_keyword_values = next(values for values, group_filepaths in grouped_filepaths.items() if filepath in group_filepaths)
                group_identifier = format_group_identifier(group_keyword_values, group_keywords)
                print(f"- {filepath.name}" + (f" ({group_identifier})" if group_identifier else ""))
            cprint(f"Anchor images selected successfully.", color="green")
            return [first.name, last.name]
    raise RuntimeError("Automatic anchor selection failed: fewer than two images have a ring around the moon. Please select anchors manually.")

def format_group_identifier(group_keyword_values: tuple[str, ...], group_keywords: Sequence[str]) -> str:
    return ', '.join([f'{k}={v}' for k, v in zip(group_keywords, group_keyword_values)])

def measure_ring(filepath: Path) -> tuple[float, float] | None:
    """The level at which the corona closes a ring around the moon in the image at ``filepath``, and the fraction of the image below it; None without a ring."""
    img = channels.grayscale(imageio.read(filepath, verbose=False)[0])
    try:
        ring_level, _ = moon.find_ring(img)
    except moon.DetectionError:
        return None
    return ring_level, float(np.mean(img < ring_level))
