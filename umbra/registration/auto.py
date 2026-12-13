from collections.abc import Iterable, Sequence
from pathlib import Path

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
    group_identifier = ', '.join([f'{k}={v}' for k, v in zip(group_keywords, group_keyword_values)])
    if group_identifier:
        cprint(f"Selected group: {group_identifier}")
    try:
        sorted_filepaths = sorted(group_filepaths, key=lambda p: fits.extract_timestamp(filepath_to_header[p]))
    except ValueError:
        sorted_filepaths = sorted(group_filepaths) # fallback to sorting by filename if no timestamps are found
    middle_filepath = sorted_filepaths[len(sorted_filepaths) // 2]
    reference_filename = middle_filepath.name
    print(f"Selected reference image: {reference_filename}")
    cprint(f"Reference image selected successfully.", color="green")
    return reference_filename

def select_anchors(
    grouped_filepaths: dict[tuple[str, ...], list[Path]],
    filepath_to_header: dict[Path, fits.Header],
    group_keywords: Sequence[str],
    bright_relative_threshold: float = 0.8
) -> list[str]:
    """Selects two anchor images: the first and last images (by timestamp) whose corona closes a ring around the moon (see :func:`moon.find_ring`), from the shortest exposure group where that ring is bright.
    - The ring is bright if it closes at `bright_relative_threshold` of the image's maximum or above: the inner corona is saturated, which gives the sun registration the most signal, and the shortest such group keeps that signal closest to the sun.
    - If no group has a bright ring, the longest exposure group is used.
    - Images without a ring, such as contact shots at either end of a group, are skipped, and so are groups with fewer than two images with a ring.
    """
    cprint("Selecting anchor images:", style="bold", color="cyan")
    groups = [
        (group_keyword_values, sorted(group_filepaths, key=lambda p: fits.extract_timestamp(filepath_to_header[p])))
        for group_keyword_values, group_filepaths in grouped_filepaths.items()
    ]
    selected = find_anchor_group(groups, bright_relative_threshold)
    if selected is None:
        cprint(f"No group has a ring at {bright_relative_threshold} of its maximum: using the longest exposure group.", color="yellow")
        selected = find_anchor_group(reversed(groups), 0)
    if selected is None:
        raise RuntimeError("Automatic anchor selection failed: no group has two distinct images whose corona closes a ring around the moon. Please select anchors manually.")
    group_keyword_values, anchor_filepaths = selected
    group_identifier = ', '.join([f'{k}={v}' for k, v in zip(group_keywords, group_keyword_values)])
    if group_identifier:
        cprint(f"Selected group: {group_identifier}")
    anchor_filenames = [p.name for p in anchor_filepaths]
    print(f"Selected anchor images:")
    print("\n".join(f"- {p}" for p in anchor_filenames))
    cprint(f"Anchor images selected successfully.", color="green")
    return anchor_filenames

def find_anchor_group(
    groups: Iterable[tuple[tuple[str, ...], list[Path]]],
    min_relative_level: float,
) -> tuple[tuple[str, ...], list[Path]] | None:
    """The first of ``groups`` where :func:`find_end_frames_with_ring` finds them at ``min_relative_level``, with those frames; None if there is none."""
    for group_keyword_values, sorted_filepaths in groups:
        anchor_filepaths = find_end_frames_with_ring(sorted_filepaths, min_relative_level)
        if anchor_filepaths is not None:
            return group_keyword_values, anchor_filepaths
    return None

def find_end_frames_with_ring(filepaths: list[Path], min_relative_level: float) -> list[Path] | None:
    """
    The first and last of the time-sorted ``filepaths`` whose corona closes a ring around the moon, if they are two
    distinct images and the first ring closes at ``min_relative_level`` of its image's maximum or above; None otherwise.
    The last image is only searched for once the first qualifies.
    """
    if len(filepaths) < 2:
        return None
    for i, first in enumerate(filepaths):
        relative_level = measure_relative_ring_level(first)
        if relative_level is not None:
            break
    else:
        return None
    if relative_level < min_relative_level:
        return None
    for last in reversed(filepaths[i + 1:]):
        if measure_relative_ring_level(last) is not None:
            return [first, last]
    return None

def measure_relative_ring_level(filepath: Path) -> float | None:
    """The level at which the corona of the image at ``filepath`` closes a ring around the moon, over the image's maximum; None without a ring."""
    img = channels.grayscale(imageio.read(filepath, verbose=False)[0])
    try:
        ring_level, _ = moon.find_ring(img)
    except moon.DetectionError:
        return None
    return ring_level / float(img.max())
