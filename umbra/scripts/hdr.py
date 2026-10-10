import dataclasses
from collections.abc import Sequence
from pathlib import Path

from umbra.common import context, imageio
from umbra.common.terminal import cprint
from umbra.hdr import io, pipeline


def main(
    # IO
    moon_stacks_dir: str,
    sun_stacks_dir: str,
    hdr_dir: str,
    group_keywords: Sequence[str],
    # Weighting
    low_threshold: float,
    high_threshold: float,
    mask_feathering: float,
    moon_mask_margin: float,
    # Output
    output_format: imageio.Format = "float32",
) -> None:
    """
    Compose the stacks of each alignment into one HDR image per alignment.

    The brightness fit runs on the sun-registered stacks, where the corona is sharp. The
    moon-registered stacks come from the same frames, so they reuse its global fits, and both
    images end up on the same scale.

    The two thresholds are fractions of the range between the black and white points
    (:func:`umbra.hdr.io.measure_black_and_white_points`) of the moon-registered stacks. The mask feathering
    and the moon mask margin are in pixels.
    """
    moon_filepaths, moon_headers = io.list_stacks(moon_stacks_dir, group_keywords)
    sun_filepaths, sun_headers = io.list_stacks(sun_stacks_dir, group_keywords)

    cprint("Measuring the black and white points:", style="bold", color="cyan")
    black_point, white_point = io.measure_black_and_white_points(moon_filepaths)
    dynamic_range = white_point - black_point
    low_threshold = black_point + low_threshold * dynamic_range
    high_threshold = black_point + high_threshold * dynamic_range
    cprint(f"Detected a black point at {black_point:.5f} and a white point at {white_point:.5f}.")
    cprint(f"Only pixels between {low_threshold:.5f} and {high_threshold:.5f} will be kept.")

    cprint("Composing the sun-registered stacks:", style="bold", color="cyan")
    sun_img, sun_header, sun_params = pipeline.compose(
        sun_filepaths, sun_headers, low_threshold, high_threshold, mask_feathering, moon_mask_margin)
    cprint("Sun-registered stacks composed.", color="green")
    context.checkstate()
    cprint("Composing the moon-registered stacks:", style="bold", color="cyan")
    # The moon-registered stacks keep the global fits only, without the angular variation.
    moon_params = [dataclasses.replace(params, variation_coeffs=None) for params in sun_params]
    moon_img, moon_header, _ = pipeline.compose(
        moon_filepaths, moon_headers, low_threshold, high_threshold, mask_feathering, None,
        equalization_params=moon_params)
    cprint("Moon-registered stacks composed.", color="green")
    context.checkstate()

    # Fitting onto the longest exposure's scale pushes the inner corona well past 1, so the
    # composites are rescaled to [0,1], by the same divisor to keep them on the same scale.
    divisor = max(float(sun_img.max()), float(moon_img.max()))
    sun_img /= divisor
    moon_img /= divisor
    imageio.write(Path(hdr_dir) / io.HDR_SUN_FILENAME, sun_img, sun_header, format=output_format)
    imageio.write(Path(hdr_dir) / io.HDR_MOON_FILENAME, moon_img, moon_header, format=output_format)
    context.emit_image(moon_img)
    cprint("HDR composition completed successfully.", style="bold", color="green")


if __name__ == "__main__":
    import sys
    import yaml
    from umbra.common.terminal import ColorTerminalStream
    sys.stdout = ColorTerminalStream()

    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    main(**config["hdr"])
