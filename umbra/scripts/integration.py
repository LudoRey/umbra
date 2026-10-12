from collections.abc import Sequence

import numpy as np

from umbra.common import context, fits, imageio
from umbra.common.terminal import cprint
from umbra import integration
from umbra.integration import io


# @trackers.track_info
def main(
    # IO
    moon_registered_dir: str,
    sun_registered_dir: str,
    moon_stacks_dir: str,
    sun_stacks_dir: str,
    group_keywords: Sequence[str],
    # Outlier rejection
    outlier_threshold: float | None,
    # Moon rejection
    moon_mask_margin: float,
    mask_feathering: float,
    # Output
    output_format: imageio.Format = "float32",
) -> None:
    """
    Stack each group of the moon-registered images, then each group of the sun-registered images.

    The moon drifts in the sun-registered images, so each of their stacks keeps the moon of a single
    frame, its group reference, and rejects it from the others.
    """
    moon_groups, moon_headers = imageio.list_groups(moon_registered_dir, group_keywords)
    sun_groups, sun_headers = imageio.list_groups(sun_registered_dir, group_keywords)

    for group_values, filepaths in moon_groups.items():
        group_name = fits.format_group_name(group_values, group_keywords)
        from_group = f" from group {group_name}" if group_name else ""
        cprint(f"Stacking {len(filepaths)} moon-registered images{from_group}:", style="bold", color="cyan")
        img, header, _ = integration.integrate(filepaths, outlier_threshold)
        geometry = fits.aggregate([moon_headers[p] for p in filepaths], {"MOON-X": np.mean, "MOON-Y": np.mean, "MOON-R": np.mean})
        imageio.write(io.stack_filepath(moon_stacks_dir, group_name), img, fits.combine([header, geometry]), format=output_format)
        cprint(f"Moon-registered images{from_group} stacked successfully.", color="green")
        context.checkstate()

    ref_header = sun_headers[io.reference_filepath(list(sun_headers.values()), sun_registered_dir)]
    for group_values, filepaths in sun_groups.items():
        group_name = fits.format_group_name(group_values, group_keywords)
        from_group = f" from group {group_name}" if group_name else ""
        cprint(f"Stacking {len(filepaths)} sun-registered images{from_group}:", style="bold", color="cyan")
        group_headers = [sun_headers[p] for p in filepaths]
        group_ref_index = integration.rejection.group_reference_index(group_headers, ref_header)
        reject_moon = lambda stack, headers, region: integration.rejection.moon_rejection(
            stack, headers, group_ref_index, moon_mask_margin, mask_feathering, region)
        img, header, _ = integration.integrate(filepaths, outlier_threshold, reject_moon)
        geometry = fits.select(group_headers[group_ref_index], ("MOON-X", "MOON-Y", "MOON-R"))
        imageio.write(io.stack_filepath(sun_stacks_dir, group_name), img, fits.combine([header, geometry]), format=output_format)
        cprint(f"Sun-registered images{from_group} stacked successfully.", color="green")
        context.checkstate()

    cprint("Stacking completed successfully.", style='bold', color='green')


if __name__ == "__main__":
    import sys
    import yaml
    from umbra.common.terminal import ColorTerminalStream
    sys.stdout = ColorTerminalStream()

    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    main(**config["integration"])
