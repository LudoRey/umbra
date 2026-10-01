from pathlib import Path
from typing import cast

import numpy as np

from umbra import merge
from umbra.common import context, fits, imageio
from umbra.common.terminal import cprint
from umbra.hdr import io


def main(
    # IO
    hdr_dir: str,
    merged_dir: str,
    # Merge
    moon_mask_margin: float,
    mask_feathering: float,
    # Output
    output_format: imageio.Format = "float32",
) -> None:
    """Merge the two HDR images from hdr.py: the moon from the moon-registered one, the corona from the sun-registered one."""
    sun_img, sun_header = imageio.read(Path(hdr_dir) / io.HDR_SUN_FILENAME)
    moon_img, moon_header = imageio.read(Path(hdr_dir) / io.HDR_MOON_FILENAME)

    cprint("Merging the moon and sun images...", color="cyan", flush=True)
    center = np.array([moon_header["MOON-X"], moon_header["MOON-Y"]])
    radius = cast(float, moon_header["MOON-R"])
    merged_img = merge.merge(sun_img, moon_img, center, radius, moon_mask_margin, mask_feathering)
    cprint("Moon and sun images merged.", color="green")
    context.emit_image(merged_img)

    # The moon-registered header comes last, so the merged image records its moon position.
    output_header = fits.combine([sun_header, moon_header])
    imageio.write(Path(merged_dir) / "merged.fits", merged_img, output_header, format=output_format)
    cprint("Merge completed successfully.", style="bold", color="green")


if __name__ == "__main__":
    import sys
    import yaml
    from umbra.common.terminal import ColorTerminalStream
    sys.stdout = ColorTerminalStream()

    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    main(**config["merge"])
