Umbra Source Code Documentation
==============

# Install

Make sure you have Python 3.7 or higher installed. Then, clone the repository and navigate to it:
```
git clone https://github.com/LudoRey/umbra.git
cd umbra
```

Create a virtual environment and activate it (optional, but recommended) :
```
python -m venv venv
.\venv\Scripts\activate # On Windows
source venv/bin/activate # On MacOS/Linux
```

Install Umbra and its dependencies:
```
pip install -e .
```

# Scripts

The main scripts are located in `umbra/scripts`. All parameters are defined in the configuration file `config.example.yaml`: you should copy this file to `config.yaml` and change the parameters as needed!

Some parameters are shared among different scripts, and are defined at the top of `config.yaml`:
- `raw_dir`, `fits_dir`, `moon_registered_dir`, `sun_registered_dir`, `moon_stacks_dir`, `sun_stacks_dir`, `hdr_dir`, `merged_dir` : Input/output directories for the scripts.
- `image_scale` : Resolution in arcseconds/pixel.
- `group_keywords` : List of FITS keywords corresponding to settings that vary across the exposures (typically, "EXPTIME" and optionally "ISOSPEED" or "GAIN" if the gain was changed). These keywords will automatically determine groups of images to be stacked together.


## Registration

The script `registration.py` simultaneously performs a moon-based and a sun-based registration of the input images located in `fits_dir`. The input images should be calibrated, debayered and converted to FITS format (16-bit unsigned integer or floating point preferably). The registration algorithm uses the following parameters:
- `ref_filename` : The <b>reference image</b> determines the position of the moon and sun in the registered images. Can be left to null for automatic selection, or set to the filename of one of the input images. It must belong to the shortest exposure group, the first in keyword order. Every registered image records its filename in `ALIGNREF`.
- `anchor_filenames` : The <b>anchor images</b> are the only images that will be aligned together directly through the sun registration algorithm. The other images will be aligned by first detecting the moon and then interpolating the relative position of the sun with respect to the moon. Can be left to null for automatic selection, or set to a list of filenames. At least two anchor images are required. They should be spread as far apart in time as possible and have the same camera settings: ideally, such that the inner solar corona is clipped.
- `clipped_factor` : In order to easily detect the moon's border, the bright pixels surrounding the moon are clipped first, if they are not already. This parameter determines <b>the number of clipped pixels</b>. Increase to make the moon's border more defined. Decrease to prevent noise amplification (which may interfere with the edge detection algorithm). The number of clipped pixels is computed as the area of an annulus around the moon, where the outer radius is given by the moon radius, multiplied by the clipped factor.
- `edge_factor` : The moon detection algorithm works by fitting a circle to the edge of the moon. This parameter determines <b>the number of detected edge pixels</b>, displayed in red and green. Increase if a large portion of the moon's border is not detected. Decrease if other parts of the image are incorrectly detected. The number of edge pixels is given by the circonference of the moon, multiplied by the edge factor. Some edge pixels are then discarded, due to non-maximum suppression.
- `sigma_highpass_tangential` : The sun registration algorithm works on filtered images that enhance the coronal details. This parameter defines <b>the standard deviation of the tangential high-pass filter</b>, given in degrees. A lower value emphasizes finer structures, while a higher value is more robust to noise.
- `max_iter` : Maximum number of iterations for the optimization loop. The loop will terminate early if the parameters of the alignment transform converge.


## Integration

The script `integration.py` stacks the registered images of `moon_registered_dir` and `sun_registered_dir` separately, one stack per group (see `group_keywords`), into `moon_stacks_dir` and `sun_stacks_dir`.

Every group is stacked twice from the same exposures: once from the sun-registered images and once from the moon-registered ones.

The threshold `outlier_threshold` is used by the sigma-clipping routine and is given in units of standard deviation.

When stacking the sun-registered images, the moon pixels are rejected to avoid "ghosting" artifacts. Each group keeps the moon of one frame, its <b>group reference</b>: the frame whose moon is closest to the reference image's. Every other frame rejects both its own moon and the group reference's, so the stack shows the group reference's moon and records its position. Each moon mask depends on two parameters :
- `moon_mask_margin` : extra amount of pixels added to the radius of the moon mask. Increasing this parameter will lead to fewer artifacts at the cost of worse SNR : it should be as close to 0 as possible.
- `mask_feathering` : width of the mask's edge in pixels. Increasing this parameter leads to a smoother transition at the cost of worse SNR.

## HDR composition

The script `hdr.py` composes the stacks of each alignment into one high-dynamic-range image, written to `hdr_dir`: `hdr_moon.fits` from `moon_stacks_dir` and `hdr_sun.fits` from `sun_stacks_dir`. It expects one stack per group, so the same `group_keywords` must be used as during integration.

A sensor only records brightness faithfully over part of its range: values approaching the white point are already compressed, and values approaching the black point are noise-dominated, so both ends have to be rejected. So is the moon in the longer sun-registered stacks.
- `low_threshold`, `high_threshold` : pixels above `high_threshold` or below `low_threshold` are rejected, except that the longest exposure keeps the dark ones and the shortest the bright ones. Decrease `low_threshold` or increase `high_threshold` if brightness equalization fails due to insufficient overlap. Decrease `high_threshold` if saturated pixels leak through.
- `mask_feathering` : a stack's weight rises from zero at the edge of its valid mask to full strength `mask_feathering` pixels inside it. This avoids seams where the composite switches exposures.
- `moon_mask_margin` : how far past `MOON-R` the moon mask of each sun-registered stack extends, in pixels. It must be large enough for the mask to cover the moon completely; for stacks, it must be at least the `moon_mask_margin` used during integration.

Each sun-registered stack's moon mask covers the moon of its group reference. The shortest stack keeps the pixels inside its moon mask, whatever their level, and the longer ones reject them too, so every pixel near the moon has a weight and the longer stacks fade in from that one edge. The shortest stack's group reference is the reference image, so `hdr_sun.fits` holds the moon of the reference image and records its geometry.

The stacks are put on a common brightness scale before they are averaged. Each sun-registered stack is fitted onto the next longer exposure, on the pixels both recorded within their usable range. The fit first finds one scale and one black pedestal for the whole frame, then a factor varying with the angle around the moon, so it absorbs not only the exposure ratio but the illumination variations over the course of totality. The moon-registered stacks come from the same frames, so they reuse the scale and pedestal of the sun-registered fit. Both images are on the brightness scale of the shortest stack, clipped to [0, 1].

## Merge

The script `merge.py` merges the two HDR images of `hdr_dir` into `merged.fits`, written to `merged_dir`. It takes the moon-registered image inside the moon's disk and the sun-registered one outside it, with a transition annulus straddling the limb where the darker of the two is kept. The limb is at the largest `MOON-R` of the moon-registered stacks: every detection falls short of the real limb, since scattered light shrinks the moon in the long exposures and the short ones are clipped.
- `moon_mask_margin` : how far past that `MOON-R` the limb is taken to be, in pixels. It must be large enough for the moon's disk to cover the moon completely.
- `mask_feathering` : half-width of that annulus in pixels, i.e. how far the transition reaches on each side of the limb. It only needs to cover the fact that the limb is not a perfectly sharp disk (blur, lunar relief, residual registration error), so a few pixels is enough : a large value blurs lunar detail outwards and the inner corona inwards.
