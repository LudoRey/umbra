import numpy as np
import cv2
import skimage as sk
from scipy import ndimage

from umbra.common import channels, context, coords, disk, filters, transform
from umbra.common.terminal import cprint
from umbra.registration import moon, objective, optim


def preprocess(
    img: np.ndarray,
    moon_detection: moon.Detection,
    num_clipped_pixels: int,
    sigma_high_pass_tangential: float,
) -> tuple[np.ndarray, tuple[float, float]]:
    '''
    Returns both the image and the center of mass (later used as rotation center)
    '''
    img = channels.grayscale(img)
    img, mask = hide_moon(img, moon_detection, num_clipped_pixels)
    mass_center = compute_mass_center(mask)
    img = apply_bandpass_filter(img, mass_center, sigma_high_pass_tangential)
    return img, mass_center

def hidden_radius(moon_detection: moon.Detection, margin: float = 1.05) -> float:
    '''Radius of the disk :func:`hide_moon` paints over the moon: ``margin`` times its radius.'''
    return margin * moon_detection.radius

def band_brightness(img: np.ndarray, center: np.ndarray, radius: float) -> np.ndarray:
    '''The pixels on the circle of ``radius`` around ``center``, in angular order, one per pixel of circumference.'''
    theta = np.linspace(0, 2 * np.pi, int(np.ceil(2 * np.pi * radius)), endpoint=False)
    rows = np.rint(center[1] + radius * np.sin(theta)).astype(int)
    cols = np.rint(center[0] + radius * np.cos(theta)).astype(int)
    if rows.min() < 0 or cols.min() < 0 or rows.max() >= img.shape[0] or cols.max() >= img.shape[1]:
        raise ValueError(f"The moon is too close to the frame's edge: the circle of {radius:.0f} px around it leaves the frame.")
    return img[rows, cols]

def required_clipped_pixels(img: np.ndarray, moon_detection: moon.Detection, median_size: int = 5) -> int:
    '''
    Number of ``img``'s brightest pixels to clip for them to surround the disk :func:`hide_moon` paints.

    That is the number at or above the darkest pixel of the circle just outside the disk. A median
    along the circle keeps an isolated dead pixel from setting it.
    '''
    img = channels.grayscale(img)
    band = band_brightness(img, moon_detection.center, hidden_radius(moon_detection))
    level = ndimage.median_filter(band, size=median_size, mode="wrap").min()
    return int(np.count_nonzero(img >= level))

def hide_moon(
    img: np.ndarray,
    moon_detection: moon.Detection,
    num_clipped_pixels: int,
) -> tuple[np.ndarray, np.ndarray]:
    '''
    Clip the ``num_clipped_pixels`` brightest pixels of ``img``, rescaled to 1, and fill the disk of :func:`hidden_radius` with the clip value.

    The same number of pixels clips the same isophote of the corona, a region fixed to the sun, in both
    anchors of a pair, whatever their exposures. With both disks inside it, which the larger
    :func:`required_clipped_pixels` of the two ensures, the moon's motion between them cannot bias
    the alignment.
    '''
    img, _ = moon.clip_brightest_pixels(img, num_clipped_pixels)
    moon_mask = disk.binary_disk(moon_detection.center, hidden_radius(moon_detection), coords.Region.from_shape(img.shape))
    mask = (img >= 1) | moon_mask
    img[mask] = 1
    return img, mask

def compute_mass_center(mask: np.ndarray) -> tuple[float, float]:
    moments = cv2.moments(mask.astype(np.int32), binaryImage=True)
    return (float(moments["m10"] / moments["m00"]), float(moments["m01"] / moments["m00"]))

def apply_bandpass_filter(
    img: np.ndarray,
    center: tuple[float, float],
    sigma_high_pass_tangential: float = 10,
    sigma_low_pass: float = 3,
) -> np.ndarray:
    # Tangential high-pass filter
    img = img - filters.tangential_filter(img, center, sigma=sigma_high_pass_tangential)
    # Low-pass filter to match the bilinear interpolation smoothing that happens during registration
    img = filters.gaussian_filter(img, sigma=sigma_low_pass)
    # Normalize to [-1,1]
    img /= np.max(np.abs(img))
    return img

def compute_transform(
    ref_img: np.ndarray,
    ref_moon_detection: moon.Detection,
    img: np.ndarray,
    moon_detection: moon.Detection,
    sigma_high_pass_tangential: float,
    max_iter: int,
) -> sk.transform.EuclideanTransform:
    '''
    Returns the parameters of the estimated transform "ref_img -> img".
    Both frames are :func:`preprocess`-ed, clipped at the larger of their :func:`required_clipped_pixels`.
    This transform is parametrized as a rigid transform, where the center of rotation is the center of mass
    of the region hidden in ``ref_img``.
    '''
    cprint("Sun preprocessing:", style='bold')
    num_clipped_pixels = max(required_clipped_pixels(ref_img, ref_moon_detection), required_clipped_pixels(img, moon_detection))
    cprint(f"Clipping {num_clipped_pixels} pixels to hide the moon.")
    print("Hiding the moons and applying bandpass filters...", end=" ", flush=True)
    ref_img, ref_mass_center = preprocess(ref_img, ref_moon_detection, num_clipped_pixels, sigma_high_pass_tangential)
    img, _ = preprocess(img, moon_detection, num_clipped_pixels, sigma_high_pass_tangential)
    print("Done.")

    # Display the two images
    context.checkstate()
    context.emit_image(red_cyan_blend(ref_img, img))

    # Initialize transform parameters
    cprint("Initializing transform:", style='bold')
    print("Computing correlation peak...", end=" ", flush=True)
    tx, ty = objective.correlation_peak(img, ref_img) # translation ref_img -> img
    theta = 0.0
    print(f"({tx}, {ty})")
    print(f"Using center of mass as center of rotation: ({ref_mass_center[0]:.2f}, {ref_mass_center[1]:.2f})")
    
    # Optimize transform parameters
    cprint("Optimizing transform:", style='bold')
    obj = objective.RigidRegistrationObjective(ref_img, img, ref_mass_center, theta_factor=180/np.pi)
    delta_max = 1
    delta_min = np.array([1e-4, 1e-3, 1e-3]) # want more precision on the angle

    def optim_callback(iteration: int, x: np.ndarray, delta: np.ndarray | None, f: float) -> None:
        context.checkstate()
        # GUI callback
        theta, tx, ty = obj.convert_x_to_params(x)
        tform = transform.centered_rigid_transform(center=ref_mass_center, rotation=theta, translation=(tx,ty))
        context.emit_image(red_cyan_blend(ref_img, transform.warp(img, tform.inverse.params)))

        # Display info
        dtheta, dtx, dty = obj.convert_x_to_params(delta) if delta is not None else (None, None, None)
        print(f"Iteration {iteration}:")
        print(f"- Rotation       : {np.rad2deg(theta):>9.3f} deg" + (f" ({np.rad2deg(dtheta):+.3f})" if dtheta is not None else "")) 
        print(f"- Translation (x): {tx:>9.2f} px " + (f" ({dtx:+.2f})" if dtx is not None else ""))  
        print(f"- Translation (y): {ty:>9.2f} px " + (f" ({dty:+.2f})" if dty is not None else ""))
        print(f"- Objective value: {f:.3e}")

    x = optim.line_search_newton(obj.convert_params_to_x(theta, tx, ty),
                                 obj.value, obj.grad, obj.hess,
                                 delta_max=delta_max, delta_min=delta_min,
                                 max_iter=max_iter,
                                 callback=optim_callback)
    theta, tx, ty = obj.convert_x_to_params(x)
    return transform.centered_rigid_transform(center=ref_mass_center, rotation=theta, translation=(tx,ty))

def compute_sun_moon_translation(
    sun_tform: sk.transform.EuclideanTransform,
    moon_tform: sk.transform.EuclideanTransform,
) -> np.ndarray:
    '''
    Compute relative translation of the sun with respect to the moon (from ref to anchor, in ref's coordinate system).
    Resulting translation is such that sun_tform(p) = moon_tform(p + translation), where the tforms are from ref to anchor.
    '''
    # /!\ The coordinate systems have different orientations, and we want the translation in ref's coordinate system.
    # This is given by the difference of the sun/moon transforms "anchor -> ref" (because rotation is applied before translation)
    return - (sun_tform.inverse.translation - moon_tform.inverse.translation) # want ref to anchor, hence flipped sign

def red_cyan_blend(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    diff = img1 - img2

    color_img = np.zeros((*img1.shape, 3), img1.dtype)
    color_img[...,0] = diff
    color_img[...,1] = -diff
    color_img[...,2] = -diff

    color_img -= color_img.min() # in-place is much faster
    color_img /= color_img.max()
    return color_img
