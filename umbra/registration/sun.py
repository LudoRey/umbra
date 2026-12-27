import numpy as np
import cv2
import skimage as sk
from scipy import ndimage

from umbra.common import context, filters, transform
from umbra.common.terminal import cprint
from umbra.registration import moon, objective, optim


def preprocess(
    img: np.ndarray,
    num_clipped_pixels: int,
    sigma_high_pass_tangential: float,
) -> tuple[np.ndarray, tuple[float, float]]:
    '''
    Returns both the image and the center of mass (later used as rotation center)
    '''
    img, mask = hide_moon(img, num_clipped_pixels)
    mass_center = compute_mass_center(mask)
    img = apply_bandpass_filter(img, mass_center, sigma_high_pass_tangential)
    return img, mass_center

def hide_moon(img: np.ndarray, num_clipped_pixels: int) -> tuple[np.ndarray, np.ndarray]:
    '''
    Clip the ``num_clipped_pixels`` brightest pixels of ``img``, rescaled to 1, and fill the holes they enclose, the moon among them, with the clip value.

    The same number of pixels clips the same isophote of the corona, a region fixed to the sun, in both
    anchors of a pair, whatever their exposures. With both moons enclosed by it, which the larger ring
    of the two ensures, the moon's motion between them cannot bias the alignment.
    '''
    threshold = np.quantile(img, 1 - num_clipped_pixels / img.size)
    mask = img >= threshold # the corona
    ndimage.binary_fill_holes(mask, output=mask) # adds the moon
    img = img / threshold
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
    return filters.gaussian_filter(img, sigma=sigma_low_pass)

def compute_border_distances(img: np.ndarray, center: tuple[float, float]) -> np.ndarray:
    '''Distances from ``center`` to the left, right, top and bottom borders of ``img``.'''
    height, width = img.shape
    x, y = center
    return np.array([x, width - 1 - x, y, height - 1 - y])

def fade_borders(
    img: np.ndarray,
    center: tuple[float, float],
    border_distances: np.ndarray,
    relative_width: float = 0.1,
) -> np.ndarray:
    '''
    Fade ``img`` to 0 towards the sides of the rectangle that extends ``border_distances`` to the left, right, top
    and bottom of ``center``, over ``relative_width`` of the short side of the frame.

    The borders are fixed to the frame, not to the sun, so what they add to the image pulls the alignment
    towards no motion: dark edges, and the band that the tangential filter leaves where its circles exit the frame.
    '''
    left, right, top, bottom = border_distances
    fade_width = relative_width * min(img.shape)

    def compute_weights(distances: np.ndarray) -> np.ndarray:
        weights = 0.5 - 0.5 * np.cos(np.pi * np.clip(distances / fade_width, 0, 1))
        return weights.astype(img.dtype)

    x = np.arange(img.shape[1]) - center[0]
    y = np.arange(img.shape[0]) - center[1]
    weights_x = compute_weights(np.minimum(x + left, right - x))
    weights_y = compute_weights(np.minimum(y + top, bottom - y))
    return img * weights_x * weights_y[:, None]

def compute_transform(
    ref_img: np.ndarray,
    ref_moon_detection: moon.Detection,
    img: np.ndarray,
    moon_detection: moon.Detection,
    sigma_high_pass_tangential: float,
    max_iter: int,
) -> sk.transform.EuclideanTransform:
    '''
    Returns the parameters of the estimated transform "ref_img -> img", two grayscale frames.
    Both frames are :func:`preprocess`-ed, clipped at the larger of the pixel counts that close a ring around their moon,
    then faded towards the sides of the largest rectangle around the sun that fits in both, so that they keep the same part of the corona.
    This transform is parametrized as a rigid transform, where the center of rotation is the center of mass
    of the region hidden in ``ref_img``.
    '''
    cprint("Sun preprocessing:", style='bold')
    num_clipped_pixels = int(max(np.count_nonzero(ref_img >= ref_moon_detection.ring_level), np.count_nonzero(img >= moon_detection.ring_level)))
    cprint(f"Clipping {num_clipped_pixels} pixels to hide the moon.")
    print("Hiding the moons and applying bandpass filters...", end=" ", flush=True)
    ref_img, ref_mass_center = preprocess(ref_img, num_clipped_pixels, sigma_high_pass_tangential)
    img, mass_center = preprocess(img, num_clipped_pixels, sigma_high_pass_tangential)
    print("Done.")
    print("Fading the borders...", end=" ", flush=True)
    border_distances = np.minimum(compute_border_distances(ref_img, ref_mass_center), compute_border_distances(img, mass_center))
    ref_img = fade_borders(ref_img, ref_mass_center, border_distances)
    img = fade_borders(img, mass_center, border_distances)
    # Normalize to [-1,1]
    ref_img /= np.max(np.abs(ref_img))
    img /= np.max(np.abs(img))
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

    def optim_callback(iteration: int, x: np.ndarray, delta: np.ndarray | None) -> None:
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
        print(f"- Objective value: {obj.value(x):.3e}")

    x = optim.newton(obj.convert_params_to_x(theta, tx, ty),
                     obj.grad, obj.hess,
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
