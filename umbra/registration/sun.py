import numpy as np
import cv2
import skimage as sk

from umbra.common import channels, context, coords, display, disk, filters, transform
from umbra.common.terminal import cprint
from umbra.registration import moon, objective, optim


def preprocess(
    img: np.ndarray,
    moon_detection: moon.Detection,
    sigma_high_pass_tangential: float,
) -> tuple[np.ndarray, tuple[float, float]]:
    '''
    Returns both the image and the center of mass (later used as rotation center)
    '''
    cprint("Sun preprocessing:", style='bold')
    img = channels.grayscale(img)
    # Hide moon
    print("Hiding moon...", end=" ", flush=True)
    img, mask = hide_moon(img, moon_detection.center, moon_detection.radius, moon_detection.clip_threshold)
    context.checkstate()
    context.emit_image(img)
    print("Done.")

    # Preprocess image to register
    print("Applying bandpass filter...", end=" ", flush=True)
    mass_center = compute_mass_center(mask)
    img = apply_bandpass_filter(img, mass_center, sigma_high_pass_tangential)
    context.checkstate()
    context.emit_image(display.normalize(img))
    print("Done.")
    return img, mass_center

def get_clipping_value(img: np.ndarray, moon_center: np.ndarray, moon_radius: float) -> float:
    # Find clipping value that surrounds the 1.05R moon mask
    moon_mask = disk.binary_disk(
        moon_center,
        moon_radius*1.05,
        coords.Region.from_shape(img.shape),
    )
    moon_mask_border = sk.morphology.binary_dilation(moon_mask) & ~moon_mask
    clipping_value = np.min(img[moon_mask_border]) # Possible bug : dead pixels
    return float(clipping_value)

def hide_moon(img: np.ndarray, moon_center: np.ndarray, moon_radius: float, clip_threshold: float) -> tuple[np.ndarray, np.ndarray]:
    '''
    Clip ``img`` and fill the 1.05R moon disk with the clip value, rescaled so that ``clip_threshold`` is 1.

    ``clip_threshold`` clips an isophote of the corona, a region fixed to the sun: with the moon
    disk inside it, the moon's motion between anchors cannot bias the alignment. Where the ring
    around the disk dips below it, the clip value drops to the ring's minimum, or the moon's edge
    would show outside the clipped region.
    '''
    img = np.clip(img, 0, clip_threshold) / clip_threshold
    # Mask the moon and its surroundings
    moon_mask = disk.binary_disk(
        moon_center,
        moon_radius*1.05,
        coords.Region.from_shape(img.shape),
    )
    moon_mask_border = sk.morphology.binary_dilation(moon_mask) & ~moon_mask
    clipping_value = np.min(img[moon_mask_border]) # Possible bug : dead pixels
    clipping_mask = img >= clipping_value # should surround the moon_mask
    mask = clipping_mask | moon_mask
    img[mask] = clipping_value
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
    img: np.ndarray,
    ref_mass_center: tuple[float, float],
    max_iter: int,
) -> sk.transform.EuclideanTransform:
    '''
    Returns the parameters of the estimated transform "ref_img -> img".
    This transform is parametrized as a rigid transform, where the center of rotation is ref_mass_center.
    '''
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
