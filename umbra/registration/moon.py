from dataclasses import dataclass
from typing import cast

import numpy as np
import skimage as sk
import cv2
import warnings
import astropy.io.fits
from scipy import ndimage

from umbra.common import channels, context
from umbra.common.terminal import cprint


# Apparent lunar radius in degrees. The upper bound is reached at perigee; the lower bound is the
# smallest apparent solar radius, below which the eclipse could not be total.
MIN_RADIUS_DEGREE = 0.262
MAX_RADIUS_DEGREE = 0.279


class DetectionError(Exception):
    """The frame has no moon :func:`detect_moon` can fit."""


@dataclass
class Detection:
    """Moon geometry recovered from one frame by :func:`detect_moon`."""
    center: np.ndarray      # [x, y] in pixels
    radius: float           # semi-major axis of the fitted ellipse, in pixels
    flattening: float       # 1 - semi_minor/semi_major of the fitted ellipse
    inlier_fraction: float  # RANSAC inliers over detected edge pixels


def find_ring(
    img: np.ndarray,
    downscale_factor: int = 4,
    num_levels: int = 60,
    min_radius: float = 15,
    min_roundness: float = 0.85,
    min_aspect: float = 0.85,
) -> tuple[float, float]:
    '''
    Find the brightest level at which the corona closes a ring around the moon, and the radius of the hole inside it.

    Clipping there flattens prominences and the inner corona to white, and makes the limb a full
    dark-to-white step all the way round, so the strongest edges are the moon's.

    Parameters
    ----------
    img : np.ndarray
        Grayscale frame.
    downscale_factor : int
        Side of the blocks ``img`` is averaged over, for speed and against noise.
    num_levels : int
        Number of levels tried, spaced geometrically from the max down to roughly the sky.
    min_radius : float
        Smallest radius of the hole, in downscaled pixels, to rule out prominence loops.
    min_roundness : float
        Smallest ratio of the hole's area to the ellipse inscribed in its bounding box.
    min_aspect : float
        Smallest ratio of the short side of the hole's bounding box to its long side.

    Returns
    -------
    level : float
        Brightness at which the ring closes.
    radius : float
        Radius of the disk with the area of the hole, in pixels of ``img``.

    Raises
    ------
    DetectionError
        If no level closes a ring, as on a contact frame.
    '''
    height, width = (img.shape[0] // downscale_factor) * downscale_factor, (img.shape[1] // downscale_factor) * downscale_factor
    blocks = img[:height, :width].reshape(height // downscale_factor, downscale_factor, width // downscale_factor, downscale_factor)
    small = blocks.mean(axis=(1, 3))
    for level in np.geomspace(small.max(), np.median(small[small > 0]), num_levels):
        bright = small >= level
        holes = ndimage.binary_fill_holes(bright) & ~bright
        labels, num_holes = cast(tuple[np.ndarray, int], ndimage.label(holes))
        if num_holes == 0:
            continue
        areas = np.bincount(labels.ravel())[1:]
        largest = int(np.argmax(areas))
        rows, cols = ndimage.find_objects(labels, max_label=largest + 1)[largest]
        box_height, box_width = rows.stop - rows.start, cols.stop - cols.start
        radius = np.sqrt(areas[largest] / np.pi)
        roundness = areas[largest] / (np.pi / 4 * box_height * box_width)
        aspect = min(box_height, box_width) / max(box_height, box_width)
        if radius >= min_radius and roundness >= min_roundness and aspect >= min_aspect:
            return float(level), float(radius * downscale_factor)
    raise DetectionError("No ring enclosing the moon was found.")

def detect_moon(
    img: np.ndarray,
    image_scale: float,
) -> Detection:
    '''Fit an ellipse to the moon edge of ``img`` once clipped where the corona first closes around it.'''
    cprint("Moon preprocessing:", style='bold')
    img = channels.grayscale(img)
    print("Finding ring enclosing the moon...", end=" ", flush=True)
    ring_level, ring_radius = find_ring(img)
    print(f"Clipped {np.count_nonzero(img >= ring_level)} pixels (threshold: {ring_level:.4g}).")
    preprocessed_img = np.clip(img, 0, ring_level) / ring_level
    context.checkstate()
    context.emit_image(preprocessed_img)

    # Compute image gradient (edges), keeping about the circumference of the moon
    print(f"Computing edge map...", end=" ", flush=True)
    edge_map = compute_canny_edge_map(preprocessed_img, 2 * np.pi * ring_radius)
    edge_coords = np.column_stack(np.nonzero(edge_map))
    context.checkstate()
    print(f"Found {len(edge_coords)} edge pixels.")

    # RANSAC fitting
    min_samples = 5
    if len(edge_coords) <= min_samples:
        raise DetectionError("Not enough edge pixels to fit an ellipse.")
    cprint("Detecting moon:", style='bold')
    print("RANSAC fitting...", end=" ", flush=True)
    (moon_y, moon_x, semi_major, semi_minor, _), inliers_coords, outliers_coords = ransac_ellipse_fit(edge_coords, min_samples)
    context.checkstate()
    context.emit_image(make_ransac_img(preprocessed_img, inliers_coords, outliers_coords))
    inlier_fraction = len(inliers_coords) / len(edge_coords)
    moon_radius = float(semi_major)
    flattening = 1 - float(semi_minor) / moon_radius
    print(f"Found {len(inliers_coords)} inliers ({inlier_fraction:.0%} of edge pixels).")
    print("Detected moon:")
    print(f"- Center: ({moon_x:.2f}, {moon_y:.2f})")
    print(f"- Radius: {moon_radius:.2f}")
    print(f"- Flattening: {flattening:.4f}")
    validate_radius(moon_radius, image_scale)

    return Detection(np.array([moon_x, moon_y]), moon_radius, flattening, inlier_fraction)

def degree_to_pixels(angle: float, image_scale: float) -> float:
    '''Convert an angle in degrees to a length in pixels, for an image scale in arcseconds/pixel.'''
    return angle * 3600 / image_scale

def radius_bounds(image_scale: float) -> tuple[float, float]:
    '''Plausible detected-radius range in pixels (the acceptance range of :func:`validate_radius`).

    The Earth-moon distance is unknown, so any radius between MIN_RADIUS_DEGREE and
    MAX_RADIUS_DEGREE is accepted.
    '''
    lower = degree_to_pixels(MIN_RADIUS_DEGREE, image_scale)
    upper = degree_to_pixels(MAX_RADIUS_DEGREE, image_scale)
    return lower, upper

def validate_radius(moon_radius: float, image_scale: float) -> None:
    '''Warn if the detected radius is implausible.'''
    lower, upper = radius_bounds(image_scale)
    if not lower <= moon_radius <= upper:
        warnings.warn(
            f"Detected moon radius ({moon_radius:.2f} px) is outside the expected range "
            f"({lower:.2f} - {upper:.2f} px): check the image scale and the moon detection parameters."
        )

def clip_brightest_pixels(img: np.ndarray, num_clipped_pixels: float) -> tuple[np.ndarray, float]:
    # Compute threshold
    quantile_threshold = 1 - num_clipped_pixels / img.size
    threshold = np.quantile(img, quantile_threshold)
    img = np.clip(img, 0, threshold) / threshold
    return img, float(threshold)

def compute_canny_edge_map(img: np.ndarray, num_edge_pixels: float) -> np.ndarray:
    '''
    num_edge_pixels is the number of proposed edge pixels.
    The actual number of detected pixels is lower than that due to non-maximum suppression.
    '''
    # Convert to 8 bit
    img = (img * 255).astype(np.uint8)
    # Sobel filtering
    sobel_x = cv2.Sobel(img, cv2.CV_16SC1, 1, 0)
    sobel_y = cv2.Sobel(img, cv2.CV_16SC1, 0, 1)
    sobel_mag = np.abs(sobel_x) + np.abs(sobel_y) # faster approx., used by default in cv2.Canny
    # Compute threshold
    quantile_threshold = 1 - num_edge_pixels / sobel_mag.size
    threshold = np.quantile(sobel_mag, quantile_threshold)
    # Canny with no hysteresis, i.e. only non-maximum suppresion
    edge_map = cv2.Canny(sobel_x, sobel_y, float(threshold), float(threshold)) == 255
    return edge_map

class RadialEllipseModel(sk.measure.EllipseModel):
    '''An ellipse whose residuals are measured along the ray from its center.

    The base class returns the orthogonal distance to the curve. That distance has no closed
    form, so it is solved numerically one point at a time, which dominates the RANSAC loop.
    The radial distance is a closed form and vectorizes.

    The two differ by a factor cos(alpha), alpha being the angle between the ray and the
    curve normal, which is bounded by tan(alpha) <= (a**2 - b**2) / (2ab) and vanishes at the
    ends of both axes. At the 1% flattening of a moon low above the horizon that bounds the
    difference at 5e-5 of the distance, far below the pixel grid the edge coordinates live
    on. The radial distance is never the shorter of the two, so it can only shrink the
    inlier set.
    '''

    def estimate(self, data: np.ndarray) -> bool:
        # On some degenerate samples skimage's fit ends with complex parameters and raises a
        # TypeError instead of returning False, which would abort RANSAC rather than skip the sample.
        try:
            return super().estimate(data)
        except TypeError:
            return False

    def residuals(self, data: np.ndarray) -> np.ndarray:
        xc, yc, semi_major, semi_minor, theta = self.params
        x, y = data[:, 0] - xc, data[:, 1] - yc
        # Polar equation of the ellipse, in the frame where its axes are the coordinate axes.
        psi = np.arctan2(y, x) - theta
        radius = semi_major * semi_minor / np.hypot(semi_minor * np.cos(psi), semi_major * np.sin(psi))
        return np.abs(np.hypot(x, y) - radius)

def ransac_ellipse_fit(
    coords: np.ndarray,
    min_samples: int = 5,
    residual_threshold: float = 1,
    max_trials: int = 10000,
    max_refits: int = 50,
    seed: int = 0,
) -> tuple[tuple[float, float, float, float, float], np.ndarray, np.ndarray]:
    '''
    Fit an ellipse to ``coords`` with RANSAC, then refit it on its inliers until they stop changing.

    Parameters
    ----------
    coords : np.ndarray
        (row, column) coordinates of the edge pixels.
    min_samples : int
        Samples drawn per trial; 5 is the minimum that defines an ellipse.
    residual_threshold : float
        Largest distance to the ellipse of an inlier, in pixels.
    max_trials : int
        Most RANSAC trials.
    max_refits : int
        Most refits after RANSAC.
    seed : int
        Seed of the sampling, so that a frame always gets the same fit.

    Returns
    -------
    ellipse : tuple
        (yc, xc, semi_major, semi_minor, theta), in the (row, column) order of ``coords``, with
        semi_major >= semi_minor.
    inliers_coords, outliers_coords : np.ndarray
        The edge pixels within and beyond ``residual_threshold`` of the ellipse.
    '''

    with warnings.catch_warnings():
        warnings.simplefilter("ignore") # might throw warnings when the samples are degenerate
        model, inliers = sk.measure.ransac(
            coords,
            RadialEllipseModel,
            min_samples=min_samples,
            residual_threshold=residual_threshold,
            max_trials=max_trials,
            rng=seed,
        )
    if model is None or inliers is None:
        raise DetectionError("RANSAC failed to fit an ellipse.")
    model = cast(RadialEllipseModel, model)
    inliers = cast(np.ndarray, inliers)
    # RANSAC refits once, on the inliers of the sample that won, so its fit depends on that sample.
    for _ in range(max_refits):
        refit_inliers = model.residuals(coords) < residual_threshold
        if np.array_equal(refit_inliers, inliers):
            break
        inliers = refit_inliers
        model.estimate(coords[inliers])
    return model.params, coords[inliers], coords[~inliers]

def make_ransac_img(img: np.ndarray, inliers_coords: np.ndarray, outliers_coords: np.ndarray) -> np.ndarray:
    '''Takes a grayscale image (H,W) as input and returns a color image (H,W,3)
    where green pixels are inliers and red pixels are outliers.'''
    img = img[...,None].repeat(3, axis=-1)
    for i in range(3):
        img[outliers_coords[:,0], outliers_coords[:,1], i] = 1 if i == 0 else 0
        img[inliers_coords[:,0], inliers_coords[:,1], i] = 1 if i == 1 else 0
    return img

def keyword_cards(moon_center: np.ndarray, moon_radius: float) -> list[astropy.io.fits.Card]:
    return [
        astropy.io.fits.Card('MOON-X', moon_center[0], 'X-coordinate of the moon center.'),
        astropy.io.fits.Card('MOON-Y', moon_center[1], 'Y-coordinate of the moon center.'),
        astropy.io.fits.Card('MOON-R', moon_radius, 'Radius of the moon.'),
    ]
