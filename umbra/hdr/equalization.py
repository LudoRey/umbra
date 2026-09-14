"""Fitting one stack onto the brightness scale of another, as a function of the angle around the moon."""
from dataclasses import dataclass

import numpy as np

from umbra.common import channels

# Sampling walks a dense (angle, radius) grid; this many angles at a time keeps it a few megabytes.
ANGLES_PER_CHUNK = 1000

def evaluate_trigonometric_basis(theta: np.ndarray, degree: int) -> np.ndarray:
    """The basis cos(n*theta), sin(n*theta) for n up to ``degree``, one row per angle."""
    out = []
    for n in range(1, degree+1):
        out.append(np.cos(n*theta))
        out.append(np.sin(n*theta))
    return np.stack(out, axis=1)

def sample_polar(mask: np.ndarray, center: np.ndarray, num_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Draw pixels uniformly in polar coordinates around ``center``, as row and column indices.

    Each sample takes an angle uniformly over the full turn, then a radius uniformly among the
    radii whose pixel lies inside ``mask``. Uneven illumination keeps that mask from being a clean
    annulus, so drawing uniformly among its pixels would favour the directions where it is widest.
    """
    height, width = mask.shape
    corners = np.array([[0, 0], [width - 1, 0], [0, height - 1], [width - 1, height - 1]])
    max_radius = np.hypot(*(corners - center).T).max()
    radius = np.arange(int(max_radius) + 1)
    theta = np.random.uniform(0, 2*np.pi, num_samples)

    rows, cols = np.empty(num_samples, dtype=np.intp), np.empty(num_samples, dtype=np.intp)
    for start in range(0, num_samples, ANGLES_PER_CHUNK):
        chunk_theta = theta[start:start+ANGLES_PER_CHUNK, None]
        x = np.rint(center[0] + radius*np.cos(chunk_theta)).astype(np.intp)
        y = np.rint(center[1] + radius*np.sin(chunk_theta)).astype(np.intp)
        inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        valid = inside & mask[np.where(inside, y, 0), np.where(inside, x, 0)]

        # Picking the largest of one random key per valid radius draws one of them uniformly.
        keys = np.where(valid, np.random.random(valid.shape), -1.0)
        picked = keys.argmax(axis=1)
        chunk_indices = np.arange(len(picked))
        empty_ray = keys[chunk_indices, picked] < 0
        if empty_ray.any():
            raise ValueError(
                f"The ray at {np.rad2deg(chunk_theta[empty_ray.argmax(), 0]):.0f} deg holds no sample to fit "
                "the brightness on. Widen the gap between the weighting thresholds.")
        rows[start:start+len(picked)] = y[chunk_indices, picked]
        cols[start:start+len(picked)] = x[chunk_indices, picked]
    return rows, cols

def fit_global(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """
    Least-squares fit of ``y - o = s*(x - o)``, returning the scale ``s`` and the pedestal ``o``.

    Both images sit on the same pedestal, and everything above it scales with the exposure. This is
    the straight line ``y = s*x + c`` with ``c = o*(1 - s)``, so the line's intercept gives the pedestal.
    """
    scale, intercept = np.polyfit(x, y, 1)
    return float(scale), float(intercept / (1 - scale))

def fit_angular_variation(x: np.ndarray, theta: np.ndarray, y: np.ndarray, scale: float, pedestal: float,
                          degree: int) -> np.ndarray:
    """
    Least-squares fit of ``y - o = v(theta)*s*(x - o)`` with ``s`` and ``o`` fixed, returning the coefficients of ``v``.

    ``v`` is ``1 + sum(a_n*cos(n*theta) + b_n*sin(n*theta))`` for n up to ``degree``: its mean is pinned to 1,
    so the scale of the whole frame stays ``s`` and ``v`` only holds what varies with the angle.
    """
    scaled = scale * (x - pedestal)
    # With v = 1 + harmonics, the model reads (y - o) = scaled + harmonics * scaled
    # So we fit the harmonic coefficients to (y - o) - scaled, with scaled as the regressor.
    X = evaluate_trigonometric_basis(theta, degree) * scaled[:, None]
    return np.linalg.lstsq(X, (y - pedestal) - scaled, rcond=None)[0]

def build_variation_map(img_theta: np.ndarray, img_damping: np.ndarray, coeffs: np.ndarray,
                        lut_size: int = 10000) -> np.ndarray:
    """
    Evaluate the fitted ``v(theta)`` at every pixel of the frame.

    ``img_damping`` scales down how far ``v`` departs from 1.
    """
    degree = len(coeffs) // 2
    lut_theta = np.linspace(0, 2*np.pi, lut_size, dtype=np.float32)
    lut_values = evaluate_trigonometric_basis(lut_theta, degree) @ coeffs.astype(np.float32)

    # Convert the angles to indices of the LUT
    img_lut_index = np.rint(img_theta * ((lut_size - 1) / (2*np.pi))).astype(np.int32)
    return 1 + lut_values[img_lut_index]*img_damping

@dataclass(frozen=True)
class EqualizationParams:
    """The parameters of ``y - o = v(theta)*s*(x - o)``, which puts one stack on the brightness of another."""
    scale: float  # s
    pedestal: float  # o
    variation_coeffs: np.ndarray | None  # of v, see fit_angular_variation; None means v = 1

def fit(img_x: np.ndarray, img_y: np.ndarray, img_theta: np.ndarray, mask: np.ndarray,
        center: np.ndarray, degree: int = 4, num_samples: int = 1000) -> EqualizationParams:
    """
    Fit ``img_x`` onto the brightness of ``img_y`` as ``y - o = v(theta)*s*(x - o)``.

    The global fit, scale ``s`` and pedestal ``o``, comes first, for the whole frame; the angular factor
    ``v`` is fitted afterwards on what it leaves. The fit uses pixels drawn from ``mask``, which
    holds those both stacks record faithfully.
    """
    rows, cols = sample_polar(mask, center, num_samples)
    sample_x, sample_y = img_x[rows, cols], img_y[rows, cols]
    if sample_x.ndim == 2:
        sample_x, sample_y = sample_x.mean(axis=1), sample_y.mean(axis=1)

    scale, pedestal = fit_global(sample_x, sample_y)
    coeffs = fit_angular_variation(sample_x, img_theta[rows, cols], sample_y, scale, pedestal, degree)
    return EqualizationParams(scale, pedestal, coeffs)

def apply(img: np.ndarray, params: EqualizationParams, img_theta: np.ndarray, img_damping: np.ndarray) -> np.ndarray:
    """
    The image ``o + v(theta)*s*(img - o)``, for the scale, pedestal and angular variation in ``params``.

    ``img_theta`` and ``img_damping`` are only read when ``params`` holds an angular variation.
    """
    factor = params.scale
    if params.variation_coeffs is not None:
        img_variation = build_variation_map(img_theta, img_damping, params.variation_coeffs)
        factor = channels.broadcast_over_channels(params.scale * img_variation, img)
    equalized = img - params.pedestal
    equalized *= factor
    equalized += params.pedestal
    return equalized
