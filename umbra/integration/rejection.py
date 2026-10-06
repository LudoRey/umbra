
from collections.abc import Sequence
from typing import cast
import astropy.io.fits
import numpy as np
import bottleneck as bn

from umbra.common import disk, coords
from umbra.common.terminal import cprint

def outlier_rejection(
    stack: np.ndarray,
    outlier_threshold: float,
) -> None:
    """
    Perform a single pass of sigma clipping on a stack of images.

    Parameters
    ----------
    stack : np.ndarray
        Array of shape (N, H, W) or (N, H, W, C) representing the image stack. May contain NaNs.
    outlier_threshold : float
        Threshold in units of standard deviation for clipping.

    Returns
    -------
    None
        The function modifies the input stack in place, setting outlier pixels to NaN.
        
    Notes
    ------
    Temporary memory requirement (excluding input stack) in bytes:
    S is the number of bytes of a pixel in the input array (e.g., 4 bytes for float32):
    - S * 2 * H * W * C (for the median, std, and bounds)
    - 2 * N * H * W * C (for the lower, upper and combined masks)
    Total: (S * 2 + 2 * N ) * H * W * C bytes.
    For float32 : (8 + 2N) * H * W * C bytes.
    """
    print(f"Rejecting outliers...", end=' ', flush=True)
    tmp = bn.nanmedian(stack, axis=0)
    std = bn.nanstd(stack, axis=0)
    tmp -= outlier_threshold * std
    mask = stack < tmp
    tmp += (2 * outlier_threshold) * std
    mask |= stack > tmp
    stack[mask] = np.nan
    num_rejected = np.sum(mask)
    print(f"Found {num_rejected} pixels.")

def group_reference_index(
    headers: Sequence[astropy.io.fits.Header],
    ref_header: astropy.io.fits.Header,
) -> int:
    """
    Index of the group reference among ``headers``: the frame whose moon is closest to the reference's.

    The reference is its own group reference, at distance 0. Elsewhere, the closer the two moons, the
    less of the stack HDR composition masks around them.
    """
    ref_center = np.array([ref_header["MOON-X"], ref_header["MOON-Y"]])
    centers = np.array([[header["MOON-X"], header["MOON-Y"]] for header in headers])
    return int(np.argmin(np.linalg.norm(centers - ref_center, axis=1)))

def moon_rejection(
    stack: np.ndarray,
    headers: list[astropy.io.fits.Header],
    group_ref_index: int,
    moon_mask_margin: float,
    mask_feathering: float,
    region: coords.Region | None = None,
) -> np.ndarray:
    """
    Smooth reject the pixels that correspond to the moon, except the group reference's.

    The group reference keeps its moon. Every other frame rejects both its own moon and the group
    reference's, so the stack shows a single moon, the group reference's, with its limb.

    Parameters
    ----------
    stack : np.ndarray
        Array of shape (N, H, W) or (N, H, W, C) representing the image stack.
    headers : list of dict
        List of FITS headers corresponding to each image in the stack. Each header must contain the keywords "MOON-X", "MOON-Y", and "MOON-R".
    group_ref_index : int
        Index of the group reference in the stack, see :func:`group_reference_index`.
    moon_mask_margin : float
        Additional radius in pixels to add to the moon radius for rejection.
    mask_feathering : float
        Width in pixels of the weight transition.
    region : coords.Region or None
        Optional, the region covered by the stack.

    Returns
    -------
    weights : np.ndarray
        Array of shape (N, H, W) representing the moon rejection weights. The stack pixels with zero weight are set to NaN in place.
        
    Notes
    ------
    The returned array uses S * N * H * W bytes of memory, where S is the number of bytes of a pixel in the input array (e.g., 4 bytes for float32).
    """
    cprint(f"Rejecting the moon...", end=' ', flush=True)
    N, H, W = stack.shape[0:3]
    if region is None:
        region = coords.Region.from_shape((H, W))
    group_ref_disk = moon_disk(headers[group_ref_index], moon_mask_margin, mask_feathering, region)
    weights = np.ones((N, H, W), dtype=stack.dtype)
    for i, header in enumerate(headers):
        if i != group_ref_index:
            weights[i] -= np.maximum(moon_disk(header, moon_mask_margin, mask_feathering, region), group_ref_disk)
    # Set fully rejected pixels to NaN in the stack
    mask = weights == 0
    stack[mask] = np.nan
    num_rejected = np.sum(mask)
    print(f"Found {num_rejected} pixels.")
    return weights

def moon_disk(
    header: astropy.io.fits.Header,
    moon_mask_margin: float,
    mask_feathering: float,
    region: coords.Region,
) -> np.ndarray:
    """The feathered moon mask of a frame, ``moon_mask_margin`` past its ``MOON-R``."""
    center = np.array([header["MOON-X"], header["MOON-Y"]])
    return disk.smooth_disk(center, cast(float, header["MOON-R"]) + moon_mask_margin, region, mask_feathering)
