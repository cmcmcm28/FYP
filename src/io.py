"""Shared helpers - reading and writing volumes (used by every step).

What: load NIfTI / HiPaS .npz files, describe a volume's geometry, and save a mask
      on the CT's grid.
Why:  nibabel is used for all NIfTI reading/writing so that the affine (the voxel ->
      world-position mapping) is handled the same way everywhere. Keeping the CT's
      affine AND header on every mask is what makes masks line up with the CT in 3D Slicer.
In:   file paths, arrays.
Out:  nibabel images / numpy arrays; .nii.gz mask files.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np


# ----------------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------------
def load_nifti(path: Path) -> nib.Nifti1Image:
    """Load a NIfTI image (data stays lazy until get_fdata/dataobj is accessed)."""
    return nib.load(str(path))


def load_npz_array(path: Path) -> np.ndarray:
    """Load the single array stored in a HiPaS .npz file.

    HiPaS files hold exactly one array (key 'data') with no spacing/orientation,
    so this returns voxels only; geometry must come from elsewhere.
    """
    with np.load(path) as z:
        keys = list(z.keys())
        if len(keys) != 1:
            raise ValueError(f"{path}: expected one array, found keys {keys}")
        return z[keys[0]]


def npz_keys(path: Path) -> list[str]:
    """List array names inside an .npz without loading the data."""
    with zipfile.ZipFile(path) as z:
        return [n.removesuffix(".npy") for n in z.namelist()]


def image_metadata(img: nib.Nifti1Image) -> dict:
    """Geometry needed to reproduce the image space: shape, spacing, origin, orientation."""
    aff = img.affine
    return {
        "shape": list(img.shape),
        "spacing_mm": [round(float(s), 4) for s in img.header.get_zooms()[:3]],
        "origin_mm": [round(float(v), 3) for v in aff[:3, 3]],
        # Axis codes e.g. ('L','P','S') = voxel axes increase toward Left, Posterior, Superior.
        "orientation": "".join(nib.aff2axcodes(aff)),
        "dtype": str(img.get_data_dtype()),
        "qform_code": int(img.header["qform_code"]),
        "sform_code": int(img.header["sform_code"]),
    }


# ----------------------------------------------------------------------------
# Writing
# ----------------------------------------------------------------------------
def save_mask_like(mask: np.ndarray, reference: nib.Nifti1Image, path: Path) -> None:
    """Save a binary/label mask using the reference CT's affine AND header.

    Copying the header (not just the affine) keeps qform/sform codes identical,
    which is what 3D Slicer uses to place the volume in world space.
    """
    if mask.shape != reference.shape[:3]:
        raise ValueError(f"mask shape {mask.shape} != reference {reference.shape[:3]}")
    header = reference.header.copy()
    header.set_data_dtype(np.uint8)
    # Reset intensity scaling: a CT may store slope/intercept, which must not apply to masks.
    header.set_slope_inter(1, 0)
    out = nib.Nifti1Image(mask.astype(np.uint8), reference.affine, header)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(out, str(path))


def save_float_like(volume: np.ndarray, reference: nib.Nifti1Image, path: Path) -> None:
    """Save a continuous (float32) map, e.g. Frangi vesselness or model logits, on the CT's grid.

    Same rule as save_mask_like (the CT's affine AND header), but the values are kept as float32
    instead of being cast to 0/1, so a saved map can be re-thresholded later.
    """
    if volume.shape != reference.shape[:3]:
        raise ValueError(f"volume shape {volume.shape} != reference {reference.shape[:3]}")
    header = reference.header.copy()
    header.set_data_dtype(np.float32)
    header.set_slope_inter(1, 0)  # store the values as they are (no CT slope/intercept)
    out = nib.Nifti1Image(volume.astype(np.float32), reference.affine, header)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(out, str(path))
