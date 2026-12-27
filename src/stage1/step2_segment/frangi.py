"""Stage 1, segmentation method 2 of 3 - Frangi vesselness: a classical (non-AI) lung-vessel baseline.

What: highlights bright tube-shaped structures in the CT (the Frangi "vesselness" filter, built
      on the Hessian: the 3D second derivatives of the image, which describe whether the
      brightness around a voxel looks like a blob, a sheet or a tube), then keeps the voxels
      above a threshold that lie inside the lung and away from the airway walls.
      Steps for one case:
        1. crop the CT to the lung bounding box (+ margin)           -> fits a 16 GB laptop
        2. clip HU to a window and scale it to 0..1                   -> same meaning in every case
        3. resample the crop to equal (isotropic) voxel spacing       -> skimage assumes cubic voxels
        4. vesselness at several scales sigma (set in mm in config)   -> one scale per vessel size
        5. resample the vesselness back onto the CT grid (linear)
        6. binary mask = vesselness >= threshold AND lung AND NOT airway exclusion zone
           (airway_exclusion: none | dilate = airway + X mm | model_wall = airway + model's wall mask)
      The result contains arteries AND veins together; it is never an artery mask.
Why:  a transparent, training-free reference to compare the deep-learning methods against.
      Two details of skimage.filters.frangi (0.25.2) matter, see docs/stage1_methods_guide.md:
        * its Hessian is NOT scale-normalised (skimage/feature/corner.py:195-222 has no sigma^2
          factor), so the "structuredness" term shrinks as 1/sigma^2 and wide vessels score low;
        * gamma (the structuredness scale) defaults to half the largest Hessian norm IN THE IMAGE,
          set at the first sigma only (skimage/filters/ridges.py:288-289), so it changes with the
          scan and the crop, and one threshold would not mean the same thing in every case.
      mode "normalised" (default) fixes both: frangi is called once per sigma with
      gamma / sigma_vox^2, which equals using the sigma^2-normalised Hessian with a FIXED gamma
      (the structuredness term is 1 - exp(-s^2 / (2 gamma^2)); multiplying s by sigma^2 is the same
      as dividing gamma by sigma^2). The blob/plate ratios are unchanged by the factor.
      mode "skimage" runs plain skimage.filters.frangi (one call, all sigmas, gamma from config,
      null = skimage's automatic value) for comparison only.
Memory: a 512 x 512 x 300 CT at 5 scales would need tens of GB as float64. Here: (1) only the lung
      bounding box is filtered (~40-50 % of the CT); (2) float32 throughout; (3) in normalised mode
      the crop is filtered in head-to-foot slabs, each with an overlap margin of 6 sigma, so memory
      depends on the slab size, not on the scan. With a fixed gamma, every voxel's value depends
      only on its neighbourhood, so slabs give the same result as filtering the whole crop (checked
      in tests/test_frangi.py). skimage mode cannot use slabs (its automatic gamma depends on the
      whole image) and needs ~5-7 GB for a typical crop.
In:   the CT (HU); masks/lung_whole and masks/airway from the TotalSegmentator run (and, for airway_exclusion =
      model_wall, candidate_av/totalseg_lung_airways_wall); the "frangi" config block.
Out:  results/<dataset>/<case>/frangi/ (mode normalised) or frangi_skimage/ (mode skimage):
        vesselness.nii.gz       float32 0..1 on the CT grid, before lung/airway masking (0 outside the crop)
        frangi_vessels.nii.gz   binary: arteries + veins together
        airway_excluded.nii.gz  the airway exclusion zone removed from the binary mask
"""
from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage
from skimage.filters import frangi as sk_frangi

log = logging.getLogger(__name__)

MODES = ("normalised", "skimage")
# How the airway wall is kept out of the binary mask (config frangi.airway_exclusion):
#   none       nothing removed
#   dilate     airway lumen + every voxel within airway_dilation_mm of it (a fixed shell)
#   model_wall airway lumen + TotalSegmentator's airway-wall mask, no dilation (follows the real wall)
AIRWAY_EXCLUSION_MODES = ("none", "dilate", "model_wall")
WALL_MASK = "candidate_av/totalseg_lung_airways_wall"  # TotalSegmentator file used by model_wall
# Each mode writes its own folder, so both can be kept and overlaid in 3D Slicer.
OUTPUT_FOLDERS = {"normalised": "frangi", "skimage": "frangi_skimage"}
# Gaussian tails beyond 6 sigma are < 1e-8 of the peak: a slab margin of 6 sigma makes slabs
# equal to whole-volume filtering to float32 precision.
SLAB_MARGIN_SIGMAS = 6.0
BYTES_PER_VOXEL_PEAK = 30 * 4  # skimage frangi holds ~30 float32-sized arrays per voxel at its peak (measured guess)


@dataclass
class FrangiSettings:
    mode: str
    hu_window: tuple[float, float]
    sigmas_mm: list[float]
    alpha: float
    beta: float
    gamma: float | None          # normalised: fixed gamma; skimage: null = skimage's automatic value
    threshold: float
    airway_exclusion: str               # one of AIRWAY_EXCLUSION_MODES
    airway_dilation_mm: float | None    # only for airway_exclusion = dilate (None otherwise)
    crop_margin_mm: float
    iso_spacing_mm: float | None
    slab_slices: int
    variant: str | None = None   # optional name for a test run: output goes to frangi_<variant>/

    def as_record(self) -> dict:
        return asdict(self)


def output_folder(st: FrangiSettings) -> str:
    """Folder name inside the case folder: frangi/ or frangi_skimage/, plus _<variant> for a test run,
    so a test run (e.g. another sigma list) never overwrites the default result."""
    return OUTPUT_FOLDERS[st.mode] + (f"_{st.variant}" if st.variant else "")


def settings_from_config(fcfg: dict, mode: str | None = None, threshold: float | None = None,
                         airway_dilation_mm: float | None = None, sigmas_mm: list[float] | None = None,
                         variant: str | None = None, airway_exclusion: str | None = None) -> FrangiSettings:
    """Build the settings for one mode from the "frangi" config block (CLI values override)."""
    mode = mode or fcfg["mode"]
    if mode not in MODES:
        raise ValueError(f"frangi mode must be one of {MODES}, not {mode!r}")
    exclusion = airway_exclusion or fcfg["airway_exclusion"]
    if exclusion not in AIRWAY_EXCLUSION_MODES:
        raise ValueError(f"frangi airway_exclusion must be one of {AIRWAY_EXCLUSION_MODES}, not {exclusion!r}")
    dilation = float(airway_dilation_mm if airway_dilation_mm is not None else fcfg["airway_dilation_mm"])
    return FrangiSettings(
        mode=mode,
        hu_window=tuple(fcfg["hu_window"]),
        sigmas_mm=sorted(float(s) for s in (sigmas_mm or fcfg["sigmas_mm"])),
        alpha=float(fcfg["alpha"]), beta=float(fcfg["beta"]),
        gamma=fcfg["gamma"] if mode == "normalised" else fcfg.get("skimage_gamma"),
        threshold=float(threshold if threshold is not None else fcfg["threshold"][mode]),
        airway_exclusion=exclusion,
        airway_dilation_mm=dilation if exclusion == "dilate" else None,
        crop_margin_mm=float(fcfg["crop_margin_mm"]),
        iso_spacing_mm=fcfg.get("iso_spacing_mm"),
        slab_slices=int(fcfg["slab_slices"]),
        variant=variant or None,
    )


# ----------------------------------------------------------------------------
# Preparation: crop, HU window, isotropic resampling
# ----------------------------------------------------------------------------
def mask_bbox(mask: np.ndarray, spacing: np.ndarray, margin_mm: float) -> tuple[slice, slice, slice]:
    """Bounding box of a mask (the lung, or the airway), grown by margin_mm on every side (clipped to the volume).
    The margin keeps the filter's edge effects away from lung voxels and includes the airway
    just outside the lung for the airway exclusion."""
    idx = np.argwhere(mask)
    if idx.size == 0:
        raise ValueError("mask is empty: no bounding box (for the lung: nothing to filter)")
    margin = np.ceil(margin_mm / spacing).astype(int)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + margin + 1, mask.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def window_hu(ct: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    """Clip HU to the window and scale it to 0..1 (float32).

    Clipping stops very bright bone/contrast and HiPaS padding (-3000) from dominating the
    Hessian; scaling to 0..1 gives gamma and the threshold the same meaning in every case.
    """
    lo, hi = window
    return ((np.clip(ct.astype(np.float32), lo, hi) - lo) / (hi - lo)).astype(np.float32)


def iso_shape(shape: tuple[int, ...], spacing: np.ndarray, h: float) -> tuple[int, ...]:
    """Number of isotropic samples (step h mm) that fit inside a block of `shape` voxels."""
    return tuple(int(math.floor((n - 1) * s / h + 1e-6)) + 1 for n, s in zip(shape, spacing))


def to_isotropic(block: np.ndarray, spacing: np.ndarray, h: float) -> np.ndarray:
    """Resample to cubic voxels of h mm (linear interpolation). Isotropic sample k lies at
    CT voxel k * h / spacing, so the first voxel of both grids is the same point."""
    return ndimage.affine_transform(block, np.diag(h / np.asarray(spacing, float)), output_shape=iso_shape(block.shape, spacing, h),
                                    order=1, mode="nearest", output=np.float32)


def from_isotropic(iso: np.ndarray, spacing: np.ndarray, h: float, shape: tuple[int, ...]) -> np.ndarray:
    """Inverse of to_isotropic: CT voxel j is read at isotropic position j * spacing / h (linear)."""
    return ndimage.affine_transform(iso, np.diag(np.asarray(spacing, float) / h), output_shape=shape,
                                    order=1, mode="nearest", output=np.float32)


# ----------------------------------------------------------------------------
# Vesselness
# ----------------------------------------------------------------------------
def vesselness_normalised(img: np.ndarray, sigmas_vox: list[float], alpha: float, beta: float, gamma: float,
                          slab_slices: int | None = None) -> np.ndarray:
    """Scale-normalised Frangi vesselness of an isotropic 0..1 image, max over sigmas.

    Calls skimage's frangi once per sigma with gamma / sigma^2 (= sigma^2-normalised Hessian with a
    fixed gamma; see module header). With slab_slices, the last axis is processed in slabs of that
    many slices, each read with a margin of 6 sigma so the result equals whole-image filtering.
    """
    out = np.zeros(img.shape, np.float32)
    n = img.shape[2]
    step = slab_slices or n
    for z0 in range(0, n, step):
        z1 = min(z0 + step, n)
        for s in sigmas_vox:
            m = int(math.ceil(SLAB_MARGIN_SIGMAS * s)) if slab_slices else 0
            a, b = max(z0 - m, 0), min(z1 + m, n)
            v = sk_frangi(img[:, :, a:b], sigmas=[s], alpha=alpha, beta=beta, gamma=gamma / s ** 2,
                          black_ridges=False, mode="reflect")
            np.maximum(out[:, :, z0:z1], v[:, :, z0 - a:z1 - a], out=out[:, :, z0:z1])
    return out


def vesselness_skimage(img: np.ndarray, sigmas_vox: list[float], alpha: float, beta: float,
                       gamma: float | None) -> np.ndarray:
    """Plain skimage.filters.frangi on the whole image (for comparison). gamma None = skimage's
    automatic value (half the largest Hessian norm at the first sigma, reused for all sigmas)."""
    return sk_frangi(img, sigmas=sigmas_vox, alpha=alpha, beta=beta, gamma=gamma,
                     black_ridges=False, mode="reflect").astype(np.float32)


def compute_vesselness(ct: np.ndarray, spacing: np.ndarray, lung: np.ndarray, st: FrangiSettings) -> tuple[np.ndarray, dict]:
    """Vesselness on the full CT grid (0 outside the lung crop) and a record of what was done."""
    spacing = np.asarray(spacing, float)
    h = float(st.iso_spacing_mm or spacing.min())  # default: finest CT spacing, so no in-plane detail is lost
    sigmas_vox = [s / h for s in st.sigmas_mm]
    # The crop margin must cover the filter's reach at the largest scale (and the airway dilation).
    margin_mm = max(st.crop_margin_mm, st.airway_dilation_mm or 0.0)
    box = mask_bbox(lung, spacing, margin_mm)
    iso = to_isotropic(window_hu(ct[box], st.hu_window), spacing, h)
    slab = min(st.slab_slices, iso.shape[2]) if st.mode == "normalised" else iso.shape[2]
    peak_gb = iso.shape[0] * iso.shape[1] * (slab + 2 * SLAB_MARGIN_SIGMAS * max(sigmas_vox)) * BYTES_PER_VOXEL_PEAK / 1e9
    log.info("  crop %s of CT %s -> isotropic %.3f mm grid %s (%.1f M voxels); sigmas %s mm = %s voxels; "
             "estimated peak filter memory ~%.1f GB", [s.stop - s.start for s in box], list(ct.shape), h,
             list(iso.shape), iso.size / 1e6, st.sigmas_mm, [round(s, 2) for s in sigmas_vox], peak_gb)
    if st.mode == "normalised":
        v_iso = vesselness_normalised(iso, sigmas_vox, st.alpha, st.beta, float(st.gamma), slab)
    else:
        v_iso = vesselness_skimage(iso, sigmas_vox, st.alpha, st.beta, st.gamma)
    del iso
    v = np.zeros(ct.shape, np.float32)
    v[box] = np.clip(from_isotropic(v_iso, spacing, h, tuple(s.stop - s.start for s in box)), 0.0, 1.0)
    record = {"crop_box": [[s.start, s.stop] for s in box], "iso_spacing_mm": round(h, 4),
              "iso_shape": list(v_iso.shape), "sigmas_vox": [round(s, 4) for s in sigmas_vox],
              "slab_slices": slab, "estimated_peak_memory_gb": round(peak_gb, 1)}
    return v, record


# ----------------------------------------------------------------------------
# Threshold, lung restriction, airway exclusion
# ----------------------------------------------------------------------------
def airway_exclusion(airway: np.ndarray, spacing: np.ndarray, dilation_mm: float) -> np.ndarray:
    """Airway mask grown by dilation_mm (a true distance in mm, so it works on anisotropic voxels).

    Why: the airway mask covers the airway lumen (air inside). Its wall is a thin bright tube
    around it, which the filter cannot tell from a vessel. Removing a shell of a few mm around
    the lumen removes the wall; vessels next to a bronchus lose at most that shell.
    Computed only inside the airway's bounding box (+ dilation) to save memory.
    """
    out = np.zeros(airway.shape, bool)
    if not airway.any():
        return out
    box = mask_bbox(airway, np.asarray(spacing, float), dilation_mm + max(spacing))
    sub = airway[box]
    if dilation_mm <= 0:
        out[box] = sub
    else:
        out[box] = ndimage.distance_transform_edt(~sub, sampling=spacing) <= dilation_mm
    return out


def exclusion_zone(mode: str, airway: np.ndarray, spacing: np.ndarray, dilation_mm: float | None = None,
                   wall: np.ndarray | None = None) -> np.ndarray:
    """The region kept out of the binary mask, for one airway_exclusion mode (see AIRWAY_EXCLUSION_MODES).

    model_wall uses TotalSegmentator's own airway-wall mask: it follows the real wall, which is thicker
    around large bronchi and thinner around small ones, instead of one fixed distance. Why it was added:
    with the lung_vessels airway mask (larger than the old LEGACY one), a 2 mm shell removed 17.7 % of
    the expert vessel volume on HiPaS 107, because arteries run right beside the bronchi.
    """
    if mode == "none":
        return np.zeros(airway.shape, bool)
    if mode == "dilate":
        return airway_exclusion(airway, spacing, float(dilation_mm))
    if mode == "model_wall":
        if wall is None:
            raise ValueError(f"airway_exclusion = model_wall needs {WALL_MASK}")
        return airway | wall
    raise ValueError(f"airway_exclusion must be one of {AIRWAY_EXCLUSION_MODES}, not {mode!r}")


def binary_mask(vesselness: np.ndarray, lung: np.ndarray, excluded: np.ndarray, threshold: float) -> np.ndarray:
    """Vessel voxels: vesselness >= threshold, inside the lung, outside the airway exclusion zone."""
    return (vesselness >= threshold) & lung & ~excluded
