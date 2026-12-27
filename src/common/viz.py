"""Plotting helpers for the notebooks (display only; no processing logic here)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#bfef45"]


def to_ras(img: nib.Nifti1Image) -> np.ndarray:
    """Reorient to RAS so every dataset is displayed the same way, whatever its storage order."""
    return np.asanyarray(nib.as_closest_canonical(img).dataobj)


def show_slices(ct: nib.Nifti1Image, masks: dict[str, nib.Nifti1Image] | None = None,
                axial: list[float] = (0.35, 0.5, 0.65), coronal: float = 0.5,
                window: tuple[int, int] = (-1000, 400), alpha: float = 0.45):
    """Axial slices (at the given fractions of the z-range) plus one coronal slice, with mask overlays.

    Uses radiological display convention (patient's right on the image left).
    """
    vol = to_ras(ct)
    ov = {k: to_ras(v) > 0 for k, v in (masks or {}).items()}
    fig, axes = plt.subplots(1, len(axial) + 1, figsize=(4.2 * (len(axial) + 1), 4.6))

    def draw(ax, ct2d, m2d, title, aspect):
        ax.imshow(ct2d, cmap="gray", vmin=window[0], vmax=window[1], aspect=aspect, origin="lower")
        for (name, m), c in zip(m2d.items(), COLORS):
            rgba = np.zeros(m.shape + (4,))
            rgba[m] = list(plt.matplotlib.colors.to_rgb(c)) + [alpha]
            ax.imshow(rgba, aspect=aspect, origin="lower")
        ax.set_title(title)
        ax.axis("off")

    zooms = nib.as_closest_canonical(ct).header.get_zooms()[:3]
    for ax, f in zip(axes, axial):
        k = int(f * (vol.shape[2] - 1))
        # transpose so rows = A-P; flip x so patient right is on the image left (radiological)
        draw(ax, vol[::-1, :, k].T, {n: m[::-1, :, k].T for n, m in ov.items()}, f"axial z={k}", zooms[1] / zooms[0])
    j = int(coronal * (vol.shape[1] - 1))
    draw(axes[-1], vol[::-1, j, :].T, {n: m[::-1, j, :].T for n, m in ov.items()}, f"coronal y={j}", zooms[2] / zooms[0])
    if ov:
        handles = [plt.matplotlib.patches.Patch(color=c, label=n) for n, c in zip(ov, COLORS)]
        fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 6), frameon=False)
    fig.tight_layout(rect=(0, 0.06 if ov else 0, 1, 1))
    return fig


def hu_histogram(ct: nib.Nifti1Image, title: str = ""):
    """HU histogram on a log scale: air/lung (~-850), fat (~-100), soft tissue/blood (~40), bone/contrast (>200)."""
    vol = np.asanyarray(ct.dataobj).ravel()
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.hist(vol, bins=np.arange(-1100, 1600, 10), log=True, color="#4363d8")
    for x, lab in ((-850, "lung"), (-100, "fat"), (40, "soft tissue/blood"), (300, "contrast/bone")):
        ax.axvline(x, color="gray", lw=0.8, ls="--")
        ax.text(x, ax.get_ylim()[1], lab, rotation=90, va="top", ha="right", fontsize=8, color="gray")
    ax.set_xlabel("HU")
    ax.set_ylabel("voxels (log)")
    ax.set_title(title)
    fig.tight_layout()
    return fig
