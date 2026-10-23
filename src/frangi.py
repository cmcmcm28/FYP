"""Stage 2 (not implemented yet): Frangi vesselness baseline.

Planned inputs from Stage 1 (results/<dataset>/<case>/):
    ct_metadata.json -> ct_nifti     the CT to filter
    masks/lung_whole.nii.gz          restrict the filter / threshold to the lungs
    masks/airway.nii.gz              remove airway walls (bright tubular false positives)
Planned output: results/<dataset>/<case>/frangi/
"""
