# Keeping `ROI_coords` Aligned When Converting DICOMs to PNG

> Related to [Emory-HITI/EMBED_Open_Data#9](https://github.com/Emory-HITI/EMBED_Open_Data/issues/9).

## Why `ROI_coords` can look mirrored after PNG conversion

In the EMBED metadata tables, `ROI_coords` stores `[ymin, xmin, ymax, xmax]` in the **original DICOM pixel coordinate frame** (matching the [official ROI visualization guide](https://docs.hitilab.com/docs/datasets/embed/rois#visualizing-rois)).

When converting DICOMs to PNG with [`resources/notebooks/DCM_to_PNG.ipynb`](../resources/notebooks/DCM_to_PNG.ipynb), `process_dcm_list` calls `horz, _ = check_dcm(dcm)` and conditionally applies `np.fliplr(img)` before saving the PNG. If you reuse the original DICOM `ROI_coords` on a flipped PNG without transforming `xmin` and `xmax`, the box points to the mirrored side of the image.

This is a DICOM-to-PNG conversion alignment pitfall rather than an error in the released DICOM `ROI_coords` annotations.

## Use `check_dcm(dcm)`, not a blanket right-breast rule

Do **not** assume all right-breast images (`ImageLaterality == 'R'`) are flipped or that all left-breast images (`ImageLaterality == 'L'`) are unflipped.

In `resources/notebooks/DCM_to_PNG.ipynb`, `check_dcm(dcm)` sets `flipHorz = True` whenever `PatientOrientation[0] == 'P'` (posterior-first orientation, regardless of whether `ImageLaterality` is `'L'` or `'R'`), and sets `flipHorz = False` when `PatientOrientation[0] == 'A'`.

## Half-open column coordinate mapping

For an image of width `W = img.shape[1]` and half-open column slice `[xmin, xmax)`:

- If `horz == False` (`check_dcm(dcm)` did **not** flip): keep `(ymin, xmin, ymax, xmax)` unchanged.
- If `horz == True` (`np.fliplr(img)` was applied): map `[xmin, xmax)` to `[W - xmax, W - xmin)`, giving `(ymin, W - xmax, ymax, W - xmin)`.

On a synthetic asymmetric 10-pixel-wide image (`W = 10`):

| Case | `horz` | Original `[xmin, xmax)` | Aligned `[xmin', xmax')` | Pixel check |
| --- | --- | --- | --- | --- |
| Interior box (flipped) | `True` | `[1, 4)` | `[6, 9)` | Identical pixels in reverse order (`np.fliplr`) |
| Interior box (unflipped) | `False` | `[1, 4)` | `[1, 4)` | Identical pixels |
| Left edge touching | `True` | `[0, 3)` | `[7, 10)` | Identical pixels in reverse order |
| Right edge touching | `True` | `[7, 10)` | `[0, 3)` | Identical pixels in reverse order |
| Full width | `True` | `[0, 10)` | `[0, 10)` | Identical pixels in reverse order |

## Runnable synthetic regression example

No patient images, DICOM files, or GPUs are needed to verify the mapping against `DCM_to_PNG.ipynb`'s `check_dcm`:

```bash
python resources/examples/roi_png_alignment_example.py -v
```
