"""Synthetic regression example for keeping EMBED ROI_coords aligned after PNG conversion.

Uses the exact ``check_dcm`` horizontal-flip decision and ``np.fliplr`` transform
from ``resources/notebooks/DCM_to_PNG.ipynb`` on an asymmetric synthetic image
(no patient images, DICOM files, or GPU required).
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
CONVERTER_NOTEBOOK = REPO_ROOT / "resources" / "notebooks" / "DCM_to_PNG.ipynb"


def load_converter_check_dcm():
    """Load ``check_dcm`` directly from ``resources/notebooks/DCM_to_PNG.ipynb``."""
    notebook = json.loads(CONVERTER_NOTEBOOK.read_text(encoding="utf-8"))
    namespace = {"np": np, "pd": pd}
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        if "def check_dcm(" in source:
            exec(source, namespace)
            return namespace["check_dcm"]
    raise RuntimeError(f"Could not find check_dcm in {CONVERTER_NOTEBOOK}")


check_dcm = load_converter_check_dcm()


def align_roi_with_png_flip(
    roi_coords: Tuple[int, int, int, int],
    width: int,
    horz_flipped: bool,
) -> Tuple[int, int, int, int]:
    """Transform EMBED ``[ymin, xmin, ymax, xmax]`` ROI coordinates after PNG conversion.

    Columns are treated as half-open slices ``[xmin, xmax)``, so a horizontal
    flip across width ``W`` maps ``[xmin, xmax) -> [W - xmax, W - xmin)``.
    """
    ymin, xmin, ymax, xmax = roi_coords
    if not (0 <= xmin < xmax <= width):
        raise ValueError(
            f"Expected 0 <= xmin < xmax <= {width}, got {(xmin, xmax)}"
        )
    if not horz_flipped:
        return (ymin, xmin, ymax, xmax)
    return (ymin, width - xmax, ymax, width - xmin)


def convert_synthetic_scan(
    image: np.ndarray,
    laterality: str,
    view: str,
    orientation: str,
) -> Tuple[np.ndarray, bool]:
    """Apply ``DCM_to_PNG.ipynb``'s horizontal flip decision to an in-memory array."""
    fake_dcm = SimpleNamespace(
        ImageLaterality=laterality,
        ViewPosition=view,
        PatientOrientation=orientation,
    )
    horz, _ = check_dcm(fake_dcm)
    converted = np.fliplr(image) if horz else image.copy()
    return converted, bool(horz)


class RoiPngAlignmentTests(unittest.TestCase):
    """Regression checks on an asymmetric 4x10 synthetic image (width = 10)."""

    def setUp(self) -> None:
        # Every pixel is distinct so any horizontal misalignment fails equality.
        self.image = np.arange(40, dtype=np.int32).reshape(4, 10)
        self.width = self.image.shape[1]

    def test_converter_flip_decision_is_not_blanket_right_breast_rule(self) -> None:
        # Left CC with posterior-left orientation IS flipped horizontally.
        _, flip_l_cc_p = convert_synthetic_scan(self.image, "L", "CC", "PL")
        self.assertTrue(flip_l_cc_p)

        # Right MLO with posterior-right orientation IS flipped horizontally.
        _, flip_r_mlo_p = convert_synthetic_scan(self.image, "R", "MLO", "PR")
        self.assertTrue(flip_r_mlo_p)

        # Right CC with anterior-right orientation is NOT flipped horizontally.
        _, flip_r_cc_a = convert_synthetic_scan(self.image, "R", "CC", "AR")
        self.assertFalse(flip_r_cc_a)

        # Left MLO with anterior-left orientation is NOT flipped horizontally.
        _, flip_l_mlo_a = convert_synthetic_scan(self.image, "L", "MLO", "AL")
        self.assertFalse(flip_l_mlo_a)

    def test_flipped_half_open_box_1_to_4_moves_to_6_to_9(self) -> None:
        roi = (1, 1, 3, 4)  # rows [1, 3), cols [1, 4)
        flipped_img, horz = convert_synthetic_scan(self.image, "R", "MLO", "PR")
        self.assertTrue(horz)

        aligned_roi = align_roi_with_png_flip(roi, self.width, horz)
        self.assertEqual(aligned_roi, (1, 6, 3, 9))

        ymin, xmin, ymax, xmax = roi
        aymin, axmin, aymax, axmax = aligned_roi
        original_crop = self.image[ymin:ymax, xmin:xmax]
        aligned_crop = flipped_img[aymin:aymax, axmin:axmax]
        stale_crop = flipped_img[ymin:ymax, xmin:xmax]

        # Exact same pixels in reverse horizontal order.
        np.testing.assert_array_equal(aligned_crop, np.fliplr(original_crop))
        # Reusing the unflipped box on the flipped image selects the wrong tissue.
        self.assertFalse(np.array_equal(stale_crop, np.fliplr(original_crop)))

    def test_no_flip_preserves_box_and_pixels(self) -> None:
        roi = (1, 1, 3, 4)
        unflipped_img, horz = convert_synthetic_scan(self.image, "R", "CC", "AR")
        self.assertFalse(horz)

        aligned_roi = align_roi_with_png_flip(roi, self.width, horz)
        self.assertEqual(aligned_roi, roi)

        ymin, xmin, ymax, xmax = aligned_roi
        np.testing.assert_array_equal(
            unflipped_img[ymin:ymax, xmin:xmax],
            self.image[1:3, 1:4],
        )

    def test_edge_touching_boxes_flipped_and_unflipped(self) -> None:
        cases = [
            # (original_roi, expected_flipped_roi)
            ((0, 0, 2, 3), (0, 7, 2, 10)),   # left edge [0, 3) -> [7, 10)
            ((0, 7, 2, 10), (0, 0, 2, 3)),   # right edge [7, 10) -> [0, 3)
            ((2, 0, 4, 1), (2, 9, 4, 10)),   # single-col left edge [0, 1) -> [9, 10)
            ((2, 9, 4, 10), (2, 0, 4, 1)),   # single-col right edge [9, 10) -> [0, 1)
            ((0, 0, 4, 10), (0, 0, 4, 10)),  # full width [0, 10) -> [0, 10)
        ]

        flipped_img, horz_flip = convert_synthetic_scan(self.image, "L", "CC", "PL")
        unflipped_img, horz_no = convert_synthetic_scan(self.image, "L", "CC", "AL")
        self.assertTrue(horz_flip)
        self.assertFalse(horz_no)

        for roi, expected_flipped in cases:
            ymin, xmin, ymax, xmax = roi
            orig_crop = self.image[ymin:ymax, xmin:xmax]

            aligned_flip = align_roi_with_png_flip(roi, self.width, horz_flip)
            self.assertEqual(aligned_flip, expected_flipped)
            fymin, fxmin, fymax, fxmax = aligned_flip
            np.testing.assert_array_equal(
                flipped_img[fymin:fymax, fxmin:fxmax],
                np.fliplr(orig_crop),
            )

            aligned_no = align_roi_with_png_flip(roi, self.width, horz_no)
            self.assertEqual(aligned_no, roi)
            nymin, nxmin, nymax, nxmax = aligned_no
            np.testing.assert_array_equal(
                unflipped_img[nymin:nymax, nxmin:nxmax],
                orig_crop,
            )


if __name__ == "__main__":
    unittest.main()
