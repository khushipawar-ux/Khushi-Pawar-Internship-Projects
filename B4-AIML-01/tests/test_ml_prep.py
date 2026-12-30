"""Unit tests for B4-AIML-01 data preparation, augmentation, and segmentation helpers."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ML_DIR = Path(__file__).resolve().parent.parent / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from augment_yolo_seg import (  # noqa: E402
    CARPARTS_FLIP_SWAP,
    flip_horizontal_polygons,
    format_yolo_seg_text,
    parse_yolo_seg_text,
    rotate_polygons,
)
from common import cluster_near_duplicates  # noqa: E402
from prepare_cardd import _coco_polygon_to_yolo_line  # noqa: E402
from prepare_fraud_data import _add_synthetic_features, _engineer_public_features  # noqa: E402
from train_segmentation import resolve_data_yaml  # noqa: E402


class TestYoloConversionAndAugmentation(unittest.TestCase):
    def test_coco_polygon_normalization_and_clamping(self) -> None:
        line = _coco_polygon_to_yolo_line(2, [-10.0, 50.0, 100.0, 50.0, 210.0, 105.0], width=200, height=100)
        self.assertIsNotNone(line)
        parts = line.split()
        self.assertEqual(parts[0], "2")
        vals = [float(x) for x in parts[1:]]
        self.assertEqual(vals[0], 0.0)   # clamped -10 / 200
        self.assertEqual(vals[4], 1.0)   # clamped 210 / 200
        self.assertEqual(vals[5], 1.0)   # clamped 105 / 100

        # Fewer than 3 vertices is rejected
        self.assertIsNone(_coco_polygon_to_yolo_line(0, [10.0, 20.0, 30.0, 40.0], width=100, height=100))

    def test_left_right_part_flip_swapping(self) -> None:
        anns = [
            (17, [(0.1, 0.2), (0.3, 0.2), (0.3, 0.4)]),  # left_mirror -> 19 (right_mirror)
            (14, [(0.6, 0.5), (0.8, 0.5), (0.7, 0.8)]),  # front_right_door -> 11 (front_left_door)
            (16, [(0.4, 0.1), (0.6, 0.1), (0.5, 0.3)]),  # hood -> unchanged 16
        ]
        flipped = flip_horizontal_polygons(anns, swap_map=CARPARTS_FLIP_SWAP)
        self.assertEqual([cls_id for cls_id, _ in flipped], [19, 11, 16])
        self.assertAlmostEqual(flipped[0][1][0][0], 0.7, places=5)
        self.assertAlmostEqual(flipped[0][1][2][0], 0.9, places=5)

        serialized = format_yolo_seg_text(flipped)
        reparsed = parse_yolo_seg_text(serialized)
        self.assertEqual(len(reparsed), 3)
        self.assertEqual(reparsed[0][0], 19)

    def test_polygon_rotation_matches_pil_image_rotation(self) -> None:
        w, h = 200, 200
        poly = [(0.25, 0.30), (0.65, 0.30), (0.65, 0.50), (0.25, 0.50)]
        mask = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask).polygon([(x * w, y * h) for x, y in poly], fill=255)

        angle = 7.5
        rot_img = mask.rotate(angle, resample=Image.Resampling.NEAREST, expand=False)
        rot_anns = rotate_polygons([(0, poly)], angle_deg=angle, width=w, height=h)

        poly_mask = Image.new("L", (w, h), 0)
        ImageDraw.Draw(poly_mask).polygon([(x * w, y * h) for x, y in rot_anns[0][1]], fill=255)

        a = np.asarray(rot_img) > 127
        b = np.asarray(poly_mask) > 127
        iou = float(np.logical_and(a, b).sum()) / float(np.logical_or(a, b).sum())
        self.assertGreater(iou, 0.95)


class TestDeduplicationAndPipelines(unittest.TestCase):
    def test_cluster_near_duplicates(self) -> None:
        # 0 & 1 share MD5; 2 is Hamming distance 2 from 0; 3 is completely distinct
        md5s = ["aaa", "aaa", "bbb", "ccc"]
        phashes = [0x0000000000000000, 0x0000000000000000, 0x0000000000000003, 0xFFFFFFFFFFFFFFFF]
        clusters = cluster_near_duplicates(phashes=phashes, md5s=md5s, max_hamming=4)
        cluster_sets = [set(g) for g in clusters]
        self.assertIn({0, 1, 2}, cluster_sets)
        self.assertIn({3}, cluster_sets)

    def test_fraud_public_vs_synthetic_separation(self) -> None:
        sample = pd.DataFrame(
            [
                {
                    "Age": 0,
                    "AgeOfPolicyHolder": "16 to 17",
                    "Days_Policy_Accident": "more than 30",
                    "Days_Policy_Claim": "8 to 15",
                    "PastNumberOfClaims": "1",
                    "VehiclePrice": "20000 to 29000",
                    "AgeOfVehicle": "3 years",
                    "NumberOfCars": "1 vehicle",
                    "NumberOfSuppliments": "none",
                    "AddressChange_Claim": "no change",
                    "PoliceReportFiled": "Yes",
                    "WitnessPresent": "No",
                    "Fault": "Policy Holder",
                    "FraudFound_P": 1,
                }
            ]
        )
        pub = _engineer_public_features(sample)
        self.assertEqual(int(pub["age_was_zero"].iloc[0]), 1)
        self.assertAlmostEqual(float(pub["age_cleaned"].iloc[0]), 16.5)
        self.assertFalse(any(c.startswith("synth_") for c in pub.columns))

        syn = _add_synthetic_features(pub, seed=42)
        self.assertTrue(any(c.startswith("synth_") for c in syn.columns))

    def test_resolve_data_yaml(self) -> None:
        dmg_yaml = resolve_data_yaml("damage")
        self.assertTrue(dmg_yaml.endswith("cardd_yolo\\data.yaml") or dmg_yaml.endswith("cardd_yolo/data.yaml"))
        parts_yaml = resolve_data_yaml("parts")
        self.assertTrue(parts_yaml == "carparts-seg.yaml" or parts_yaml.endswith("data.yaml"))


if __name__ == "__main__":
    unittest.main()
