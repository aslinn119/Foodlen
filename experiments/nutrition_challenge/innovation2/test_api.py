"""Regression tests for data-free inference, cache invalidation and input validation."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import api


class InferenceTest(unittest.TestCase):
    def setUp(self):
        api._load.cache_clear()

    def test_all_modes(self):
        for mode, (level, joint) in api.MODES.items():
            with self.subTest(mode=mode):
                result = api.from_clip([100, 130, 3, 5, 18], mode)
                json.dumps(result, allow_nan=False)
                self.assertEqual(result["calibration_level"], level)
                self.assertEqual(result["scope"], "joint_five" if joint else "per_field")
                self.assertEqual(tuple(result["fields"]), api.FIELDS)
                for item in result["fields"].values():
                    self.assertLessEqual(0, item["lower"])
                    self.assertLessEqual(item["lower"], item["point"])
                    self.assertLessEqual(item["point"], item["upper"])

    def test_reject_invalid_points(self):
        for points in (
            [],
            [1] * 4,
            [1] * 6,
            [-1] * 5,
            [np.inf] * 5,
            [np.nan] * 5,
            ["0"] * 5,
            [False] * 5,
            [[0] * 5],
        ):
            with self.subTest(points=points), self.assertRaises(ValueError):
                api.from_clip(points)

    def test_reject_unknown_mode_before_loading_image(self):
        with self.assertRaises(ValueError):
            api.predict_rgb("missing.jpg", "J99")

    def test_zero_and_repeated_inputs(self):
        a = api.from_clip([0] * 5)
        self.assertEqual(a, api.from_clip(np.zeros(5)))
        self.assertEqual(api._load.cache_info().misses, 1)

    def test_minimal_bundle_and_changed_threshold(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for filename in (*api.read("lock.json"), "lock.json"):
                shutil.copyfile(api.HERE / filename, root / filename)
            with patch.object(api, "HERE", root):
                api.from_clip([1] * 5)
                path = root / "thresholds.json"
                path.write_text("{}", encoding="utf8")
                with self.assertRaisesRegex(ValueError, "thresholds.json"):
                    api.from_clip([1] * 5)


if __name__ == "__main__":
    unittest.main()
