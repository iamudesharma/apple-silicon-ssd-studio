"""Motion checks on small arrays, with no model or media output."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
try:
    import numpy as np
    import PIL
except ImportError:
    raise unittest.SkipTest("Requires optional media dependencies numpy and Pillow")

from media_motion import measure


class MotionTests(unittest.TestCase):
    @staticmethod
    def scene(dx=0, camera=0):
        im = np.zeros((96, 128, 3), dtype=np.uint8)
        im[:16] = np.random.default_rng(0).integers(0, 200, (16, 128, 1))
        im[40:52, 32+dx:40+dx] = [253, 114, 6]
        return np.roll(im, camera, axis=1)

    def test_boat_relative_to_background(self):
        m = measure(self.scene(dx=3*i, camera=-i) for i in range(5))
        self.assertEqual(m["orange_centroid"]["net_xy_px"], [8, 0])
        self.assertEqual(m["background"]["net_xy_px"], [-4, 0])
        self.assertEqual(m["relative_centroid"]["net_xy_px"], [12, 0])
        self.assertEqual(m["relative_centroid"]["rightward_intervals"], 4)
        self.assertEqual(m["relative_centroid"]["start_xy_px"], [35.5, 45.5])
        self.assertEqual(m["relative_centroid"]["end_xy_px"], [47.5, 45.5])
        self.assertAlmostEqual(m["relative_centroid"]["directness"], 1)
        self.assertFalse(m["warnings"])

    def test_global_motion_only(self):
        m = measure(self.scene(camera=i) for i in range(4))
        self.assertEqual(m["background"]["distance_px"], 3)
        self.assertEqual(m["relative_centroid"]["distance_px"], 0)
        self.assertIsNone(m["relative_centroid"]["directness"])

    def test_motion_reversal_and_flicker(self):
        m = measure([self.scene(), self.scene(5), self.scene()])
        self.assertEqual(m["relative_centroid"]["path_px"], 10)
        self.assertEqual(m["relative_centroid"]["directness"], 0)
        self.assertEqual(m["rgb_net_over_path"], 0)
        self.assertAlmostEqual(m["mean_change_cosine"], -1)

    def test_uniform_ramp_and_static(self):
        a = np.zeros((32, 32, 3), dtype=np.uint8)
        m = measure([a, a + 1, a + 2])
        self.assertAlmostEqual(m["mean_change_cosine"], 1)
        self.assertAlmostEqual(m["rgb_net_over_path"], 1)
        self.assertIsNone(m["orange_centroid"])
        self.assertIsNone(m["background"])
        self.assertIsNone(m["relative_centroid"])
        self.assertTrue(m["warnings"])
        m = measure([a, a, a])
        self.assertIsNone(m["mean_change_cosine"])
        self.assertIsNone(m["rgb_net_over_path"])
        self.assertEqual(m["change_pairs"], 0)

    def test_crop_rejects_distractor(self):
        a, b = self.scene(), self.scene(4)
        b[80:] = [251, 112, 4]
        m = measure([a, b], boat=(10, 20, 100, 55))
        self.assertEqual(m["relative_centroid"]["net_xy_px"], [4, 0])
        self.assertEqual(m["orange_pixels_min_max"], [96, 96])

    def test_invalid_input(self):
        a = self.scene()
        with self.assertRaisesRegex(ValueError, "at least two"):
            measure([a])
        with self.assertRaisesRegex(ValueError, "sizes differ"):
            measure([a, a[:-1]])
        with self.assertRaisesRegex(ValueError, "Crop"):
            measure([a, a], background=(0, 90, 10, 10))


if __name__ == "__main__":
    unittest.main()
