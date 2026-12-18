"""One synthetic image, no model weights or service required."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
try:
    import defusedxml
    import numpy
    import PIL
    import resvg_py
    import vtracer
except ImportError:
    raise unittest.SkipTest("Requires the optional Studio media environment")

import media_logo as logo
from media_anionex import restore_canvas
from io import BytesIO
from PIL import Image


class LogoTests(unittest.TestCase):
    def test_recover_letterbox_only_when_input_alpha_matches(self):
        foreground='<rect x="20" y="35" width="60" height="30" fill="#11374D"/>'
        background='<rect x="0" y="25" width="100" height="50" fill="#fff"/>'
        generated='<svg width="100" height="100">'+background+foreground+'</svg>'
        source='<svg width="100" height="50" viewBox="0 25 100 50">'+foreground+'</svg>'
        with Image.open(BytesIO(logo.svg.preview(source))) as original:
            corrected,changed=restore_canvas(generated,original)
            self.assertTrue(changed)
            self.assertEqual(logo.svg.preview(corrected),logo.svg.preview(source))
            for other in (generated.replace('#fff','#aaa'), generated.replace('x="20"','x="5"'),
                          generated.replace('height="50"','height="55"'),source):
                self.assertFalse(restore_canvas(other,original)[1])
            self.assertFalse(restore_canvas(generated,original.convert('RGB'))[1])
            with self.assertRaises(ValueError):
                restore_canvas(generated.replace('<rect','<script'),original)

    @classmethod
    def setUpClass(cls):
        cls.png = logo.fixture()

    def score(self, source):
        candidate = Mock(spec=Path)
        candidate.stat.return_value.st_size = len(source)
        if isinstance(source, str):
            candidate.suffix = ".svg"
            candidate.read_text.return_value = source
        else:
            candidate.suffix = ".png"
            candidate.read_bytes.return_value = source
        return logo.measure(self.png, candidate)

    def test_original(self):
        score = self.score(logo.LOGO)
        self.assertTrue(score["aspect_preserved"])
        self.assertEqual(score["arrow_direction"], "right")
        self.assertEqual(score["ink_iou"], 1)
        self.assertEqual(score["transparent_background_fraction"], 1)
        self.assertEqual(score["editability"]["exact_editable_labels"], ["IN", "OUT"])
        self.assertTrue(all(score["editability"]["single_object_choices"].values()))
        raster = self.score(self.png)
        self.assertIsNone(raster["editability"])
        self.assertEqual(raster["alpha_iou"], 1)

    def test_reversed_arrow_and_missing_arrow(self):
        left = logo.LOGO.replace('<path ', '<path transform="translate(452 0) scale(-1 1)" ')
        self.assertEqual(self.score(left)["arrow_direction"], "left")
        absent = logo.LOGO.replace('<path ', '<path opacity="0" ')
        self.assertEqual(self.score(absent)["arrow_direction"], "uncertain")

    def test_flattened_white_and_wrong_aspect(self):
        opaque = logo.LOGO.replace('<text id="in"', '<rect width="512" height="256" fill="white"/><text id="in"')
        score = self.score(opaque)
        self.assertEqual(score["transparent_background_fraction"], 0)
        self.assertLess(score["alpha_iou"], .25)
        self.assertGreater(score["ink_iou"], .99)
        self.assertFalse(self.score(logo.LOGO.replace('width="512"', 'width="256"'))["aspect_preserved"])

    def test_hidden_metadata_and_wrong_label(self):
        changed = logo.LOGO.replace('id="in"', 'opacity="0" id="in"').replace(">OUT<", "><title>OUT</title>0UT<")
        self.assertEqual(self.score(changed)["editability"]["exact_editable_labels"], [])

    def test_vtracer_outlines(self):
        score = self.score(logo.svg.vectorize(self.png, {}))
        self.assertEqual(score["arrow_direction"], "right")
        self.assertGreater(score["ink_iou"], .94)
        edit = score["editability"]
        self.assertEqual(edit["exact_editable_labels"], [])
        self.assertTrue(edit["single_object_choices"]["arrow"])
        self.assertGreater(min(edit["independent_ink_coverage"].values()), .95)

    def test_unsafe_candidate(self):
        with self.assertRaises(ValueError):
            self.score(logo.LOGO.replace("</svg>", "<script>alert(1)</script></svg>"))


if __name__ == "__main__":
    unittest.main()
