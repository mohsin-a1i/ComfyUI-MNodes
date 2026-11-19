"""Crop and model-grid geometry without media files."""

from support import MediaTestCase
from mnodes_test.media.geometry import geometry, minimax_crop, outpaint_geometry


class GeometryTests(MediaTestCase):
    def test_format_alignment_and_pixel_target(self):
        for format in ("none", "minimax", "qwen image 2.1"):
            size = geometry(1920, 1080, (0, 0, 1, 1), 1, format)
            self.assertLess(abs(size["width"] * size["height"] - 1_000_000), 60_000)
            if format != "none":
                self.assertEqual((size["width"] % 32, size["height"] % 32), (0, 0))

    def test_outpaint_crops_source_and_adds_aligned_borders(self):
        self.assertEqual(minimax_crop(70, 50), (3, 9, 64, 32))
        self.assertEqual(outpaint_geometry(70, 50, 32, 64, 0, 32),
                         {"crop": (3, 9, 64, 32), "width": 96, "height": 128})
        with self.assertRaises(ValueError):
            outpaint_geometry(70, 50, 16, 0, 0, 0)
