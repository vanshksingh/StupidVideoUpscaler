import unittest
from upscale_video import build_filter_chain, SHARPEN_PRESETS


class TestFilters(unittest.TestCase):
    def test_lanczos_scale_and_sharpen(self):
        filters, needs_fps = build_filter_chain(1280, 720, 30.0, 1920, 1080, 60.0, use_ai=False, sharpen='low')
        self.assertTrue(needs_fps)
        self.assertIn('scale=1920:1080:flags=lanczos', filters)
        self.assertIn(SHARPEN_PRESETS['low'], filters)
