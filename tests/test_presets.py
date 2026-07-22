import unittest
from upscale_video import SHARPEN_PRESETS


class TestPresets(unittest.TestCase):
    def test_sharpen_keys(self):
        self.assertEqual(set(SHARPEN_PRESETS.keys()), {'off', 'low', 'medium', 'high'})
