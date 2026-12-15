# Copyright © 2026 Apple Inc.

import unittest

from mlx_lm.share import format_bw


class TestShare(unittest.TestCase):

    def test_format_bw(self):
        self.assertEqual(format_bw(25e9), "25.00 GB/s")
        self.assertEqual(format_bw(1.5e9), "1.50 GB/s")
        self.assertEqual(format_bw(150e6), "150.00 MB/s")
        self.assertEqual(format_bw(2.5e3), "2.50 KB/s")
        self.assertEqual(format_bw(5), "5.00 B/s")


if __name__ == "__main__":
    unittest.main()
