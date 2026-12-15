# Copyright © 2026 Apple Inc.

import unittest
from unittest.mock import patch

from mlx_lm import benchmark


class _StopAfterLoad(Exception):
    pass


class TestBenchmark(unittest.TestCase):

    def _load_kwargs(self, argv):
        calls = []

        def fake_load(*args, **kwargs):
            calls.append(kwargs)
            raise _StopAfterLoad

        with patch("mlx_lm.benchmark.load", fake_load), patch("sys.argv", argv):
            with self.assertRaises(_StopAfterLoad):
                benchmark.main()
        return calls[0]

    def test_tokenizer_trust_follows_flag(self):
        argv = ["mlx_lm.benchmark", "--model", "x"]

        kwargs = self._load_kwargs(argv)
        self.assertFalse(kwargs["trust_remote_code"])
        self.assertFalse(kwargs["tokenizer_config"]["trust_remote_code"])

        kwargs = self._load_kwargs(argv + ["--trust-remote-code"])
        self.assertTrue(kwargs["trust_remote_code"])
        self.assertTrue(kwargs["tokenizer_config"]["trust_remote_code"])


if __name__ == "__main__":
    unittest.main()
