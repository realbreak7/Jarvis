"""Fast llama-server argv must enable Jinja for native tool_calls."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from llama_manager import build_server_cmd
from tests.test_llama_manager import _cfg


class LlamaFastJinjaTests(unittest.TestCase):
    def test_fast_cmd_includes_jinja(self) -> None:
        with TemporaryDirectory() as raw:
            cfg = _cfg(Path(raw))
            fast_cmd = build_server_cmd(cfg.bin, cfg.fast, cfg.host, cfg.port)
            self.assertIn("--jinja", fast_cmd)
            self.assertIn("-ngl", fast_cmd)
            self.assertEqual(fast_cmd[fast_cmd.index("-ngl") + 1], "99")


if __name__ == "__main__":
    unittest.main()