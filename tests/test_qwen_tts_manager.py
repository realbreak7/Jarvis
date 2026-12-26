"""Unit tests for owned Qwen TTS server manager (no real GPU spawn)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from qwen_tts_manager import QwenTTSConfig, QwenTTSServerManager


def _cfg(tmp: Path, *, mode: str = "base_clone") -> QwenTTSConfig:
    bin_path = tmp / "tts-server"
    bin_path.write_text("#!/bin/true\n", encoding="utf-8")
    bin_path.chmod(0o755)
    model = tmp / "talker.gguf"
    codec = tmp / "codec.gguf"
    ref_wav = tmp / "ref.wav"
    ref_txt = tmp / "ref.txt"
    model.write_bytes(b"x")
    codec.write_bytes(b"y")
    ref_wav.write_bytes(b"RIFF")
    ref_txt.write_text("Eins. Zwei. Drei.\n", encoding="utf-8")
    return QwenTTSConfig(
        bin=bin_path,
        model=model,
        codec=codec,
        host="127.0.0.1",
        port=18095,
        ready_timeout=2.0,
        min_free_mib=1024.0,
        instruct="test instruct",
        alias="test-alias",
        mode=mode,
        voice_name="jarvis",
        ref_wav=ref_wav,
        ref_text_path=ref_txt,
    )


class QwenTTSManagerTests(unittest.TestCase):
    def test_assert_files_missing_model(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            cfg = _cfg(Path(raw))
            cfg.model.unlink()
            mgr = QwenTTSServerManager(cfg)
            with self.assertRaises(RuntimeError) as ctx:
                mgr.assert_files()
            self.assertIn("Modell", str(ctx.exception))

    def test_ensure_vram_margin_blocks_low_free(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            mgr = QwenTTSServerManager(_cfg(Path(raw)))
            with patch("qwen_tts_manager.nvidia_free_mib", return_value=500.0):
                with self.assertRaises(RuntimeError) as ctx:
                    mgr.ensure_vram_margin()
            self.assertIn("VRAM", str(ctx.exception))

    def test_ensure_vram_margin_allows_enough_free(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            mgr = QwenTTSServerManager(_cfg(Path(raw)))
            with patch("qwen_tts_manager.nvidia_free_mib", return_value=2000.0):
                mgr.ensure_vram_margin()  # no raise

    def test_foreign_port_owner_not_killed(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            cfg = _cfg(Path(raw))
            mgr = QwenTTSServerManager(cfg)
            with (
                patch.object(mgr, "_port_open", return_value=True),
                patch.object(mgr, "_adopt_if_compatible", return_value=None),
                patch.object(mgr, "ensure_vram_margin"),
                patch.object(mgr, "assert_files"),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    mgr.ensure_running()
            self.assertIn("nicht von Jarvis", str(ctx.exception))
            self.assertFalse(mgr.owned)

    def test_adopts_matching_orphan_tts(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            cfg = _cfg(Path(raw))
            mgr = QwenTTSServerManager(cfg)
            with (
                patch.object(mgr, "_port_open", return_value=True),
                patch.object(mgr, "assert_files"),
                patch.object(mgr, "_find_peer_tts_pids", return_value=[51490]),
                patch.object(mgr, "_pid_matches_model", return_value=True),
                patch.object(mgr, "_health_ok", return_value=True),
                patch.object(mgr, "_register_clone_voice"),
                patch.object(mgr, "_spawn") as spawn,
            ):
                result = mgr.ensure_running()
            spawn.assert_not_called()
            self.assertTrue(result.get("adopted"))
            self.assertTrue(mgr.owned)
            self.assertEqual(mgr._process.pid, 51490)  # type: ignore[union-attr]

    def test_stop_owned_ignores_unowned(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            mgr = QwenTTSServerManager(_cfg(Path(raw)))
            proc = MagicMock()
            mgr._owned = False
            mgr._process = proc
            mgr.stop_owned()
            proc.terminate.assert_not_called()
            self.assertIsNone(mgr._process)

    def test_stop_owned_terminates_only_child(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            mgr = QwenTTSServerManager(_cfg(Path(raw)))
            proc = MagicMock()
            proc.poll.return_value = None
            proc.wait.return_value = 0
            mgr._process = proc
            mgr._owned = True
            with (
                patch("qwen_tts_manager.nvidia_used_mib", return_value=9000.0),
                patch.object(mgr, "_port_open", return_value=False),
            ):
                mgr.stop_owned()
            proc.terminate.assert_called_once()
            self.assertFalse(mgr.owned)
            self.assertIsNone(mgr._process)
            self.assertFalse(mgr._voice_registered)

    def test_assert_files_requires_ref_wav_for_clone(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            cfg = _cfg(Path(raw), mode="base_clone")
            cfg.ref_wav.unlink()
            mgr = QwenTTSServerManager(cfg)
            with self.assertRaises(RuntimeError) as ctx:
                mgr.assert_files()
            self.assertIn("Referenzstimme", str(ctx.exception))

    def test_register_clone_voice_posts_wav(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            cfg = _cfg(Path(raw), mode="base_clone")
            mgr = QwenTTSServerManager(cfg)
            captured: dict[str, object] = {}

            class _Resp:
                status = 200

                def read(self) -> bytes:
                    return b'{"name":"jarvis","status":"registered"}'

                def __enter__(self) -> "_Resp":
                    return self

                def __exit__(self, *args: object) -> None:
                    return None

            def fake_urlopen(req: object, timeout: float = 0) -> _Resp:
                captured["url"] = getattr(req, "full_url", None) or getattr(req, "get_full_url", lambda: None)()
                captured["data"] = getattr(req, "data", None)
                return _Resp()

            with patch("qwen_tts_manager.urlopen", side_effect=fake_urlopen):
                mgr._register_clone_voice()
            self.assertTrue(mgr._voice_registered)
            self.assertIn("/v1/audio/voices", str(captured["url"]))
            body = captured["data"]
            assert isinstance(body, (bytes, bytearray))
            import json

            payload = json.loads(body.decode("utf-8"))
            self.assertEqual(payload["name"], "jarvis")
            self.assertIn("wav_b64", payload)
            self.assertTrue(payload["ref_text"])


class DetectLanguageTests(unittest.TestCase):
    def test_german_and_english(self) -> None:
        from qwen_tts_service import detect_tts_language

        self.assertEqual(detect_tts_language("Guten Tag. Ich bin bereit."), "German")
        self.assertEqual(detect_tts_language("Good evening. I am ready."), "English")


if __name__ == "__main__":
    unittest.main()
