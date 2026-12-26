"""Regression tests for buffered callback PCM playback (underrun + EOS fixes)."""

from __future__ import annotations

import asyncio
import threading
import time
import unittest
from typing import Any
from unittest.mock import MagicMock

import numpy as np

from pcm_player import CallbackPcmPlayer, PcmRingBuffer


class FakeCallbackFlags:
    def __init__(self, output_underflow: bool = False) -> None:
        self.output_underflow = output_underflow

    def __bool__(self) -> bool:
        return self.output_underflow

    def __str__(self) -> str:
        return "output underflow" if self.output_underflow else ""


class FakeOutputStream:
    """Deterministic stand-in for sounddevice.OutputStream."""

    instances: list[FakeOutputStream] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.callback = kwargs["callback"]
        self.blocksize = int(kwargs.get("blocksize") or 1024)
        self.channels = int(kwargs.get("channels") or 1)
        self.samplerate = kwargs.get("samplerate")
        self.active = False
        self.closed = False
        self.pumped: list[np.ndarray] = []
        FakeOutputStream.instances.append(self)

    def start(self) -> None:
        self.active = True

    def stop(self) -> None:
        self.active = False

    def close(self) -> None:
        self.active = False
        self.closed = True

    def pump(self, frames: int | None = None, *, status: Any = None) -> np.ndarray:
        frames = int(frames or self.blocksize)
        out = np.full((frames, self.channels), 0.42, dtype=np.float32)
        self.callback(out, frames, None, status)
        self.pumped.append(out.copy())
        return out


def _tone(n: int, freq: float = 440.0, sr: int = 24000, amp: float = 0.25) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / float(sr)
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def _drain(player: CallbackPcmPlayer, stream: FakeOutputStream, limit: int = 200) -> None:
    for _ in range(limit):
        if player.is_drained():
            return
        stream.pump(stream.blocksize)
    raise AssertionError("player did not drain")


class QueuedSecondsPropertyTests(unittest.TestCase):
    def test_queued_seconds_is_float_comparable(self) -> None:
        """Soft-flush ring gate must compare seconds, not the unbound method."""
        player = CallbackPcmPlayer(
            samplerate=24000,
            blocksize=1024,
            channels=1,
            stream_factory=lambda **kw: FakeOutputStream(**kw),
        )
        player.write_float32(np.zeros(2400, dtype=np.float32))  # 0.1 s
        self.assertIsInstance(player.queued_seconds, float)
        self.assertLessEqual(player.queued_seconds, 0.35)
        self.assertGreater(player.queued_seconds, 0.0)


class PcmRingBufferTests(unittest.TestCase):
    def test_push_pull_preserves_order(self) -> None:
        ring = PcmRingBuffer(16)
        src = np.arange(10, dtype=np.float32)
        self.assertEqual(ring.push(src), 10)
        out = np.empty(10, dtype=np.float32)
        self.assertEqual(ring.pull_into(out), 10)
        np.testing.assert_array_equal(out, src)

    def test_pull_pads_silence_on_shortfall(self) -> None:
        ring = PcmRingBuffer(8)
        ring.push(np.ones(3, dtype=np.float32))
        out = np.ones(6, dtype=np.float32)
        self.assertEqual(ring.pull_into(out), 3)
        np.testing.assert_array_equal(out[:3], np.ones(3, dtype=np.float32))
        np.testing.assert_array_equal(out[3:], np.zeros(3, dtype=np.float32))

    def test_backpressure_never_drops_samples(self) -> None:
        ring = PcmRingBuffer(8)
        ring.push(np.arange(8, dtype=np.float32))
        done = threading.Event()
        result: list[int] = []

        def producer() -> None:
            n = ring.push(np.array([100.0, 101.0], dtype=np.float32), timeout=2.0)
            result.append(n)
            done.set()

        threading.Thread(target=producer, daemon=True).start()
        time.sleep(0.05)
        self.assertFalse(done.is_set())
        out = np.empty(4, dtype=np.float32)
        ring.pull_into(out)
        self.assertTrue(done.wait(1.0))
        self.assertEqual(result, [2])
        out2 = np.empty(6, dtype=np.float32)
        self.assertEqual(ring.pull_into(out2), 6)
        np.testing.assert_array_equal(out2, np.array([4, 5, 6, 7, 100, 101], dtype=np.float32))

    def test_clear_drops_queued_audio(self) -> None:
        ring = PcmRingBuffer(32)
        ring.push(_tone(20))
        ring.clear()
        self.assertEqual(ring.available, 0)


class CallbackPcmPlayerTests(unittest.TestCase):
    def setUp(self) -> None:
        FakeOutputStream.instances.clear()

    def _player(self, **kwargs: Any) -> CallbackPcmPlayer:
        return CallbackPcmPlayer(
            samplerate=24000,
            blocksize=64,
            prebuffer_ms=kwargs.pop("prebuffer_ms", 0),
            capacity_ms=kwargs.pop("capacity_ms", 500),
            tail_blocks=kwargs.pop("tail_blocks", 2),
            stream_factory=FakeOutputStream,
            **kwargs,
        )

    def test_sequential_chunks_play_in_order(self) -> None:
        player = self._player()
        a = np.arange(64, dtype=np.float32)
        b = np.arange(64, 128, dtype=np.float32)
        player.write_float32(a)
        player.write_float32(b)
        stream = FakeOutputStream.instances[-1]
        out1 = stream.pump(64)
        out2 = stream.pump(64)
        np.testing.assert_array_equal(out1[:, 0], a)
        np.testing.assert_array_equal(out2[:, 0], b)
        player.mark_end()
        _drain(player, stream)
        self.assertTrue(player.is_drained())
        player.stop()

    def test_variable_http_delays_during_active_speech(self) -> None:
        player = self._player(prebuffer_ms=0)
        stream_holder: dict[str, FakeOutputStream] = {}

        def factory(**kwargs: Any) -> FakeOutputStream:
            stream_holder["s"] = FakeOutputStream(**kwargs)
            return stream_holder["s"]

        player = CallbackPcmPlayer(
            samplerate=24000,
            blocksize=64,
            prebuffer_ms=0,
            capacity_ms=500,
            tail_blocks=1,
            stream_factory=factory,
        )
        chunk = _tone(64)
        for gap_ms in (100, 200, 350, 500):
            player.write_float32(chunk)
            stream = stream_holder["s"]
            out = stream.pump(64)
            np.testing.assert_allclose(out[:, 0], chunk, atol=1e-6)
            # Producer stall: empty-ring callbacks must not end playback.
            for _ in range(max(1, gap_ms // 3)):
                silent = stream.pump(64)
                np.testing.assert_array_equal(silent[:, 0], np.zeros(64, dtype=np.float32))
            self.assertFalse(player.is_drained())
            self.assertFalse(player.stats().ended)
            self.assertEqual(player.stats().pa_underflows, 0)
        player.mark_end()
        _drain(player, stream_holder["s"])
        player.stop()

    def test_empty_ring_before_eof_does_not_end_playback(self) -> None:
        player = self._player(prebuffer_ms=0, tail_blocks=2)
        player.write_float32(np.ones(80, dtype=np.float32))
        stream = FakeOutputStream.instances[-1]
        stream.pump(64)
        stream.pump(64)  # empties ring mid-utterance
        for _ in range(5):
            stream.pump(64)
            self.assertFalse(player.is_drained())
            self.assertFalse(player.stats().ended)
        # Late final PCM then EOF.
        player.write_float32(np.full(64, 0.25, dtype=np.float32))
        # May need rebuffer if prebuffer>0; here prebuffer=0 so next pump is audible.
        out = stream.pump(64)
        np.testing.assert_allclose(out[:, 0], np.full(64, 0.25, dtype=np.float32))
        player.mark_end()
        _drain(player, stream)
        self.assertTrue(player.is_drained())
        player.stop()

    def test_producer_stall_stays_primed_for_immediate_resume(self) -> None:
        """Fragment/TTFA gaps must not re-apply the onset gate (no artificial chop)."""
        player = self._player(prebuffer_ms=10, tail_blocks=1)  # 240 samples
        player.write_float32(np.ones(300, dtype=np.float32))
        stream = FakeOutputStream.instances[-1]
        stream.pump(64)
        self.assertTrue(player.stats().primed)
        while player.ring.available > 0:
            stream.pump(64)
        # Empty ring during active speech — stay primed.
        stream.pump(64)
        self.assertTrue(player.stats().primed)
        self.assertGreater(player.stats().app_underruns, 0)
        self.assertEqual(player.stats().rebuffer_count, 0)
        # Next fragment resumes on the very next callback (no second 90 ms gate).
        player.write_float32(np.full(64, 0.5, dtype=np.float32))
        audible = stream.pump(64)
        self.assertTrue(np.all(audible[:, 0] == 0.5))
        player.mark_end()
        _drain(player, stream)
        player.stop()

    def test_back_to_back_fragments_no_inserted_silence(self) -> None:
        player = self._player(prebuffer_ms=0, tail_blocks=1, capture_max_samples=10_000)
        parts = [np.full(96, amp, dtype=np.float32) for amp in (0.1, 0.2, 0.3, 0.4, 0.5)]
        for part in parts:
            player.write_float32(part)
        stream = FakeOutputStream.instances[-1]
        player.mark_end()
        _drain(player, stream)
        cap = player.capture_copy()
        expected = np.concatenate(parts)
        np.testing.assert_array_equal(cap[: expected.size], expected)
        # No interior silence: every sample until expected.size is non-zero here.
        self.assertTrue(np.all(cap[: expected.size] != 0.0))
        player.stop()

    def test_final_pcm_immediately_before_eof(self) -> None:
        player = self._player(prebuffer_ms=0, tail_blocks=2)
        player.write_float32(np.arange(100, dtype=np.float32))
        stream = FakeOutputStream.instances[-1]
        got: list[float] = []
        while len(got) < 100:
            need = min(64, 100 - len(got))
            got.extend(stream.pump(need)[:need, 0].tolist())
        # Final tiny chunk then EOF in the same breath.
        tail = np.array([7.0, 8.0, 9.0], dtype=np.float32)
        player.write_float32(tail)
        player.mark_end()
        out = stream.pump(64)
        np.testing.assert_array_equal(out[:3, 0], tail)
        _drain(player, stream)
        self.assertEqual(player.stats().samples_pushed, 103)
        self.assertEqual(player.stats().samples_played, 103)
        player.stop()

    def test_final_pcm_in_several_small_chunks(self) -> None:
        player = self._player(prebuffer_ms=0, tail_blocks=1)
        stream = None
        for value in (1.0, 2.0, 3.0, 4.0):
            player.write_float32(np.full(16, value, dtype=np.float32))
            stream = FakeOutputStream.instances[-1]
        assert stream is not None
        player.mark_end()
        collected: list[float] = []
        while not player.is_drained():
            block = stream.pump(16)
            collected.extend(block[:, 0].tolist())
            if len(collected) > 200:
                break
        speech = [x for x in collected if x != 0.0]
        self.assertEqual(speech, [1.0] * 16 + [2.0] * 16 + [3.0] * 16 + [4.0] * 16)
        player.stop()

    def test_no_premature_drain_without_mark_end(self) -> None:
        player = self._player(prebuffer_ms=0, tail_blocks=0)
        player.write_float32(np.ones(32, dtype=np.float32))
        stream = FakeOutputStream.instances[-1]
        stream.pump(64)  # plays 32 + silence pad
        self.assertFalse(player.is_drained())
        player.mark_end()
        # tail_blocks=0 → presented immediately on empty+ended
        stream.pump(64)
        self.assertTrue(player.is_drained())
        player.stop()

    def test_callback_output_matches_input_plus_explicit_silence(self) -> None:
        player = self._player(prebuffer_ms=0, tail_blocks=1, capture_max_samples=10_000)
        src = np.arange(130, dtype=np.float32)
        player.write_float32(src)
        stream = FakeOutputStream.instances[-1]
        player.mark_end()
        _drain(player, stream)
        cap = player.capture_copy()
        # Leading speech equals src; trailing may be silence from partial block + tail.
        np.testing.assert_array_equal(cap[:130], src)
        self.assertTrue(np.all(cap[130:] == 0.0))
        player.stop()

    def test_cancel_clears_queued_audio(self) -> None:
        player = self._player()
        player.write_float32(np.ones(200, dtype=np.float32))
        stream = FakeOutputStream.instances[-1]
        player.clear()
        out = stream.pump(64)
        np.testing.assert_array_equal(out[:, 0], np.zeros(64, dtype=np.float32))
        self.assertTrue(player.is_drained())
        player.stop()

    def test_previous_utterance_does_not_leak_after_clear(self) -> None:
        player = self._player(prebuffer_ms=0)
        player.write_float32(np.full(128, 0.9, dtype=np.float32))
        player.clear()
        player.write_float32(np.full(64, 0.1, dtype=np.float32))
        stream = FakeOutputStream.instances[-1]
        out = stream.pump(64)
        np.testing.assert_allclose(out[:, 0], np.full(64, 0.1, dtype=np.float32))
        player.stop()

    def test_consecutive_utterances_with_variable_pauses(self) -> None:
        player = self._player(prebuffer_ms=0, tail_blocks=1)
        stream = None
        for amp in (0.2, 0.4, 0.6):
            player.write_float32(np.full(96, amp, dtype=np.float32))
            stream = FakeOutputStream.instances[-1]
            assert stream is not None
            out = np.concatenate([stream.pump(64)[:, 0], stream.pump(32)[:, 0]])
            np.testing.assert_allclose(out, np.full(96, amp, dtype=np.float32))
            # Pause between utterances — silence, not EOF.
            gap = stream.pump(64)
            np.testing.assert_array_equal(gap[:, 0], np.zeros(64, dtype=np.float32))
            self.assertFalse(player.is_drained())
        player.mark_end()
        _drain(player, stream)  # type: ignore[arg-type]
        player.stop()

    def test_repeated_start_stop_cycles(self) -> None:
        for _ in range(5):
            player = self._player(prebuffer_ms=0, tail_blocks=1)
            player.write_float32(_tone(128))
            stream = FakeOutputStream.instances[-1]
            stream.pump(64)
            player.mark_end()
            _drain(player, stream)
            player.stop()
            self.assertTrue(stream.closed or not stream.active)

    def test_shutdown_while_active_drops_tail(self) -> None:
        player = self._player()
        player.write_float32(np.ones(500, dtype=np.float32))
        stream = FakeOutputStream.instances[-1]
        stream.pump(64)
        player.stop()
        self.assertTrue(player.is_drained())
        self.assertEqual(player.ring.available, 0)

    def test_callback_does_not_block_on_full_ring(self) -> None:
        import inspect

        src = inspect.getsource(CallbackPcmPlayer._callback)
        self.assertNotIn(".wait(", src)
        self.assertNotIn("time.sleep", src)
        self.assertNotIn("print(", src)

        player = self._player(capacity_ms=5, prebuffer_ms=0)
        player.start()
        stream = FakeOutputStream.instances[-1]
        player.write_float32(np.ones(100, dtype=np.float32), timeout=1.0)
        started = threading.Event()
        finished = threading.Event()

        def blocked_push() -> None:
            started.set()
            player.write_float32(np.ones(80, dtype=np.float32), timeout=2.0)
            finished.set()

        threading.Thread(target=blocked_push, daemon=True).start()
        self.assertTrue(started.wait(1.0))
        time.sleep(0.02)
        t0 = time.perf_counter()
        stream.pump(64)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(elapsed_ms, 50.0)
        stream.pump(64)
        self.assertTrue(finished.wait(2.0))
        player.stop()

    def test_onset_prebuffer_gate(self) -> None:
        player = CallbackPcmPlayer(
            samplerate=24000,
            blocksize=64,
            prebuffer_ms=10,
            capacity_ms=500,
            tail_blocks=1,
            stream_factory=FakeOutputStream,
        )
        player.write_float32(np.ones(100, dtype=np.float32))
        stream = FakeOutputStream.instances[-1]
        silent = stream.pump(64)
        np.testing.assert_array_equal(silent[:, 0], np.zeros(64, dtype=np.float32))
        self.assertFalse(player.stats().primed)
        player.write_float32(np.ones(200, dtype=np.float32))
        audible = stream.pump(64)
        self.assertTrue(np.all(audible[:, 0] == 1.0))
        self.assertTrue(player.stats().primed)
        player.stop()

    def test_device_tail_required_before_presented(self) -> None:
        player = self._player(prebuffer_ms=0, tail_blocks=3)
        player.write_float32(np.ones(32, dtype=np.float32))
        stream = FakeOutputStream.instances[-1]
        player.mark_end()
        stream.pump(64)  # empties ring, arms tail_remaining=3
        self.assertFalse(player.is_drained())
        stream.pump(64)  # tail 3→2
        self.assertFalse(player.is_drained())
        stream.pump(64)  # tail 2→1
        self.assertFalse(player.is_drained())
        stream.pump(64)  # tail 1→0 → presented
        self.assertTrue(player.is_drained())
        player.stop()


class QwenPlayerIdleTests(unittest.IsolatedAsyncioTestCase):
    async def test_idle_waits_for_drain_then_stops_player(self) -> None:
        from qwen_tts_service import QwenTTSService
        import qwen_tts_service as qmod

        FakeOutputStream.instances.clear()
        old_hold = qmod._IDLE_HOLD_MS
        qmod._IDLE_HOLD_MS = 30.0
        try:
            service = object.__new__(QwenTTSService)
            service._stopped = False
            service._pending = 0
            service._play_until = 0.0
            service._pcm_lock = threading.Lock()
            service.PCM_RATE = 24000
            service.PCM_PREBUFFER_MS = 0
            service._chunk_grouper = MagicMock(holding=False, buffered=0)
            service.flush_speech_chunks = MagicMock(return_value=False)
            service._pcm_player = CallbackPcmPlayer(
                samplerate=24000,
                blocksize=64,
                prebuffer_ms=0,
                capacity_ms=500,
                tail_blocks=1,
                stream_factory=FakeOutputStream,
            )
            service._pcm_player.write_float32(np.ones(80, dtype=np.float32))
            events: list[tuple[str, int | None]] = []
            service._emit = lambda status, request_id=None: events.append((status, request_id))
            service._level = lambda _level: None
            service._loop = asyncio.get_running_loop()

            stream = FakeOutputStream.instances[-1]

            async def pump() -> None:
                # Hold runs first (no mark_end yet); keep pumping throughout.
                for _ in range(40):
                    stream.pump(64)
                    await asyncio.sleep(0.01)

            pump_task = asyncio.create_task(pump())
            await service._idle_when_finished(7)
            await pump_task
            self.assertIn(("TTS_IDLE", 7), events)
            self.assertIsNone(service._pcm_player)
        finally:
            qmod._IDLE_HOLD_MS = old_hold

    async def test_idle_hold_aborts_when_new_fragment_arrives(self) -> None:
        from qwen_tts_service import QwenTTSService
        import qwen_tts_service as qmod

        FakeOutputStream.instances.clear()
        old_hold = qmod._IDLE_HOLD_MS
        qmod._IDLE_HOLD_MS = 200.0
        try:
            service = object.__new__(QwenTTSService)
            service._stopped = False
            service._pending = 0
            service._play_until = 0.0
            service._pcm_lock = threading.Lock()
            service.PCM_RATE = 24000
            service.PCM_PREBUFFER_MS = 0
            service._chunk_grouper = MagicMock(holding=False, buffered=0)
            service.flush_speech_chunks = MagicMock(return_value=False)
            service._pcm_player = CallbackPcmPlayer(
                samplerate=24000,
                blocksize=64,
                prebuffer_ms=0,
                capacity_ms=500,
                tail_blocks=0,
                stream_factory=FakeOutputStream,
            )
            service._pcm_player.write_float32(np.ones(32, dtype=np.float32))
            events: list[tuple[str, int | None]] = []
            service._emit = lambda status, request_id=None: events.append((status, request_id))
            service._level = lambda _level: None
            service._loop = asyncio.get_running_loop()

            async def late_fragment() -> None:
                await asyncio.sleep(0.05)
                service._pending = 1  # simulate enqueue during hold — before mark_end

            frag = asyncio.create_task(late_fragment())
            await service._idle_when_finished(9)
            await frag
            self.assertNotIn(("TTS_IDLE", 9), events)
            self.assertIsNotNone(service._pcm_player)
            # mark_end must not have been applied (fragment still welcome).
            self.assertFalse(service._pcm_player.stats().ended)
        finally:
            qmod._IDLE_HOLD_MS = old_hold


if __name__ == "__main__":
    unittest.main()
