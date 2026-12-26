"""Regression: PortAudio stream stop must not deadlock with the audio callback lock."""

from __future__ import annotations

import threading
import time
import unittest
from unittest.mock import MagicMock

from stt_service import VoiceActivitySTT


class _FakeStream:
    def __init__(self, stt: VoiceActivitySTT) -> None:
        self.stt = stt
        self.stopped = False
        self.closed = False
        self._callback_holding_lock = threading.Event()
        self._allow_finish = threading.Event()

    def start(self) -> None:
        return None

    def stop(self) -> None:
        # Simulate PortAudio: stop() waits until the current callback returns.
        # If stop() is invoked while holding the same lock the callback needs,
        # this wait never ends → UI freeze.
        deadline = time.monotonic() + 1.0
        while self.stt.lock._is_owned():  # type: ignore[attr-defined]
            if time.monotonic() > deadline:
                raise TimeoutError("deadlock: stream.stop() called while callback lock is held")
            time.sleep(0.001)
        self.stopped = True

    def close(self) -> None:
        self.closed = True


class SttStreamShutdownTests(unittest.TestCase):
    def test_close_stream_does_not_hold_callback_lock(self) -> None:
        stt = VoiceActivitySTT(on_transcript=lambda _t: None)
        fake = _FakeStream(stt)
        stt.stream = fake
        # Holding the lock while closing must not be required; stop() probes ownership.
        stt._close_stream()
        self.assertTrue(fake.stopped)
        self.assertTrue(fake.closed)
        self.assertIsNone(stt.stream)

    def test_stop_from_other_thread_while_callback_runs(self) -> None:
        stt = VoiceActivitySTT(on_transcript=lambda _t: None)
        fake = _FakeStream(stt)
        stt.stream = fake
        stt.running = True
        stt.mode = "listen"
        errors: list[BaseException] = []

        def callback_side() -> None:
            try:
                with stt.lock:
                    # Callback holds the lock briefly; stop() must still complete.
                    time.sleep(0.05)
            except BaseException as error:  # pragma: no cover
                errors.append(error)

        def stopper() -> None:
            try:
                time.sleep(0.01)
                stt.stop()
            except BaseException as error:
                errors.append(error)

        threads = [
            threading.Thread(target=callback_side),
            threading.Thread(target=stopper),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=2.0)
            self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertFalse(stt.running)
        self.assertTrue(fake.stopped)

    def test_stop_invalidates_session_so_transcript_is_dropped(self) -> None:
        received: list[str] = []
        stt = VoiceActivitySTT(on_transcript=received.append)
        stt._session = 7
        stt.running = True
        stt.mode = "listen"
        stt.stop()
        self.assertNotEqual(stt._session, 7)
        self.assertFalse(stt._session_live(7))
        self.assertEqual(received, [])

    def test_audio_callback_never_raises(self) -> None:
        stt = VoiceActivitySTT(
            on_transcript=lambda _t: None,
            on_level=MagicMock(side_effect=RuntimeError("boom")),
        )
        stt.running = True
        stt.mode = "listen"
        import numpy as np

        stt._audio_callback(np.zeros((512, 1), dtype=np.float32))

    def test_stop_joins_worker_before_returning(self) -> None:
        stt = VoiceActivitySTT(on_transcript=lambda _t: None)
        released = threading.Event()
        finished = threading.Event()

        def worker() -> None:
            released.wait(timeout=2.0)
            time.sleep(0.05)
            finished.set()

        thread = threading.Thread(target=worker, name="jarvis-vad-stt-test", daemon=True)
        stt._worker = thread
        stt.running = True
        stt.mode = "listen"
        stt.stream = _FakeStream(stt)
        thread.start()
        released.set()
        stt.stop()
        self.assertTrue(finished.is_set())
        self.assertFalse(thread.is_alive())
        self.assertIsNone(stt._worker)
        self.assertIsNone(stt.stream)

    def test_start_after_stop_does_not_overlap_workers(self) -> None:
        stt = VoiceActivitySTT(on_transcript=lambda _t: None)
        seen: list[int] = []

        def fake_record(session: int) -> None:
            seen.append(session)
            while stt._session_live(session):
                time.sleep(0.01)

        stt._record = fake_record  # type: ignore[method-assign]
        stt.start()
        first = stt._worker
        self.assertIsNotNone(first)
        assert first is not None
        stt.stop()
        self.assertFalse(first.is_alive())
        stt._record = fake_record  # type: ignore[method-assign]
        stt.start()
        second = stt._worker
        self.assertIsNotNone(second)
        assert second is not None
        self.assertIsNot(first, second)
        self.assertEqual(len(seen), 2)
        stt.stop()


if __name__ == "__main__":
    unittest.main()
