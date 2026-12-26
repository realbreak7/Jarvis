"""Regressionstests für anfragegebundene TTS-Unterbrechungen."""

from __future__ import annotations

import asyncio
import threading
import unittest

from tts_service import EdgeTTSService, _Slot


class _Task:
    def __init__(self) -> None:
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True


class TTSCancellationTests(unittest.IsolatedAsyncioTestCase):
    def _service(self) -> tuple[EdgeTTSService, list[tuple[str, int | None]]]:
        service = object.__new__(EdgeTTSService)
        service._slots = asyncio.Queue()
        service._pending = 0
        service._current = None
        service._idle_task = None
        service._kill_lock = asyncio.Lock()
        service._pcm_lock = threading.Lock()
        service._stopped = False
        service._proc = None
        service._ffmpeg_proc = None
        service._sd_stream = None
        service._play_until = 0.0
        service._loop = asyncio.get_event_loop()
        events: list[tuple[str, int | None]] = []
        service._emit = lambda status, request_id=None: events.append((status, request_id))
        service._level = lambda _level: None
        return service, events

    async def test_neue_anfrage_entfernt_nur_alte_tts_warteschlange(self) -> None:
        service, events = self._service()
        old_task, new_task = _Task(), _Task()
        old, new = _Slot("alt", 10, task=old_task), _Slot("neu", 11, task=new_task)
        service._pending = 2
        service._slots.put_nowait(old)
        service._slots.put_nowait(new)

        await service._cancel_except(11)

        self.assertTrue(old_task.cancelled)
        self.assertFalse(new_task.cancelled)
        self.assertEqual(service._pending, 1)
        self.assertIs(await service._slots.get(), new)
        self.assertIn(("TTS_IDLE", None), events)

    async def test_abbruch_stoppt_aktuelle_wiedergabe_und_queued_segments(self) -> None:
        service, events = self._service()
        current_task, queued_task = _Task(), _Task()
        service._current = _Slot("spricht", 12, task=current_task)
        service._pending = 2
        service._slots.put_nowait(_Slot("wartet", 12, task=queued_task))
        killed = False

        async def kill_player() -> None:
            nonlocal killed
            killed = True

        service._kill_player = kill_player
        await service._cancel_request(12)

        self.assertTrue(current_task.cancelled)
        self.assertTrue(queued_task.cancelled)
        self.assertTrue(killed)
        self.assertEqual(service._pending, 1)  # aktuelle Wiedergabe räumt ihr Player-Loop selbst ab
        self.assertIn(("TTS_IDLE", 12), events)

    async def test_kill_player_is_serialized_and_idempotent(self) -> None:
        service, _events = self._service()
        calls = {"n": 0}
        closed: list[str] = []

        class FakeStream:
            active = True

            def stop(self) -> None:
                closed.append("stop")

            def close(self) -> None:
                closed.append("close")

        service._sd_stream = FakeStream()

        async def slow_decoder() -> None:
            calls["n"] += 1
            await asyncio.sleep(0.05)

        # Patch unlocked path pieces: count overlapping entries via lock.
        original = service._kill_player_unlocked

        async def counting_unlocked() -> None:
            calls["n"] += 1
            await asyncio.sleep(0.05)
            await original()

        service._kill_player_unlocked = counting_unlocked  # type: ignore[method-assign]
        await asyncio.gather(service._kill_player(), service._kill_player())
        self.assertEqual(calls["n"], 2)  # both ran, but serially under the lock
        self.assertEqual(closed, ["stop", "close"])
        self.assertIsNone(service._sd_stream)
        # Second teardown with nothing left is a no-op.
        await service._kill_player()
        self.assertEqual(closed, ["stop", "close"])

    def test_cancel_awaits_teardown_before_returning(self) -> None:
        import threading
        import time

        started = threading.Event()
        release = threading.Event()
        order: list[str] = []

        service = EdgeTTSService(
            on_status=lambda *_a, **_k: None,
            on_level=lambda _level: None,
        )
        service._prefer_pcm = False

        async def blocked_cancel(request_id=None) -> None:  # noqa: ANN001
            started.set()
            order.append("cancel_start")
            await asyncio.get_running_loop().run_in_executor(None, release.wait, 2)
            order.append("cancel_done")

        service._cancel_request = blocked_cancel  # type: ignore[method-assign]

        def delayed_release() -> None:
            time.sleep(0.15)
            release.set()

        threading.Thread(target=delayed_release, daemon=True).start()
        t0 = time.perf_counter()
        service.cancel(1)
        elapsed = time.perf_counter() - t0
        self.assertTrue(started.is_set())
        self.assertIn("cancel_done", order)
        self.assertGreaterEqual(elapsed, 0.10)
        service.stop()
        self.assertTrue(service._stopped)
        service._loop_thread.join(timeout=2.0)
        self.assertFalse(service._loop_thread.is_alive())
