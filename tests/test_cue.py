"""Synthesized wake-word cue tests (no audio hardware)."""

from __future__ import annotations

import asyncio
import logging
import threading

import numpy as np
import pytest

from voxoracle.audio.cue import CUE_DURATION_SECONDS, CuePlayer, synthesize_cue

SAMPLE_RATE = 16000


class FakeOutput:
    """Records playback calls; can be told to fail on start or write."""

    def __init__(self, *, fail_on: str | None = None) -> None:
        self.sample_rate = SAMPLE_RATE
        self.started = 0
        self.writes: list[np.ndarray] = []
        self.threads: list[int] = []
        self._fail_on = fail_on

    def start(self) -> None:
        self.started += 1
        self.threads.append(threading.get_ident())
        if self._fail_on == "start":
            raise OSError("output device gone")

    def write(self, samples: np.ndarray) -> None:
        self.threads.append(threading.get_ident())
        if self._fail_on == "write":
            raise OSError("write failed")
        self.writes.append(samples.copy())

    def stop(self) -> None:
        return None

    def abort(self) -> None:
        return None

    def close(self) -> None:
        return None


class TestSynthesizeCue:
    def test_shape_rate_and_duration(self) -> None:
        samples = synthesize_cue(SAMPLE_RATE)
        assert samples.dtype == np.int16
        assert samples.ndim == 1
        assert samples.size == round(SAMPLE_RATE * CUE_DURATION_SECONDS)
        player = CuePlayer(FakeOutput(), samples, SAMPLE_RATE)
        assert player.duration_seconds == pytest.approx(CUE_DURATION_SECONDS)

        at_24k = synthesize_cue(24000)
        assert at_24k.size == round(24000 * CUE_DURATION_SECONDS)

    def test_has_audio_without_clipping_and_fades_at_ends(self) -> None:
        samples = synthesize_cue(SAMPLE_RATE)
        peak = int(np.max(np.abs(samples.astype(np.int32))))
        assert peak > 0
        assert peak < np.iinfo(np.int16).max  # no clipping
        assert peak <= round(0.25 * np.iinfo(np.int16).max)  # modest gain
        assert int(samples[0]) == 0
        assert int(samples[-1]) == 0

    def test_invalid_sample_rate_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            synthesize_cue(0)
        with pytest.raises(ValueError):
            CuePlayer(FakeOutput(), synthesize_cue(SAMPLE_RATE), 0)


class TestCuePlayer:
    def test_fake_output_receives_samples_and_starts(self) -> None:
        output = FakeOutput()
        samples = synthesize_cue(SAMPLE_RATE)
        player = CuePlayer(output, samples, SAMPLE_RATE)

        asyncio.run(player.play())

        assert output.started == 1
        assert len(output.writes) >= 2  # written in bounded slices
        assert all(chunk.size <= round(SAMPLE_RATE * 0.1) for chunk in output.writes)
        assert np.array_equal(np.concatenate(output.writes), samples)

    def test_plays_off_the_event_loop(self) -> None:
        output = FakeOutput()
        player = CuePlayer(output, synthesize_cue(SAMPLE_RATE), SAMPLE_RATE)
        loop_thread: list[int] = []

        async def scenario() -> None:
            loop_thread.append(threading.get_ident())
            await player.play()

        asyncio.run(scenario())

        assert output.threads
        assert all(thread != loop_thread[0] for thread in output.threads)

    @pytest.mark.parametrize("fail_on", ["start", "write"])
    def test_failure_is_logged_and_swallowed(self, caplog, fail_on: str) -> None:
        output = FakeOutput(fail_on=fail_on)
        player = CuePlayer(output, synthesize_cue(SAMPLE_RATE), SAMPLE_RATE)

        with caplog.at_level(logging.WARNING, logger="voxoracle.audio.cue"):
            asyncio.run(player.play())

        assert "cue playback failed" in caplog.text
