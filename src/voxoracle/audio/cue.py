"""Synthesized wake-word confirmation cue.

The cue is a short two-tone chime generated in code (no binary asset, no new
dependency) and written to the shared :class:`~voxoracle.audio.protocols.AudioOutput`
by :class:`CuePlayer`. Playback is best effort: a device error is logged and
swallowed so the session can always continue to record the user's question.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from voxoracle.audio.protocols import AudioOutput

_LOGGER = logging.getLogger(__name__)

#: Total length of the cue in seconds (~120 ms).
CUE_DURATION_SECONDS = 0.12

#: Fade-in/out time in seconds, so the chime starts and ends without a click.
_FADE_SECONDS = 0.01

#: Modest peak amplitude as a fraction of int16 full scale.
_GAIN = 0.2

#: The two chime tones in Hz (a rising fifth).
_FIRST_TONE_HZ = 880.0
_SECOND_TONE_HZ = 1320.0

#: Longest audio slice handed to a single blocking device write.
_PLAY_SLICE_SECONDS = 0.1


@runtime_checkable
class Cue(Protocol):
    """A short audible confirmation played before recording starts."""

    @property
    def duration_seconds(self) -> float: ...

    async def play(self) -> None: ...


def synthesize_cue(sample_rate: int = 16000) -> NDArray[np.int16]:
    """Synthesize the two-tone confirmation chime as mono int16 PCM.

    The first half is the lower tone and the second half the higher tone, with
    a short linear fade-in and fade-out and a modest gain so it is audible
    without clipping or overwhelming the microphone's echo path.
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    total = max(2, round(sample_rate * CUE_DURATION_SECONDS))
    split = total // 2
    frequencies = np.empty(total, dtype=np.float64)
    frequencies[:split] = _FIRST_TONE_HZ
    frequencies[split:] = _SECOND_TONE_HZ
    phase = 2.0 * np.pi * np.cumsum(frequencies) / sample_rate
    tone = np.sin(phase)
    envelope = np.ones(total, dtype=np.float64)
    fade = min(round(sample_rate * _FADE_SECONDS), total // 2)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, endpoint=False)
        envelope[:fade] = ramp
        envelope[-fade:] = ramp[::-1]
    peak = _GAIN * float(np.iinfo(np.int16).max)
    return np.round(tone * envelope * peak).astype(np.int16)


class CuePlayer:
    """Plays a synthesized cue through the shared audio output, best effort."""

    def __init__(self, output: AudioOutput, samples: NDArray[np.int16], sample_rate: int) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        self._output = output
        self._samples = samples
        self._sample_rate = sample_rate

    @property
    def duration_seconds(self) -> float:
        """Length of the cue in seconds."""
        return self._samples.size / self._sample_rate

    async def play(self) -> None:
        """Start the output and write the cue in slices off the event loop.

        Playback is best effort: any device failure is logged and swallowed so
        the caller always proceeds to record the user's question.
        """
        try:
            await asyncio.to_thread(self._output.start)
            slice_samples = max(1, round(self._sample_rate * _PLAY_SLICE_SECONDS))
            for start in range(0, self._samples.size, slice_samples):
                await asyncio.to_thread(
                    self._output.write, self._samples[start : start + slice_samples]
                )
        except Exception:
            _LOGGER.warning("wake-word cue playback failed; continuing", exc_info=True)
