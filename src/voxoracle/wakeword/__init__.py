"""Wake-word detection using livekit-wakeword.

The detector sits behind the :class:`~voxoracle.wakeword.detector.WakeWordDetector`
protocol so it stays swappable and testable without audio hardware.
"""

from __future__ import annotations

from voxoracle.wakeword.detector import (
    LiveKitWakeWordScorer,
    StreamingWakeWordDetector,
    WakeWordDetector,
    WakeWordScorer,
    resolve_model_path,
)
from voxoracle.wakeword.errors import WakeWordError, WakeWordModelNotFoundError

__all__ = [
    "LiveKitWakeWordScorer",
    "StreamingWakeWordDetector",
    "WakeWordDetector",
    "WakeWordError",
    "WakeWordModelNotFoundError",
    "WakeWordScorer",
    "resolve_model_path",
]
