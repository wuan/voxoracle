"""Wake-word detection using livekit-wakeword.

The detector is a thin streaming adapter: it accepts the fixed-size 16 kHz mono
frames produced by the WP2 audio capture and forwards them to the model, which
owns its own streaming state (80 ms steps, warmed up on silence). livekit-wakeword
2.x's ``predict`` accepts frames of any length and returns the highest score
among the 80 ms steps that call completed (0.0 if none).

Model acquisition
-----------------
A purpose-trained wake-word model (trained with livekit-wakeword's 2.x
pipeline, see ``training/wakeword.yaml``) is REQUIRED: a missing model raises
:class:`WakeWordModelNotFoundError` and ``doctor``/session startup fail fast.
The model path is configurable (:func:`resolve_model_path`) so a retrained
model can be dropped into ``models/`` without code changes.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from voxoracle.wakeword.errors import WakeWordError, WakeWordModelNotFoundError

_LOGGER = logging.getLogger(__name__)


class WakeWordScorer(Protocol):
    """Scores a stream of audio frames, returning a confidence per model name."""

    def predict(self, frame: NDArray[np.int16]) -> dict[str, float]: ...

    def reset(self) -> None:
        """Reset the streaming state held across :meth:`predict` calls."""
        ...


class WakeWordDetector(Protocol):
    """A streaming wake-word detector fed fixed-size audio frames."""

    def process(self, frame: NDArray[np.int16]) -> bool:
        """Feed one frame; return ``True`` when a trigger fires."""
        ...

    def reset(self) -> None: ...


def resolve_model_path(model: str | Path, models_dir: Path) -> Path:
    """Resolve a configured wake-word model to an ``.onnx`` file path.

    An explicit ``.onnx`` path (or an absolute path) is used as-is and must
    exist. A bare name resolves to ``<models_dir>/<name>.onnx``. A missing
    model raises :class:`WakeWordModelNotFoundError` naming the model: a
    trained wake-word model is required, there is no placeholder fallback.
    """
    candidate = Path(model)
    if candidate.suffix == ".onnx" or candidate.is_absolute():
        if candidate.is_file():
            return candidate
        raise WakeWordModelNotFoundError(str(candidate))

    named = models_dir / f"{model}.onnx"
    if named.is_file():
        return named
    raise WakeWordModelNotFoundError(str(named))


def _session_options() -> Any:
    """Single-threaded ONNX Runtime options for the always-on wake-word path.

    ORT's default thread pool spins between the 80 ms steps and burns ~3 cores
    on the Pi 3; one thread with spinning off keeps the path around 20%.
    """
    import onnxruntime as ort  # pyright: ignore[reportMissingTypeStubs]

    options: Any = ort.SessionOptions()  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.add_session_config_entry(  # pyright: ignore[reportUnknownMemberType]
        "session.intra_op.allow_spinning", "0"
    )
    options.add_session_config_entry(  # pyright: ignore[reportUnknownMemberType]
        "session.inter_op.allow_spinning", "0"
    )
    return options  # pyright: ignore[reportUnknownVariableType]


class LiveKitWakeWordScorer(WakeWordScorer):
    """livekit-wakeword ONNX inference behind the scorer protocol."""

    def __init__(self, model_path: Path) -> None:
        try:
            from livekit.wakeword import WakeWordModel  # pyright: ignore[reportMissingTypeStubs]
            session_options = _session_options()
        except OSError as exc:
            raise WakeWordError(f"livekit-wakeword is not available: {exc}") from exc
        try:
            self._model: Any = WakeWordModel(  # pyright: ignore[reportAny]
                models=[str(model_path)], sess_options=session_options
            )
        except ValueError as exc:
            raise WakeWordError(f"cannot load wake-word model {model_path}: {exc}") from exc
        # livekit-wakeword keys its scores by the model file stem.
        self.model_name: str = model_path.stem

    def predict(self, frame: NDArray[np.int16]) -> dict[str, float]:
        scores: dict[str, float] = self._model.predict(frame)  # pyright: ignore[reportAny]
        return scores

    def reset(self) -> None:
        self._model.reset()  # pyright: ignore[reportAny]


class StreamingWakeWordDetector(WakeWordDetector):
    """Streaming detector: score each frame and threshold the configured model.

    The scorer/model holds the streaming state, so the detector forwards each
    capture frame as-is; a score at or above ``threshold`` emits a trigger.
    """

    def __init__(
        self,
        scorer: WakeWordScorer,
        model_name: str,
        threshold: float = 0.5,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be 0..1, got {threshold}")
        self._scorer = scorer
        self._model_name = model_name
        self._threshold = threshold

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def model_name(self) -> str:
        return self._model_name

    def process(self, frame: NDArray[np.int16]) -> bool:
        """Feed one frame; return ``True`` when the wake word is detected."""
        scores = self._scorer.predict(frame)
        score = scores.get(self._model_name, 0.0)
        if score > 0.0:
            _LOGGER.debug(
                "wake word score: model=%s score=%.4f threshold=%.2f",
                self._model_name,
                score,
                self._threshold,
            )
        if score >= self._threshold:
            _LOGGER.info(
                "wake word detected: model=%s score=%.3f threshold=%.2f",
                self._model_name,
                score,
                self._threshold,
            )
            return True
        return False

    def reset(self) -> None:
        self._scorer.reset()
