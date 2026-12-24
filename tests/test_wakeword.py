"""Wake-word detector tests: fake scorer plus the real ONNX adapter on fixtures.

No audio hardware is required; fixture WAVs are synthetic (TTS-generated).
"""

from __future__ import annotations

import logging
import wave
from pathlib import Path

import numpy as np
import pytest

from voxoracle.wakeword import (
    LiveKitWakeWordScorer,
    StreamingWakeWordDetector,
    WakeWordModelNotFoundError,
    resolve_model_path,
)
from voxoracle.wakeword.detector import _session_options

FIXTURES = Path(__file__).parent / "fixtures"
FRAME_SAMPLES = 480  # 30 ms at 16 kHz, as produced by WP2 capture


def read_fixture(name: str) -> np.ndarray:
    with wave.open(str(FIXTURES / name), "rb") as handle:
        assert handle.getframerate() == 16000
        assert handle.getnchannels() == 1
        return np.frombuffer(handle.readframes(handle.getnframes()), dtype=np.int16)


def negative_frame() -> np.ndarray:
    return np.zeros(FRAME_SAMPLES, dtype=np.int16)


class FakeScorer:
    """Returns a fixed score for a configured model name; records each frame."""

    def __init__(self, score: float, name: str = "wakeword") -> None:
        self._score = score
        self._name = name
        self.predicts = 0
        self.resets = 0
        self.last_frame: np.ndarray | None = None

    def predict(self, frame: np.ndarray) -> dict[str, float]:
        self.predicts += 1
        self.last_frame = frame
        assert frame.dtype == np.int16
        return {self._name: self._score}

    def reset(self) -> None:
        self.resets += 1


class TestStreamingWakeWordDetector:
    def detector(
        self, score: float, **kwargs: object
    ) -> tuple[FakeScorer, StreamingWakeWordDetector]:
        scorer = FakeScorer(score)
        return scorer, StreamingWakeWordDetector(scorer, "wakeword", **kwargs)  # type: ignore[arg-type]

    def test_triggers_at_or_above_threshold(self) -> None:
        _scorer, detector = self.detector(0.9)
        assert detector.process(negative_frame()) is True

    def test_no_trigger_below_threshold(self) -> None:
        _scorer, detector = self.detector(0.3)
        assert detector.process(negative_frame()) is False

    def test_threshold_is_honored(self) -> None:
        frame = negative_frame()
        _, hit = self.detector(0.7)
        _, miss = self.detector(0.7, threshold=0.8)
        assert hit.process(frame) is True
        assert miss.process(frame) is False

    def test_missing_model_score_is_no_trigger(self) -> None:
        scorer = FakeScorer(0.99, name="other")
        detector = StreamingWakeWordDetector(scorer, "wakeword")
        assert detector.process(negative_frame()) is False

    def test_each_frame_is_forwarded_as_is(self) -> None:
        scorer = FakeScorer(0.0)
        detector = StreamingWakeWordDetector(scorer, "wakeword")
        frame = np.full(FRAME_SAMPLES, 123, dtype=np.int16)
        for _ in range(3):
            detector.process(frame)
        assert scorer.predicts == 3
        assert scorer.last_frame is not None
        assert np.array_equal(scorer.last_frame, frame)

    def test_reset_resets_the_scorer(self) -> None:
        scorer = FakeScorer(0.9)
        detector = StreamingWakeWordDetector(scorer, "wakeword")
        detector.process(negative_frame())
        detector.reset()
        assert scorer.resets == 1

    def test_invalid_threshold_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            StreamingWakeWordDetector(FakeScorer(0.5), "wakeword", threshold=2.0)

    def test_trigger_logs_score_at_info(self, caplog: pytest.LogCaptureFixture) -> None:
        _, detector = self.detector(0.81, threshold=0.7)
        with caplog.at_level(logging.INFO, logger="voxoracle.wakeword.detector"):
            assert detector.process(negative_frame()) is True
        assert any(
            "wake word detected" in record.message and "score=0.810" in record.message
            for record in caplog.records
        )

    def test_below_threshold_logs_score_at_debug(self, caplog: pytest.LogCaptureFixture) -> None:
        _, detector = self.detector(0.31, threshold=0.7)
        with caplog.at_level(logging.DEBUG, logger="voxoracle.wakeword.detector"):
            assert detector.process(negative_frame()) is False
        assert any(
            "wake word score" in record.message and "score=0.3100" in record.message
            for record in caplog.records
        )

    def test_zero_score_does_not_spam_debug_log(self, caplog: pytest.LogCaptureFixture) -> None:
        _, detector = self.detector(0.0)
        with caplog.at_level(logging.DEBUG, logger="voxoracle.wakeword.detector"):
            assert detector.process(negative_frame()) is False
        assert "wake word score" not in caplog.text


def test_scorer_uses_single_threaded_onnx_session() -> None:
    options = _session_options()
    assert options.intra_op_num_threads == 1
    assert options.inter_op_num_threads == 1
    assert options.get_session_config_entry("session.intra_op.allow_spinning") == "0"
    assert options.get_session_config_entry("session.inter_op.allow_spinning") == "0"


class TestResolveModelPath:
    def test_explicit_existing_path(self, tmp_path: Path) -> None:
        model = tmp_path / "custom.onnx"
        model.write_bytes(b"x")
        assert resolve_model_path(model, tmp_path) == model

    def test_explicit_missing_path_raises(self, tmp_path: Path) -> None:
        with pytest.raises(WakeWordModelNotFoundError):
            resolve_model_path(tmp_path / "missing.onnx", tmp_path)

    def test_named_model_under_models_dir(self, tmp_path: Path) -> None:
        models_dir = tmp_path / "models"
        models_dir.mkdir()
        model = models_dir / "wakeword.onnx"
        model.write_bytes(b"x")
        assert resolve_model_path("wakeword", models_dir) == model

    def test_missing_named_model_raises_naming_the_model(self, tmp_path: Path) -> None:
        # No placeholder fallback: the trained model is required.
        with pytest.raises(WakeWordModelNotFoundError) as excinfo:
            resolve_model_path("wakeword", tmp_path / "models")
        assert "wakeword" in excinfo.value.name


class TestRealOnnxAdapter:
    """Exercises the livekit-wakeword ONNX backend on synthetic fixtures.

    Skipped unless the trained ``wakeword.onnx`` is installed (it is not
    committed to the repository; see training/wakeword.yaml).
    """

    pytestmark = pytest.mark.filterwarnings(
        "ignore:Specified provider 'CUDAExecutionProvider':UserWarning"
    )

    def detector(self, threshold: float = 0.5) -> StreamingWakeWordDetector:
        model_path = resolve_model_path("wakeword", Path("models"))
        scorer = LiveKitWakeWordScorer(model_path)
        return StreamingWakeWordDetector(scorer, scorer.model_name, threshold=threshold)

    def feed(self, detector: StreamingWakeWordDetector, audio: np.ndarray) -> bool:
        triggered = False
        for start in range(0, audio.size - FRAME_SAMPLES + 1, FRAME_SAMPLES):
            if detector.process(audio[start : start + FRAME_SAMPLES]):
                triggered = True
        return triggered

    @pytest.fixture(autouse=True)
    def _require_trained_model(self) -> None:
        if not resolve_or_none():
            pytest.skip("trained wakeword.onnx not installed (not committed to the repo)")

    def test_no_trigger_on_silence(self) -> None:
        silence = np.zeros(16000, dtype=np.int16)
        assert self.feed(self.detector(), silence) is False

    def test_no_trigger_on_noise(self) -> None:
        rng = np.random.default_rng(0)
        noise = (rng.integers(-500, 500, size=16000)).astype(np.int16)
        assert self.feed(self.detector(), noise) is False


def resolve_or_none() -> Path | None:
    candidate = Path("models") / "wakeword.onnx"
    return candidate if candidate.is_file() else None


def test_negative_frame_helper_matches_capture_frames() -> None:
    assert negative_frame().size == FRAME_SAMPLES
