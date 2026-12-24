"""Component wiring tests for `voxoracle run` (no hardware, no network)."""

from __future__ import annotations

import asyncio
import os
import signal

import pytest

from voxoracle import cli
from voxoracle.audio.cue import CuePlayer
from voxoracle.config import Settings
from voxoracle.session.build import ConfigurationError, SessionComponents, build_session


def test_build_session_without_key_raises_clear_error(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    for name in ("VXORACLE_MISTRAL__API_KEY", "MISTRAL_API_KEY", "LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ConfigurationError, match="Mistral API key"):
        build_session(Settings())


class _Closable:
    def __init__(self) -> None:
        self.closed = False
        self.aclosed = False

    def close(self) -> None:
        self.closed = True

    async def aclose(self) -> None:
        self.aclosed = True


class _FakeOutput(_Closable):
    sample_rate = 24000

    def __init__(self) -> None:
        super().__init__()
        self.started = 0
        self.writes: list[object] = []

    def start(self) -> None:
        self.started += 1

    def write(self, samples: object) -> None:
        self.writes.append(samples)

    def stop(self) -> None:
        return None

    def abort(self) -> None:
        return None


def test_session_components_aclose_closes_streams_and_clients() -> None:
    audio_in = _Closable()
    audio_out = _Closable()
    docoracle = _Closable()
    components = SessionComponents(
        session=None,  # type: ignore[arg-type]
        audio_input=audio_in,  # type: ignore[arg-type]
        audio_output=audio_out,  # type: ignore[arg-type]
        docoracle_client=docoracle,  # type: ignore[arg-type]
    )

    asyncio.run(components.aclose())

    assert audio_in.closed and audio_out.closed  # device streams first
    assert docoracle.aclosed


class _FakeSession:
    def __init__(
        self,
        *,
        run_error: Exception | None = None,
        wait: bool = False,
        ignore_stop: bool = False,
    ) -> None:
        self.stopped = False
        self.ran = False
        self._run_error = run_error
        self._wait = wait
        self._ignore_stop = ignore_stop
        self._release = asyncio.Event()

    def request_stop(self) -> None:
        self.stopped = True
        if not self._ignore_stop:
            self._release.set()

    async def run(self) -> None:
        self.ran = True
        if self._run_error is not None:
            raise self._run_error
        if self._wait:
            await self._release.wait()


class _FakeComponents:
    def __init__(self, session: _FakeSession) -> None:
        self.session = session
        self.aclosed = False

    async def aclose(self) -> None:
        self.aclosed = True


def test_serve_builds_runs_and_closes(monkeypatch) -> None:
    session = _FakeSession()
    components = _FakeComponents(session)
    monkeypatch.setattr(cli, "build_session", lambda settings: components)

    asyncio.run(cli._serve(Settings()))

    assert session.ran
    assert components.aclosed


def test_serve_closes_components_when_the_session_raises(monkeypatch) -> None:
    session = _FakeSession(run_error=RuntimeError("boom"))
    components = _FakeComponents(session)
    monkeypatch.setattr(cli, "build_session", lambda settings: components)

    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(cli._serve(Settings()))

    # Shutdown still runs: device streams and clients are closed on failure too.
    assert components.aclosed


def test_serve_lets_keyboard_interrupt_escape_during_build(monkeypatch) -> None:
    # Handlers are installed only after the build: a Ctrl-C (KeyboardInterrupt)
    # during the synchronous build must propagate as the default would, and
    # build_session is responsible for closing the streams it opened.
    def boom(settings: object) -> object:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "build_session", boom)

    with pytest.raises(KeyboardInterrupt):
        asyncio.run(cli._serve(Settings()))


def test_serve_forwards_sigint_to_the_running_session(monkeypatch) -> None:
    # Regression: the handler must reach the session while it is running, so
    # Ctrl-C stops the loop rather than being observed by nothing (the default
    # SIGINT behaviour is replaced by add_signal_handler, so it cannot raise).
    session = _FakeSession(wait=True)
    components = _FakeComponents(session)
    monkeypatch.setattr(cli, "build_session", lambda settings: components)

    async def scenario() -> None:
        task = asyncio.create_task(cli._serve(Settings()))
        while not session.ran:
            await asyncio.sleep(0)
        os.kill(os.getpid(), signal.SIGINT)
        await asyncio.wait_for(task, timeout=2.0)

    asyncio.run(scenario())

    assert session.stopped
    assert components.aclosed


def test_serve_second_signal_forces_shutdown(monkeypatch) -> None:
    # A hung shutdown (the session ignores the first stop) must be escapable: a
    # second SIGINT raises KeyboardInterrupt out of the loop, unwinding _serve
    # (which still closes the components). The fake ignores the stop so the run
    # would hang without the force path.
    session = _FakeSession(wait=True, ignore_stop=True)
    components = _FakeComponents(session)
    monkeypatch.setattr(cli, "build_session", lambda settings: components)

    async def scenario() -> None:
        task = asyncio.create_task(cli._serve(Settings()))
        while not session.ran:
            await asyncio.sleep(0)
        os.kill(os.getpid(), signal.SIGINT)  # cooperative stop requested (ignored)
        await asyncio.sleep(0)
        assert not task.done()  # the session is still running: force needed
        os.kill(os.getpid(), signal.SIGINT)  # force: raises out of the loop
        await asyncio.wait_for(task, timeout=2.0)

    # The forced KeyboardInterrupt unwinds asyncio.run itself, not just the task.
    with pytest.raises(KeyboardInterrupt):
        asyncio.run(scenario())

    assert session.stopped
    assert components.aclosed


def _patch_build_hardware(monkeypatch, *, input_stream, output_stream) -> None:
    """Swap the device backend and wake-word resolution for fakes."""

    class _FakeBackend:
        def __init__(self, settings: object) -> None:
            pass

        def open_configured_input(self) -> object:
            return input_stream

        def open_configured_output(self, sample_rate: int) -> object:
            return output_stream

    import voxoracle.audio.sounddevice_backend as backend_mod
    import voxoracle.wakeword.detector as detector_mod

    monkeypatch.setattr(backend_mod, "SoundDeviceBackend", _FakeBackend)
    monkeypatch.setattr(detector_mod, "resolve_model_path", lambda *a, **k: _raise_model())


def test_build_session_wires_streaming_detector_from_settings(tmp_path, monkeypatch) -> None:
    # Happy-path build with faked devices and scorer: the wake-word detector is
    # constructed from the configured threshold and model name; build succeeds.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    audio_in = _Closable()
    audio_out = _FakeOutput()

    class _FakeBackend:
        def __init__(self, settings: object) -> None:
            pass

        def open_configured_input(self) -> object:
            return audio_in

        def open_configured_output(self, sample_rate: int) -> object:
            return audio_out

    import voxoracle.audio.sounddevice_backend as backend_mod
    import voxoracle.wakeword.detector as detector_mod

    monkeypatch.setattr(backend_mod, "SoundDeviceBackend", _FakeBackend)

    class _FakeScorer:
        model_name = "wakeword"

        def predict(self, frame: object) -> dict[str, float]:
            return {"wakeword": 0.0}

        def reset(self) -> None:
            return None

    constructor_kwargs: dict[str, object] = {}
    real_detector = detector_mod.StreamingWakeWordDetector

    def spy_detector(*args: object, **kwargs: object) -> object:
        constructor_kwargs.update(kwargs)
        return real_detector(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(detector_mod, "resolve_model_path", lambda *a, **k: tmp_path / "m.onnx")
    monkeypatch.setattr(detector_mod, "LiveKitWakeWordScorer", lambda path: _FakeScorer())
    monkeypatch.setattr(detector_mod, "StreamingWakeWordDetector", spy_detector)

    settings = Settings()
    components = build_session(settings)

    assert constructor_kwargs["threshold"] == settings.wakeword.threshold
    assert constructor_kwargs["model_name"] == "wakeword"
    assert isinstance(components.session._cue, CuePlayer)  # type: ignore[attr-defined]
    assert components.session._cue._output is audio_out  # type: ignore[attr-defined]
    asyncio.run(components.aclose())
    assert audio_in.closed and audio_out.closed


def test_build_session_omits_cue_when_disabled(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    audio_in = _Closable()
    audio_out = _FakeOutput()

    class _FakeBackend:
        def __init__(self, settings: object) -> None:
            pass

        def open_configured_input(self) -> object:
            return audio_in

        def open_configured_output(self, sample_rate: int) -> object:
            return audio_out

    import voxoracle.audio.sounddevice_backend as backend_mod
    import voxoracle.wakeword.detector as detector_mod

    monkeypatch.setattr(backend_mod, "SoundDeviceBackend", _FakeBackend)
    monkeypatch.setattr(detector_mod, "resolve_model_path", lambda *a, **k: tmp_path / "m.onnx")

    class _FakeScorer:
        model_name = "wakeword"

        def predict(self, frame: object) -> dict[str, float]:
            return {"wakeword": 0.0}

        def reset(self) -> None:
            return None

    monkeypatch.setattr(detector_mod, "LiveKitWakeWordScorer", lambda path: _FakeScorer())

    components = build_session(Settings(wakeword={"cue_sound": False}))
    try:
        assert components.session._cue is None  # type: ignore[attr-defined]
    finally:
        asyncio.run(components.aclose())

    assert audio_in.closed and audio_out.closed


def _raise_model() -> object:
    from voxoracle.wakeword.errors import WakeWordModelNotFoundError

    raise WakeWordModelNotFoundError("wakeword")


def test_build_session_closes_both_streams_when_a_later_step_fails(tmp_path, monkeypatch) -> None:
    # A failure after both streams are open (here: the wake-word model cannot be
    # resolved) must close the capture *and* playback streams, not just the input.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    audio_in = _Closable()
    audio_out = _Closable()
    _patch_build_hardware(monkeypatch, input_stream=audio_in, output_stream=audio_out)

    with pytest.raises(Exception, match="wakeword"):
        build_session(Settings())

    assert audio_in.closed and audio_out.closed
