# Tasks

## 1. WP0 — Project foundation, README fix and OpenSpec init

- [x] 1.1 Create `pyproject.toml` (`requires-python = ">=3.13"`, `typer` runtime dep, `dev` dependency group for `pytest`/`ruff`/`basedpyright`/`pre-commit`) and run `uv sync` to generate `uv.lock`
- [x] 1.2 Add the `src/voxoracle/` skeleton (`audio/`, `wakeword/`, `stt/`, `tts/`, `docoracle/`, `session/`, `config/`, `cli.py`, `__main__.py`) with a `typer` CLI exposing `run`, `ask`, `doctor`, `setup` stubs
- [x] 1.3 Configure `ruff`, `basedpyright`, and `pytest` in `pyproject.toml`; add `.pre-commit-config.yaml`
- [x] 1.4 Add repository hygiene files: `.gitignore`, `.python-version`, `config.example.yaml`, `LICENSE` (MIT), `AGENTS.md`
- [x] 1.5 Rewrite `README.md` for the headless appliance design (Pi 3 + Raspberry Pi OS, mic + speaker, wake word "Hey Franz", cloud STT/TTS, German first, DocOracle `POST /ask`, uv + Python 3.13, OpenSpec); remove the browser/Web Speech API framing
- [x] 1.6 Initialise OpenSpec (`openspec/config.yaml`) and this change with `proposal.md`, `design.md`, `tasks.md`, and capability specs
- [x] 1.7 Add `.github/workflows/ci.yml` (uv sync, ruff, basedpyright, pytest, openspec validate) and `tests/test_smoke.py`
- [x] 1.8 Verify: `uv sync`, `uv run pytest`, `uv run ruff check .`, `uv run basedpyright`, `openspec validate --all` all pass
- [x] 1.9 Verify WP0 on the target (64-bit Raspberry Pi OS, aarch64): `uv sync`, `uv run pytest`, `uv run ruff check .`, and `uv run basedpyright` pass on the Pi 3

## 2. WP1 — DocOracle API client

- [x] 2.1 Define typed Pydantic request/response models for `POST /ask` (`question`, `module`, `component`, `version`, `k`, `retrieval`, `show_sources`, `show_context`; response `answer`, `confidence`, `citations`, `reasoning`, `sources`, `source_details[]`, `retrieved_count`, `retrieval_mode`)
- [x] 2.2 Implement the async `httpx` client for `/ask`, `/health`, and `/info` with configurable base URL and timeouts
- [x] 2.3 Add typed errors and retry behavior for unreachable/timeout/malformed responses
- [x] 2.4 Implement text-mode `voxoracle ask "…"` that prints DocOracle's answer and exit codes
- [x] 2.5 Verify with mocked transport: success, timeout, unreachable server, and invalid-response cases

## 3. WP2 — Audio device layer

- [x] 3.1 Implement microphone capture at 16 kHz mono via `sounddevice`/PortAudio
- [x] 3.2 Implement speaker playback with resampling to the device rate
- [x] 3.3 Add device enumeration/selection from configuration
- [x] 3.4 Add voice activity detection / endpointing (silero-vad or webrtcvad) with a maximum-duration cap
- [x] 3.5 Verify capture/playback/VAD with synthetic buffers and no audio hardware

## 4. WP3 — Wake-word detection ("Hey Franz", openWakeWord)

- [x] 4.1 Integrate openWakeWord behind a `WakeWordDetector` protocol and load the configured wake-word model (configurable name/path; bundled `hey_jarvis` placeholder until a "hey-franz" model exists)
- [x] 4.2 Make the detection threshold configurable
- [x] 4.3 Emit a trigger event to the session loop; keep the always-on path lightweight
- [x] 4.4 Use openWakeWord's ONNX backend on 64-bit Raspberry Pi OS (aarch64) and verify detection on the Pi 3 — superseded by the livekit-wakeword migration (`migrate-wakeword-to-livekit`); live "Hey Franz" detection verified on the Pi 3 there
- [x] 4.5 Verify detection against fixture audio and document false-activation tuning

## 5. WP4 — Cloud speech-to-text

- [x] 5.1 Define the provider-agnostic `STT` protocol (audio in, transcript out)
- [x] 5.2 Implement a configurable cloud STT backend (provider, endpoint, credentials, language)
- [x] 5.3 Default to German (`de`) and read credentials from config/env
- [x] 5.4 Add retries/timeouts and typed errors
- [x] 5.5 Verify a German fixture utterance with a mocked provider

## 6. WP5 — Cloud text-to-speech

- [x] 6.1 Define the provider-agnostic `TTS` protocol (text in, audio out)
- [x] 6.2 Implement a configurable cloud TTS backend with a German voice
- [x] 6.3 Add streaming playback and barge-in support (abort discards buffered audio; the output restarts at the next utterance so playback recovers after a barge-in)
- [x] 6.4 Verify German answer text with a mocked provider and confirm barge-in stops playback

## 7. WP6 — Voice session state machine

- [x] 7.1 Implement the wake → record → transcribe → ask → speak loop with injected collaborators
- [x] 7.2 Add error paths (no speech, STT failure, DocOracle unreachable/timeout) that speak a prompt and return to IDLE
- [x] 7.3 Add barge-in (wake word during SPEAKING interrupts playback via `SpeechPlayer.interrupt`, scheduled thread-safely on the event loop, and starts a new turn)
- [x] 7.4 Add the optional follow-up listening window (`session.follow_up` + `session.follow_up_seconds`, 0 = off)
- [x] 7.5 Verify a simulated end-to-end conversation with fakes and the error paths
- [x] 7.6 Replace the `voxoracle run` placeholder with the real loop (build components from settings, wire logging, graceful Ctrl-C shutdown)

## 8. WP7 — Config, packaging and Pi deployment

- [x] 8.1 Implement the settings schema (Pydantic settings) and `config.yaml`/env loading matching `config.example.yaml`
- [x] 8.2 Implement `voxoracle setup` (wake-word model bootstrap) and `voxoracle doctor` (devices, models, DocOracle status)
- [x] 8.3 Finish `voxoracle run` for the target device
- [x] 8.4 Add a systemd unit and an install script; start on boot
- [x] 8.5 Verify `voxoracle run` on a Pi after install and document the hardware setup
- [x] 8.6 On-device (TTS): verify the real barge-in path (a write on a `Pa_AbortStream`-aborted stream restarts playback for the next utterance) and confirm Mistral's live `pcm` sample rate and SSE framing (including multi-line `data:` handling); measure the always-on per-frame `asyncio.to_thread` cost (a dedicated reader thread may be cheaper on the Pi 3) and the barge-in frame loss (speech begun before the wake word completes)

## 9. WP8 — Quality, CI and release hardening

- [x] 9.1 Expand CI to the supported Python/OS matrix — Python 3.13 and 3.14 on `ubuntu-latest` (the supported runtime target is Linux / 64-bit Raspberry Pi OS)
- [ ] 9.2 Add coverage for the core paths and enforce thresholds
- [ ] 9.3 Document and run a hardware-in-the-loop test plan
- [ ] 9.4 Archive the completed OpenSpec capabilities and tag a release with notes
