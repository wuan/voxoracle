[![Quality gate status](https://sonarcloud.io/api/project_badges/measure?project=wuan_voxoracle&metric=alert_status)](https://sonarcloud.io/summary/new_code?id=wuan_voxoracle)
[![Lines of Code](https://sonarcloud.io/api/project_badges/measure?project=wuan_voxoracle&metric=ncloc)](https://sonarcloud.io/summary/new_code?id=wuan_voxoracle)
[![Coverage](https://sonarcloud.io/api/project_badges/measure?project=wuan_voxoracle&metric=coverage)](https://sonarcloud.io/summary/new_code?id=wuan_voxoracle)
[![Duplicated Lines (%)](https://sonarcloud.io/api/project_badges/measure?project=wuan_voxoracle&metric=duplicated_lines_density)](https://sonarcloud.io/summary/new_code?id=wuan_voxoracle)
[![Maintainability issues](https://sonarcloud.io/api/project_badges/measure?project=wuan_voxoracle&metric=software_quality_maintainability_issues)](https://sonarcloud.io/summary/new_code?id=wuan_voxoracle)
[![Reliability issues](https://sonarcloud.io/api/project_badges/measure?project=wuan_voxoracle&metric=software_quality_reliability_issues)](https://sonarcloud.io/summary/new_code?id=wuan_voxoracle)
[![Security issues](https://sonarcloud.io/api/project_badges/measure?project=wuan_voxoracle&metric=software_quality_security_issues)](https://sonarcloud.io/summary/new_code?id=wuan_voxoracle)

# VoxOracle

The voice frontend for [DocOracle](https://github.com/wuan/docoracle) — ask your
documentation out loud.

VoxOracle puts a spoken conversational interface on top of DocOracle, an
experimental RAG/chatbot solution that provides natural-language access to
static Antora/AsciiDoc documentation. Speak your question; VoxOracle transcribes
it, sends it to DocOracle's `/ask` API, and reads the answer back — with the
citations available on request.

VoxOracle runs as a **headless, voice-only appliance** on a Raspberry Pi 3 with
a microphone and a speaker. There is no screen and no browser: you activate it
with the wake word **"Hey Franz"**, and it listens, answers, and listens again.

Named in the spirit of its parent: if DocOracle is the oracle of your docs,
VoxOracle is its voice.

## How it works

```
You (speech) ─▶ Wake word "Hey Franz" (local) ─▶ Speech-to-Text (cloud) ─▶ DocOracle /ask ─▶ LLM + RAG retrieval
                                                                                                   │
You (hearing) ◀─ Text-to-Speech (cloud) ◀─ Answer + citations ◀─────────────────────────────────────┘
```

1. Capture — livekit-wakeword detects the wake word "Hey Franz" locally (no cloud
   round-trip), and the appliance records the question from its microphone.
2. Ask — the transcribed question is sent to a running DocOracle server via its
   HTTP API (`POST /ask`).
3. Retrieve & answer — DocOracle performs hybrid retrieval (semantic FAISS +
   German-aware BM25, fused via RRF) and generates a grounded, cited answer.
4. Speak — the answer is read back over the speaker via cloud text-to-speech,
   with barge-in to stop playback when you speak again.

VoxOracle owns **no retrieval or LLM logic**. It is a presentation and
interaction layer: audio in → text → DocOracle → text → audio out. All
answering, retrieval, citation, and filtering behavior comes from DocOracle,
which guarantees the two projects can evolve independently.

## Features

- **Hands-free activation** — the wake word "Hey Franz", detected locally using
  [livekit-wakeword](https://github.com/livekit/livekit-wakeword) with a
  purpose-trained German model; no buttons, no screen, no browser.
- **Grounded answers** — every spoken answer carries DocOracle's citations
  (`module:pages:page#section`); the sources can be read back on request.
- **Filtering by voice** — restrict questions to a module, component, or
  version.
- **Conversation history** — local, per-device history of questions and
  answers.
- **Backend-agnostic** — works with either DocOracle answer backend (engine or
  agent).
- **Pluggable STT/TTS** — cloud speech providers behind protocols; **German
  first**.
- **Fallback text mode** — `voxoracle ask "…"` types the question instead of
  talking when speech isn't practical.
- **Testable without hardware** — audio I/O and providers are injected, so the
  session runs with fakes in CI.

## Hardware and OS

| Item | Target |
|---|---|
| Hardware | Raspberry Pi 3 (1 GB RAM, Cortex-A53) |
| Peripherals | USB microphone + speaker (ALSA/PipeWire) |
| OS | Debian-based Raspberry Pi OS, 64-bit (aarch64) |
| Display | None — headless, voice-only |
| Network | A reachable DocOracle server (localhost or LAN) |

### Notes for the Pi 3

- Run a **64-bit (aarch64) Debian-based Raspberry Pi OS**. The wake word runs
  on `onnxruntime`, which publishes no 32-bit `armv7` wheels; the Pi 3's
  Cortex-A53 supports 64-bit.
- Keep the always-on local path (the wake word) lightweight; STT and TTS are
  offloaded to the cloud. The streaming model advances in 80 ms steps, so it
  stays within the Pi 3 CPU budget without a windowed re-scoring stride.
- Verify audio and detection behavior on real hardware before relying on a
  backend.

The wake word, STT and TTS backends sit behind protocols, so providers are
swappable at runtime.

## Prerequisites

- A Raspberry Pi 3 running 64-bit (aarch64) Debian-based Raspberry Pi OS, with
  a USB microphone and a speaker.
- A running DocOracle server (Python 3.12+, with documentation ingested):

  ```bash
  docoracle serve --host 0.0.0.0 --port 8000
  ```

- [uv](https://docs.astral.sh/uv/) for installing the project; it provides the
  Python 3.13+ interpreter regardless of the version shipped by the OS.

## Installation

```bash
# Install uv (if not already present)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install the project and its development dependencies
uv sync

# Prepare the appliance (wake-word models, device checks)
uv run voxoracle setup
```

### Wake-word model (`wakeword.onnx`)

The trained model is **required** and is **not committed** to the repository —
`voxoracle doctor` and session startup fail fast until it is installed:

```bash
cp wakeword.onnx models/   # or set wakeword.model to an explicit .onnx path
```

Train it off-device on a fast machine with livekit-wakeword 2.x (the `train`
extra pulls PyTorch and is not installed on the Pi; `setup` needs LiveKit Cloud
credentials for TTS):

```bash
uv tool install "livekit-wakeword[train]"
livekit-wakeword setup -c training/wakeword.yaml --eval   # data + held-out set
livekit-wakeword train -c training/wakeword.yaml --type standard
livekit-wakeword eval  -c training/wakeword.yaml
```

`training/wakeword.yaml` holds the German 2.x training configuration ("Heh
Franz", the German spelling of the phrase, with LiveKit Inference TTS and the
streaming ONNX classifier). Before deploying, the eval must meet the acceptance
gate: **at most 0.5 false positives per hour** on German background audio;
record recall and the eval's optimal threshold and set `wakeword.threshold`
accordingly (the config default 0.5 matches the model's exported threshold
metadata). The exported model is `output/wakeword.onnx`; copy it to
`models/wakeword.onnx` (the name only affects the score key, which the
application resolves from the configured path).

## Usage

The CLI is the operator surface of the headless device:

```bash
voxoracle run      # run the always-on voice session loop
voxoracle ask "…"  # ask DocOracle a question in text mode (no audio)
voxoracle doctor   # check devices, models, configuration and connectivity
voxoracle setup    # download wake-word models and prepare the device
```

> `ask`, `doctor` and `setup` are implemented. `run` is still a placeholder
> that exits non-zero until the WP6 voice loop lands; see
> `openspec/changes/add-voxoracle-core/tasks.md` for the roadmap.

## Deployment on the Pi (ariana)

The reference appliance is a Raspberry Pi 3 (`ariana`) running 64-bit
(aarch64) Raspberry Pi OS, Debian trixie, with `uv` in `~/.local/bin` and the
native Python 3.13. Everything is scoped to the invoking user (`voxoracle`); no
path is hardcoded to root.

### Hardware

- **Microphone**: a USB card enumerating as `CD04` (`arecord -l` →
  `card 1: CD04 [CD04], device 0: USB Audio`). It is a 32 kHz capture device;
  VoxOracle resamples to its 16 kHz internal rate.
- **Speaker**: the Pi's onboard 3.5 mm output, `bcm2835 Headphones`
  (`aplay -l` → `card 0: bcm2835 Headphones`).
- **Placement**: put the appliance where the microphone can hear normal speech
  from the room and the speaker is audible — a shelf or side table, away from
  fans and air vents that add noise. The USB microphone and the WiFi adapter
  share the Pi 3's single USB bus; keep the microphone on a short cable.
- **PortAudio**: `sounddevice` needs the PortAudio shared library. On Raspberry
  Pi OS it is usually present; if `voxoracle doctor` reports it missing, install
  it permanently: `sudo apt install libportaudio2`.

### Install

```bash
# From a checkout (installs this working copy):
VOXORACLE_SOURCE=$(pwd) ./deploy/install.sh

# Or, on the Pi, straight from GitHub (clones/pulls into ~/voxoracle):
./deploy/install.sh
```

The installer finds `uv` (installing it if missing), runs `uv sync --frozen`,
writes `config.yaml` and `.env` from the examples **without overwriting**
existing files, and installs + enables the `voxoracle` systemd service.

> `voxoracle run` is a placeholder until WP6 lands. The unit installs and
> enables correctly, but the service exits non-zero with a clear message and
> retries with backoff (`Restart=on-failure`) until the voice loop exists. This
> is expected and noted in the unit.

### Configuration

Keys live in `~/voxoracle/.env` (or the environment); never commit them:

```bash
# .env
MISTRAL_API_KEY=...            # or LLM_API_KEY (the key DocOracle already uses)
VXORACLE_DOCORACLE__URL=http://192.168.0.10:8000   # your DocOracle on the LAN
```

- `VXORACLE_DOCORACLE__URL` overrides `docoracle.url` from `config.yaml` (the
  environment wins). Set it to the DocOracle server reachable from the Pi.
- The Mistral key is resolved in this order: `mistral.api_key` (config/`.env`/
  `VXORACLE_MISTRAL__API_KEY`), then `MISTRAL_API_KEY`, then `LLM_API_KEY`.
  `voxoracle doctor` reports *found/missing* and the source — never the key.

### Service commands

```bash
# System service (when install.sh can use sudo):
sudo systemctl status voxoracle
sudo journalctl -u voxoracle -f

# User service (no sudo):
systemctl --user status voxoracle
journalctl --user -u voxoracle -f
# A user service only runs while you have a session; enable lingering so it
# starts on boot without a login (install.sh attempts this automatically):
sudo loginctl enable-linger "$USER"
```

### Verify with doctor

`voxoracle doctor` resolves settings, enumerates the audio devices, resolves the
wake-word model, probes DocOracle `/health` and `/info`, and checks the Mistral
key — exiting non-zero on any hard failure:

```bash
~/voxoracle/.venv/bin/voxoracle doctor
```

## Configuration

VoxOracle reads its settings from `config.yaml`. Start from the example:

```bash
cp config.example.yaml config.yaml
```

```yaml
docoracle:
  url: http://localhost:8000   # DocOracle server
  timeout: 60                  # Seconds to wait for POST /ask

audio:
  input_device: default        # ALSA/PipeWire device, or "default"
  output_device: default
  sample_rate: 16000           # Capture rate in Hz (16 kHz mono for speech)
  frame_ms: 30                 # Audio frame size in milliseconds

wakeword:
  model: wakeword             # <models_dir>/wakeword.onnx (required, see above)
  threshold: 0.5              # Detection threshold in [0, 1] (from model eval)

mistral:
  base_url: https://api.mistral.ai/v1   # Shared by STT and TTS
  api_key: null                # Prefer the environment; never commit a key
  timeout: 30                  # Request timeout for STT and TTS
  retries: 2

stt:
  provider: mistral            # Cloud speech-to-text provider
  model: voxtral-mini-latest   # Voxtral Mini Transcribe 2
  language: de                 # BCP-47 tag; German first

tts:
  provider: mistral            # Cloud text-to-speech provider
  model: voxtral-mini-tts-2603 # Voxtral speech synthesis
  language: de                 # Also selects the default voice when voice is null
  voice: null                  # null -> German default from language
  sample_rate: 24000           # Provider PCM rate in Hz (confirmed in WP7)

session:
  max_record_seconds: 15       # Maximum length of a spoken question
  follow_up: false             # Keep listening briefly after an answer
  barge_in: true               # Stop playback when you speak again

logging:
  level: INFO                  # DEBUG | INFO | WARNING | ERROR | CRITICAL
```

`config.yaml` is git-ignored. Keep provider API keys in the environment (or a
`.env` file) rather than in `config.yaml`. Environment overrides use the
`VXORACLE_` prefix with `__` between sections and keys, e.g.
`VXORACLE_DOCORACLE__URL`, and the environment wins over `config.yaml`.

Cloud speech uses **Mistral (Voxtral)**: set the key as
`VXORACLE_MISTRAL__API_KEY`, or reuse the `MISTRAL_API_KEY` / `LLM_API_KEY` that
DocOracle already authenticates with, so one Mistral key covers STT, TTS and
DocOracle.

## Architecture

```
src/voxoracle/
├── audio/        # device enumeration, capture, playback, resampling, VAD
├── wakeword/     # wake-word detector (livekit-wakeword, "Hey Franz") + models
├── stt/          # cloud speech-to-text backends + protocol
├── tts/          # cloud text-to-speech backends + protocol
├── docoracle/    # typed HTTP client for /ask, /health, /info
├── session/      # conversation state machine, history, barge-in
├── config/       # settings schema + loading
├── cli.py        # `voxoracle run | ask | doctor | setup`
└── __main__.py
```

The `session` module is the orchestrator state machine; all I/O is injected so
it is testable with fakes and no real hardware.

## Development

```bash
uv sync
uv run pytest
uv run ruff check .
uv run basedpyright
pre-commit install   # run ruff, basedpyright, pytest and openspec on commit
```

Tests must run **without audio hardware**; use synthetic fixtures and injected
fakes rather than real devices or user data.

Behaviour is specified with [OpenSpec](https://github.com/Fission-AI/OpenSpec)
under `openspec/`. The change `add-voxoracle-core` defines the capability specs
(`voice-session`, `wake-word`, `cloud-stt`, `cloud-tts`, `docoracle-client`,
`device-audio`, `service-ops`).

```bash
npm install -g @fission-ai/openspec
openspec validate --all
```

## Project status

Experimental — just like DocOracle. Expect breaking changes; the API surface is
not stable yet.

## License

MIT. See [LICENSE](LICENSE).

## Acknowledgements

- [DocOracle](https://github.com/wuan/docoracle) by
  [wuan](https://github.com/wuan) — the RAG engine this project gives a voice
  to.
- [livekit-wakeword](https://github.com/livekit/livekit-wakeword) — local
  wake-word detection and the training pipeline behind `wakeword.onnx`
  (built on the same Google speech embeddings as
  [openWakeWord](https://github.com/dscripka/openWakeWord)).
