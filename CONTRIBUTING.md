# Contributing to VoxOracle

This guide covers development from a source checkout. For the normal PyPI
installation, see [README.md](README.md).

## Development setup

Requirements:

- Python 3.13+ (provided by `uv`)
- [uv](https://docs.astral.sh/uv/)
- A running DocOracle server for end-to-end checks (not needed for the test suite)

```bash
git clone https://github.com/wuan/voxoracle.git
cd voxoracle
uv sync
```

Run the CLI from the checkout:

```bash
uv run voxoracle setup
uv run voxoracle doctor
uv run voxoracle run
uv run voxoracle ask "…"
```

The wake-word model is not committed; place your own model at
`models/wakeword.onnx` or set `wakeword.model` to an explicit `.onnx` path.

## Checks and tooling

```bash
uv run ruff check .
uv run basedpyright
uv run pytest --cov=voxoracle --cov-report=term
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

## Deploying from a source checkout

The reference appliance is a Raspberry Pi 3 (`ariana`) running 64-bit
(aarch64) Raspberry Pi OS, Debian trixie, with `uv` in `~/.local/bin` and the
native Python 3.13. Everything is scoped to the invoking user (`voxoracle`); no
path is hardcoded to root.

### Reference hardware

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

### Source installer

```bash
# From a checkout (installs this working copy):
VOXORACLE_SOURCE=$(pwd) ./deploy/install.sh

# Or, on the Pi, straight from GitHub (clones/pulls into ~/voxoracle):
./deploy/install.sh
```

The installer finds `uv` (installing it if missing), runs `uv sync --frozen`,
writes `config.yaml` and `.env` from the examples **without overwriting**
existing files, and installs + enables the `voxoracle` systemd service.

The service needs a wake-word model at `models/wakeword.onnx`; until one is
installed, `voxoracle` exits with a clear error and systemd retries with
backoff (`Restart=on-failure`).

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
