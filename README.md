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
- `sounddevice` needs the PortAudio shared library. On Raspberry Pi OS it is
  usually present; if `voxoracle doctor` reports it missing, install it
  permanently with `sudo apt install libportaudio2`.
- Verify audio and detection behavior on real hardware before relying on a
  backend.

## Prerequisites

- A Raspberry Pi 3 running 64-bit (aarch64) Debian-based Raspberry Pi OS, with
  a USB microphone and a speaker.
- A running DocOracle server (Python 3.12+, with documentation ingested):

  ```bash
  docoracle serve --host 0.0.0.0 --port 8000
  ```

- [uv](https://docs.astral.sh/uv/) to install VoxOracle; it provides the
  Python 3.13+ interpreter regardless of the version shipped by the OS.

## Quick start (from PyPI)

This is the normal way to install VoxOracle on the device. The PyPI package
contains the application only; **each operator prepares their own wake-word
model** (see step 3).

### 1. Install VoxOracle

```bash
# Install uv if it is not already available
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install the voxoracle CLI and its dependencies
uv tool install voxoracle
```

`uv` installs the `voxoracle` command into `~/.local/bin`; make sure that
directory is on your `PATH`. Upgrade later with `uv tool upgrade voxoracle`.

### 2. Create a working directory and configuration

VoxOracle reads `config.yaml`, `.env` and `models/` relative to the **current
working directory**. Create a dedicated directory for the appliance:

```bash
mkdir -p ~/voxoracle
cd ~/voxoracle

# Download the example configuration and environment file
curl -fsSL https://raw.githubusercontent.com/wuan/voxoracle/main/config.example.yaml -o config.yaml
curl -fsSL https://raw.githubusercontent.com/wuan/voxoracle/main/deploy/.env.example -o .env
chmod 600 .env
```

Edit `config.yaml` and set `docoracle.url` to your DocOracle server. Edit `.env`
and set one of `MISTRAL_API_KEY` or `LLM_API_KEY` to your Mistral API key (see
[Configuration](#configuration) for every option).

### 3. Provide a wake-word model

The trained wake-word model (`wakeword.onnx`) is **not part of the PyPI release
or the repository**; each operator prepares their own. It is **required** —
`voxoracle doctor` and session startup fail fast until it is installed.

If you already have a model, place it in the working directory:

```bash
mkdir -p models
cp /path/to/your/wakeword.onnx models/wakeword.onnx
# or set wakeword.model to an explicit .onnx path in config.yaml
```

To train your own, do it off-device on a fast machine with livekit-wakeword 2.x
(the `train` extra pulls PyTorch and is not installed on the Pi; training needs
LiveKit Cloud credentials for TTS). Fetch the training recipe from the
repository:

```bash
cd ~/voxoracle
curl -fsSL https://raw.githubusercontent.com/wuan/voxoracle/main/training/wakeword.yaml -o wakeword.yaml

uv tool install "livekit-wakeword[train]"
livekit-wakeword setup -c wakeword.yaml --eval   # data + held-out set
livekit-wakeword train -c wakeword.yaml --type standard
livekit-wakeword eval  -c wakeword.yaml
cp output/wakeword.onnx ~/voxoracle/models/wakeword.onnx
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

### 4. Prepare, verify and run

Run these commands from `~/voxoracle` (the working directory with `config.yaml`,
`.env` and `models/`):

```bash
voxoracle setup    # create runtime directories and report model status
voxoracle doctor   # check settings, audio devices, model, DocOracle and Mistral key
voxoracle run      # start the always-on voice session (Ctrl-C to stop)
```

`voxoracle doctor` exits non-zero if any hard check fails.

## Usage

The CLI is the operator surface of the headless device:

```bash
voxoracle run      # run the always-on voice session loop
voxoracle ask "…"  # ask DocOracle a question in text mode (no audio)
voxoracle doctor   # check devices, models, configuration and connectivity
voxoracle setup    # prepare runtime directories and report model status
```

## Run as a systemd service

On the Raspberry Pi, run VoxOracle as a per-user systemd service so it starts on
boot. From the working directory `~/voxoracle`:

```bash
mkdir -p ~/.config/systemd/user
cat > ~/.config/systemd/user/voxoracle.service <<'EOF'
[Unit]
Description=VoxOracle voice appliance (wake word -> STT -> DocOracle /ask -> TTS)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=%h/voxoracle
EnvironmentFile=-%h/voxoracle/.env
ExecStart=%h/.local/bin/voxoracle run
Restart=on-failure
RestartSec=5
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=default.target
EOF

systemctl --user daemon-reload
systemctl --user enable --now voxoracle
sudo loginctl enable-linger "$USER"   # start on boot without a login
```

Useful commands:

```bash
systemctl --user status voxoracle
journalctl --user -u voxoracle -f
```

If `uv` installed the `voxoracle` command somewhere other than
`~/.local/bin/voxoracle`, adjust `ExecStart` to the path printed by
`command -v voxoracle`.

## Bluetooth speaker (optional)

VoxOracle can play answers through an A2DP Bluetooth speaker while keeping the
USB microphone for capture. On 64-bit Raspberry Pi OS:

1. Unblock Bluetooth and pair/trust the speaker with BlueZ (`XX:XX:XX:XX:XX:XX`
   is the speaker's MAC address):

   ```bash
   sudo rfkill unblock bluetooth
   bluetoothctl
   [bluetooth]# power on
   [bluetooth]# scan on
   [bluetooth]# pair XX:XX:XX:XX:XX:XX
   [bluetooth]# trust XX:XX:XX:XX:XX:XX
   [bluetooth]# connect XX:XX:XX:XX:XX:XX
   [bluetooth]# quit
   ```

2. Install PipeWire and disable BlueALSA if it was installed previously, so
   both do not compete for the A2DP endpoint:

   ```bash
   sudo apt install pipewire pipewire-pulse wireplumber pipewire-alsa libspa-0.2-bluetooth
   sudo systemctl disable --now bluealsa bluealsa-aplay
   sudo loginctl enable-linger "$USER"
   ```

   On a headless Pi, disable WirePlumber's seat monitoring so its Bluetooth
   monitor starts without an active desktop login. Without this override,
   WirePlumber does not register the A2DP endpoints and `bluetoothctl connect`
   fails with `br-connection-profile-unavailable`:

   ```bash
   mkdir -p ~/.config/wireplumber/wireplumber.conf.d
   cat > ~/.config/wireplumber/wireplumber.conf.d/51-headless-bluetooth.conf <<'EOF'
   wireplumber.profiles = {
     main = {
       monitor.bluez.seat-monitoring = disabled
     }
   }
   EOF
   ```

   Enable the user services:

   ```bash
   systemctl --user enable --now pipewire pipewire-pulse wireplumber
   ```

   Check the sinks and make the Bluetooth speaker the default output:

   ```bash
   wpctl status
   wpctl set-default <sink-id>   # ID of the Bluetooth speaker sink
   ```

   If the speaker was already connected before enabling WirePlumber, reconnect
   it so the audio endpoint is picked up:

   ```bash
   bluetoothctl disconnect XX:XX:XX:XX:XX:XX
   bluetoothctl --timeout 20 connect XX:XX:XX:XX:XX:XX
   wpctl status
   ```

3. Point VoxOracle at the Bluetooth output while keeping the USB microphone:

   ```bash
   cd ~/voxoracle
   voxoracle doctor
   ```

   With PipeWire active, `doctor` lists a `pipewire` output device and routes
   the ALSA `default` device through PipeWire to the current default sink (the
   Bluetooth speaker). Set `audio.output_device` in `config.yaml` to `default`
   (or `pipewire`), and keep `audio.input_device` on the USB microphone:

   ```yaml
   audio:
     input_device: USB PnP Sound Device
     output_device: default   # PipeWire default sink, set with wpctl
   ```

After powering the speaker on or reconnecting it, ensure it is connected with
`bluetoothctl --timeout 20 connect XX:XX:XX:XX:XX:XX`, then verify with
`voxoracle doctor`.

## Configuration

VoxOracle reads its settings from `config.yaml`. Start from the
[example](https://github.com/wuan/voxoracle/blob/main/config.example.yaml):

```bash
curl -fsSL https://raw.githubusercontent.com/wuan/voxoracle/main/config.example.yaml -o config.yaml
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
  cue_sound: true             # Short confirmation chime after the wake word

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
  model: voxtral-mini-tts-3-0  # Voxtral TTS 3
  language: de                 # Selects the default preset voice when voice is null
  voice: null                  # null -> German preset voice_481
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

With `wakeword.cue_sound: true` (default), VoxOracle plays a short confirmation
chime after the wake word and on barge-in before recording starts, and drops
microphone frames captured during the chime so it does not enter the utterance.
Set `wakeword.cue_sound: false` (or `VXORACLE_WAKEWORD__CUE_SOUND=false`) to
record immediately without playing the chime or waiting for its drain.

For detailed diagnostics, set `logging.level: DEBUG` (or
`VXORACLE_LOGGING__LEVEL=DEBUG`). Debug logs include audio stream settings,
wake-word scores against the configured threshold, session state transitions,
and recording details.

```bash
# .env
MISTRAL_API_KEY=...            # or LLM_API_KEY (the key DocOracle already uses)
VXORACLE_DOCORACLE__URL=http://192.168.0.10:8000   # your DocOracle on the LAN
```

Cloud speech uses **Mistral (Voxtral)**: set the key as
`VXORACLE_MISTRAL__API_KEY`, or reuse the `MISTRAL_API_KEY` / `LLM_API_KEY` that
DocOracle already authenticates with, so one Mistral key covers STT, TTS and
DocOracle. The Mistral key is resolved in this order: `mistral.api_key`
(config/`.env`/`VXORACLE_MISTRAL__API_KEY`), then `MISTRAL_API_KEY`, then
`LLM_API_KEY`. `voxoracle doctor` reports *found/missing* and the source —
never the key.

## Development

To run from a source checkout, run tests/linters, or deploy from a checkout with
`deploy/install.sh`, see [CONTRIBUTING.md](https://github.com/wuan/voxoracle/blob/main/CONTRIBUTING.md).

## Project status

Experimental — just like DocOracle. Expect breaking changes; the API surface is
not stable yet.

## License

MIT. See [LICENSE](https://github.com/wuan/voxoracle/blob/main/LICENSE).

## Acknowledgements

- [DocOracle](https://github.com/wuan/docoracle) by
  [wuan](https://github.com/wuan) — the RAG engine this project gives a voice
  to.
- [livekit-wakeword](https://github.com/livekit/livekit-wakeword) — local
  wake-word detection and the training pipeline behind `wakeword.onnx`
  (built on the same Google speech embeddings as
  [openWakeWord](https://github.com/dscripka/openWakeWord)).
