# Proposal: add-wake-word-cue-sound

## Why

The appliance gives no audible feedback when "Hey Franz" is detected, so the
user does not know when the device has started listening and may begin speaking
too early (while the detector is still completing) or too late.

## What Changes

- Play a short synthesized confirmation chime (~120 ms two-tone, fade in/out,
  modest volume) immediately after a wake-word trigger and before recording
  starts, so the user knows when to speak.
- Play the same cue on barge-in (wake word heard during playback), after the
  answer is interrupted and before recording the new question. Silent follow-up
  windows and IDLE emit no cue.
- Discard microphone frames captured while the cue plays (plus a short echo-guard
  tail) before recording, so the chime and its room echo do not leak into the
  utterance sent to STT.
- The cue is best-effort: a playback failure is logged and swallowed and never
  blocks or terminates a turn.
- Add a configuration toggle to disable the cue sound (default: enabled).
- Synthesize the cue in code; no binary asset and no new dependency. A
  configurable WAV/path is explicitly deferred to a later change.

## Capabilities

### New Capabilities

(none)

### Modified Capabilities

- `voice-session`: adds the wake-word confirmation cue behavior (trigger points,
  clean recording start, best-effort failure handling, config toggle).

## Impact

- **Code**: `src/voxoracle/session/machine.py` (cue collaborator/protocol, hook
  points before recording, input drain), `src/voxoracle/session/build.py` (wire
  the cue to the audio output), a new small cue module (e.g.
  `src/voxoracle/audio/cue.py`), `src/voxoracle/config` (toggle field),
  `config.example.yaml`, `README.md`, tests (`test_session.py`,
  `test_session_build.py`, config/cue tests).
- **Dependencies**: none added (numpy already present).
- **Ops/hardware**: adds a small fixed delay (~cue length + echo guard) before
  recording; echo-guard length tuned on the Raspberry Pi 3.
- **Archive ordering**: this delta targets the `voice-session` spec created by
  `add-voxoracle-core`; archive `add-voxoracle-core` first.
