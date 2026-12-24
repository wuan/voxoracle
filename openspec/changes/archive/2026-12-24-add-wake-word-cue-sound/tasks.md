# Tasks

## 1. Cue synthesis and player

- [x] 1.1 Add `src/voxoracle/audio/cue.py` with a synthesized ~120 ms two-tone chime (fade in/out, modest gain) and a `Cue` protocol / `CuePlayer` that calls `output.start()` and writes the cue to the shared `AudioOutput` off the event loop; verify unit tests cover sample shape/rate/duration, no clipping, and that a fake output receives the samples
- [x] 1.2 Verify `CuePlayer.play()` is best effort: a fake output that raises is logged and swallowed without propagating

## 2. Session integration

- [x] 2.1 Inject optional `cue` collaborator into `VoiceSession` and play it before recording on wake-word and barge-in turns (not on follow-up windows or IDLE); verify tests assert the cue plays before `_record`, on barge-in after the answer is interrupted, and never on silent follow-up
- [x] 2.2 Drain frames captured during the cue plus `ECHO_GUARD_SECONDS` (~50 ms) through the existing single frame reader before recording; verify a fake input with timestamped frames shows the cue/echo frames are dropped and recording starts clean
- [x] 2.3 Verify a cue playback failure does not block, abort, or fail the turn and the session proceeds to record

## 3. Configuration and wiring

- [x] 3.1 Add `wakeword.cue_sound: bool = True` to `WakeWordSettings`, wire the `CuePlayer` in `session/build.py` only when enabled, and document the toggle in `config.example.yaml` and `README.md`; verify config tests cover default/enabled/disabled and that when disabled no cue plays and no drain delay is added
- [x] 3.2 Verify `build_session` tests with fake output assert the cue is wired when enabled and omitted when disabled

## 4. On-device verification

- [x] 4.1 Verify on the Raspberry Pi 3 that the cue is audible, the recorded utterance after the cue is clean (no chime/echo in the STT input), and tune `ECHO_GUARD_SECONDS` if needed; record the measured delay and guard value in the change notes

## Workflow follow-up

- Archive `add-voxoracle-core` first so its `voice-session` spec exists, then archive this change after review requirements are satisfied.
- Verify the archived result.
