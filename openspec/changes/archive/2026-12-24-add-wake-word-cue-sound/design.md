# Design: add-wake-word-cue-sound

## Context

See proposal.md for motivation and specs/voice-session/spec.md for the behavior
contract. Relevant current state:

- `VoiceSession` (`src/voxoracle/session/machine.py`) triggers turns in two
  places: `_listen_for_wake()` in IDLE and `_watch_for_barge_in()` during
  `_speak()` (which returns `_After.NEW_TURN`). Follow-up windows start a turn
  without a wake trigger.
- `SpeechPlayer` (`src/voxoracle/tts/player.py`) owns the single `AudioOutput`
  and is not re-entrant; it writes resampled PCM via `AudioOutput.write`,
  supports `start()`/`abort()`, and already leaves the output aborted after a
  barge-in (`_output_aborted`) to be restarted by the next `speak()`.
- `SoundDeviceInput` runs its PortAudio stream continuously from construction;
  `read_frame()` drains a buffer that fills even when the session is not
  reading. A cue played without draining therefore leaks into the first frames
  of recording.
- All collaborators are injected so tests run without audio hardware.

## Goals / Non-Goals

**Goals:**

- Synthesized, dependency-free cue; best-effort playback; deterministic
  timing; hardware-free tests; no change to the always-on wake-word CPU path.

**Non-Goals:**

- Configurable WAV/path or custom sound files (deferred).
- Different cues per trigger type.
- Volume control beyond a fixed modest gain.

## Decisions

### D1: Synthesize the cue in code (`src/voxoracle/audio/cue.py`)

Generate a ~120 ms two-tone chime as int16 PCM with fade-in/out (no clicks), at
a modest amplitude. Expose the sample array + rate and a `duration_seconds`
property. No asset file, no package-data changes, no new dependency.

*Alternative considered*: bundle a WAV and add package-data config in
`pyproject.toml` — deferred until operator-customizable sounds are wanted.

### D2: Separate injected `Cue` collaborator, not part of `Speaker`

Define a small protocol (`async def play(self) -> None`, `duration_seconds`) and
a `CuePlayer(output: AudioOutput, samples, sample_rate)` implementation that
calls `output.start()` (idempotent) and writes in slices off the event loop via
`asyncio.to_thread`, reusing the same `AudioOutput` as `SpeechPlayer`.
`VoiceSession` takes an optional `cue`; `None` means disabled (no play, no
drain). `build_session` constructs it from the shared output and the config
toggle.

*Alternative considered*: extend `SpeechPlayer` with a cue method — rejected
because it couples a TTS player to a non-speech sound and `SpeechPlayer` is
explicitly non-reentrant. Sequencing is safe because the session awaits the
interrupted `speak()` to completion before playing the cue; calling the
idempotent `start()` also recovers from the barge-in abort, and the next
`speak()` restarts idempotently too.

### D3: Cue before record, with an input drain and echo guard

In `_run_turn_chain`, mark wake-triggered and barge-in turns as needing a cue;
follow-up turns do not. Before `_record()`, if a cue is configured: await
`cue.play()` (best effort, exceptions logged and swallowed), then drop
`ceil((cue.duration_seconds + ECHO_GUARD_SECONDS) * sample_rate / frame_samples)`
frames by calling the session's existing frame reader (`_next_frame` via a
single reader path, checking stop), then start recording. This removes both
frames captured while the cue played and the room-echo tail. `ECHO_GUARD_SECONDS`
starts at ~0.05 s and is tuned on the Pi 3. When disabled or cue is `None`,
there is no delay and no drain.

*Alternative considered*: play concurrently with recording — rejected; the cue
would enter the utterance. *Alternative considered*: stop/restart the input
stream around the cue — rejected as more invasive and slower on PortAudio than
draining frames.

### D4: Config toggle `wakeword.cue_sound` (default `true`)

Boolean in `WakeWordSettings` (env `VXORACLE_WAKEWORD__CUE_SOUND`), documented
in `config.example.yaml`/README. Startup builds the `CuePlayer` only when
enabled. *Alternative considered*: `audio.cue` — the cue is a wake-word
behavior, so it lives in the wakeword section.

## Risks / Trade-offs

- [Added delay before recording (~120 ms + ~50 ms guard)] → acceptable; the user
  is only starting to speak after the cue, and the delay is bounded and
  documented.
- [Speaker-to-mic echo longer than the guard on some hardware] → guard is a
  tunable constant; tune on the Pi 3 and verify the recorded utterance is clean.
- [Cue write races with the voice output device] → session awaits `speak()`
  completion before cueing and awaits cue before recording; only one writer at
  a time.
- [Cue failure on a flaky output device] → playback is best effort (logged,
  swallowed) and never blocks the turn.

## Migration Plan

Land code/config/docs/tests on the existing session; update `add-voxoracle-core`
archive ordering (archive it before this change so its `voice-session` spec
exists). Rollback is reverting the commit; the default-on toggle lets operators
disable the cue immediately if needed.

## Open Questions

- Exact echo-guard length and gain — tuned on the Pi 3; does not change the
  specs or task breakdown.
