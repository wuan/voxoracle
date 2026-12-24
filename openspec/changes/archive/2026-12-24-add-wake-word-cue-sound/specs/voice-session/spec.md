# Spec Delta: voice-session

## ADDED Requirements

### Requirement: Wake-word confirmation cue

When the wake word triggers a turn, the system SHALL play a short audible
confirmation cue before recording starts so the user knows when to speak. The
same cue MUST play on a barge-in wake-word trigger, after the answer is
interrupted and before the new question is recorded. Silent follow-up windows and
IDLE MUST NOT emit a cue.

#### Scenario: Cue plays on wake-word trigger

- **WHEN** the wake word is detected while the session is listening in IDLE
- **THEN** the session plays the confirmation cue before starting to record

#### Scenario: Cue plays on barge-in

- **WHEN** the wake word is detected during SPEAKING and interrupts the answer
- **THEN** playback stops, the confirmation cue plays, and recording of the new question begins afterward

#### Scenario: No cue without a wake trigger

- **WHEN** a silent follow-up window opens or the session sits in IDLE
- **THEN** no confirmation cue is played

### Requirement: Cue does not contaminate the recording

Audio captured from the microphone while the confirmation cue plays, plus a
short echo-guard tail, MUST be discarded before recording starts so the cue and
its room echo do not enter the utterance sent to speech-to-text.

#### Scenario: Clean recording start after cue

- **WHEN** the confirmation cue finishes playing and recording begins
- **THEN** frames captured during the cue and the echo-guard tail are dropped and the recorded utterance does not include the cue

#### Scenario: Single reader preserved

- **WHEN** frames are discarded during the pre-record cue and drain step
- **THEN** the same capture path remains the only reader of the input stream

### Requirement: Cue failure is best effort

A failure while playing the confirmation cue MUST be logged and MUST NOT block,
abort, or fail the turn, and MUST NOT prevent listening for the wake word again.

#### Scenario: Cue playback fails

- **WHEN** the audio output raises an error while playing the cue
- **THEN** the session logs the failure and still records the user's question

### Requirement: Cue sound is configurable

The confirmation cue MUST be enabled by default and MUST be disableable through
configuration. When disabled, no cue is played and no cue-length delay is added
before recording.

#### Scenario: Cue disabled in configuration

- **WHEN** the confirmation cue is disabled in the configuration
- **THEN** a wake-word trigger proceeds directly to recording without playing a cue or waiting for its drain
