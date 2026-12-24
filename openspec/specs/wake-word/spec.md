# wake-word Specification

## Purpose

Local wake-word detection recognizes "Hey Franz" on-device from 16 kHz microphone audio without cloud calls, using a configurable model and detection threshold.

## Requirements

### Requirement: Local wake-word detection with livekit-wakeword

The system SHALL detect the activation word "Hey Franz" locally using
livekit-wakeword's streaming ONNX model, without sending audio to any cloud
service for wake-word detection. Detection MUST emit a trigger event to the
session loop. The detector SHALL accept the 16 kHz mono frames produced by the
audio layer and forward them to the stateful model, which advances in 80 ms
steps and returns the highest score among the steps a call completed.

#### Scenario: Wake word is detected

- **WHEN** the "Hey Franz" wake-word model scores at or above the configured threshold for an audio frame
- **THEN** the detector emits a trigger event

#### Scenario: Wake word runs locally

- **WHEN** the always-on detector is running
- **THEN** no audio leaves the device for wake-word detection

### Requirement: Trained German wake-word model

The system SHALL use a purpose-trained "Hey Franz" model trained with
livekit-wakeword's pipeline (German synthetic speech, conv-attention classifier)
and exported as an ONNX classifier. The trained model MUST meet the acceptance
gate of at most 0.5 false positives per hour on German background audio before
it is deployed to the appliance.

#### Scenario: Model meets the acceptance gate

- **WHEN** the trained "Hey Franz" model is evaluated on held-out German background audio
- **THEN** its false-positive rate per hour is at most 0.5 and its recall is documented

### Requirement: Swappable wake-word model

The wake-word model MUST be selectable from configuration as a name or an
explicit ``.onnx`` path, so a retrained "Hey Franz" model can be installed
without code changes. A wake-word model is REQUIRED: when no model can be
resolved, the detector MUST raise a typed error naming the missing model, and
``doctor`` and session startup MUST fail fast with a clear operator-facing
message instead of falling back to any placeholder.

#### Scenario: Model comes from configuration

- **WHEN** a wake-word model name or path is configured
- **THEN** the detector loads that model

#### Scenario: Missing model is reported

- **WHEN** no configured wake-word model can be found
- **THEN** the detector raises a typed error naming the missing model and startup does not proceed

### Requirement: Configurable detection threshold

The detector MUST expose a configurable threshold so operators can trade
false activations against missed activations.

#### Scenario: Threshold is configurable

- **WHEN** the wake-word threshold is set in configuration
- **THEN** the detector uses that threshold when deciding whether to emit a trigger

#### Scenario: Higher threshold suppresses weak detections

- **WHEN** a low-confidence detection falls below a raised threshold
- **THEN** no trigger event is emitted

### Requirement: Lightweight always-on path

The always-on wake-word path MUST remain lightweight enough for the Raspberry Pi
3 and MUST NOT perform cloud calls or heavy model inference.

#### Scenario: Idle resource use

- **WHEN** the device is idle and only listening for the wake word
- **THEN** STT, TTS, and DocOracle are not invoked

### Requirement: Runtime backend

The wake-word runtime MUST use livekit-wakeword's streaming ONNX inference on the
target 64-bit Raspberry Pi OS (aarch64), where ``onnxruntime`` is available.
Because the model streams in 80 ms steps, CPU cost and detection latency MUST be
verified on the Raspberry Pi 3 so that the always-on path stays within the
device's CPU budget with documented detection latency.

#### Scenario: ONNX backend on the target

- **WHEN** the wake-word detector runs on 64-bit Raspberry Pi OS
- **THEN** detection uses the ``onnxruntime`` ONNX backend

#### Scenario: Streaming inference fits the device budget

- **WHEN** the detector runs on the Raspberry Pi 3
- **THEN** measured inference cost stays within the documented CPU budget and detection latency is documented

#### Scenario: Detection verified on target hardware

- **WHEN** the activation word "Hey Franz" is spoken to the target device
- **THEN** detection triggers reliably with a documented threshold
