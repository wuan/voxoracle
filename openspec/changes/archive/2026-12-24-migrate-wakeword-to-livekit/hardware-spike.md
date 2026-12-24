# Hardware Spike: livekit-wakeword on Raspberry Pi 3

Measured on `ariana` (Raspberry Pi 3, Cortex-A53, 64-bit Raspberry Pi OS) with
`livekit-wakeword 2.2.0`, `onnxruntime 1.32.0`, `numpy 2.5.5`, pinned to one
core (`taskset -c 0`, intra/inter-op threads = 1), 30 s synthetic audio per run,
model `models/wakeword.onnx` (FP32).

## Context

The original design assumed livekit-wakeword 0.3.x's stateless windowed
`predict()` over a ~2 s window with a configurable `stride_frames`. The repo
actually uses livekit-wakeword 2.2.0, whose model is stateful streaming: each
80 ms of audio is one ONNX step, and `predict()` completes the steps covered by
the audio chunk passed to it. Total ONNX work is therefore ~12.5 steps/s
regardless of how audio is chunked; chunking ("stride") only batches steps and
changes call latency/jitter and trigger reporting delay.

## Measurements (FP32)

| Model | stride (30 ms frames) | chunk | p50 | p95 | max | CPU duty |
|---|---:|---:|---:|---:|---:|---:|
| `models/wakeword.onnx` | 4 | 120 ms | 17.3 ms | 33.2 ms | 33.4 ms | 20.7% |
| `models/wakeword.onnx` | 6 | 180 ms | 34.3 ms | 58.7 ms | 73.3 ms | 22.3% |
| `models/wakeword.onnx` | 8 | 240 ms | 51.1 ms | 52.2 ms | 91.1 ms | 21.6% |

CPU duty is the fraction of one core used over the audio duration.

## Decision

- **Variant:** FP32. It leaves ~79% of one core free, so there is no CPU need
  for INT8. No INT8 ONNX export was produced: livekit-wakeword 2.2.0's
  `train --type standard` exports only FP32 ONNX (the `--quantize`/INT8 step in
  the original task text referred to 0.3.x).
- **Stride:** `stride_frames = 4` (120 ms chunks) if batching is used. It has
  the best latency margin (p95 33.2 ms, max 33.4 ms against a 120 ms cadence).
- **Runtime note:** the current 2.2 detector has no `stride_frames` setting; it
  calls `predict()` on every 30 ms capture frame, which executes one ~17 ms ONNX
  step per 80 ms of audio (~21% duty). Detection latency is approximately 80 ms
  of audio accumulation plus ~17 ms compute (~100 ms worst case). A batched
  stride-4 call would add up to 120 ms chunking delay plus 33 ms compute.
