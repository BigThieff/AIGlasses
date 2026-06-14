# Pending Modules

This document lists the modules that still need to be added before the project can become a commercial-grade AI glasses framework or SDK.

## 1. Runtime SDK Layer

Goal: expose a stable API that other apps or products can depend on.

Planned modules:

- `GazeTracker`: top-level gaze tracking service
- `CalibrationManager`: calibration workflow and profile management
- `DeviceProfile`: camera, lens, and hardware capability description
- `SessionManager`: lifecycle management, startup, shutdown, and recovery
- `ResultSchema`: normalized output format for gaze, head pose, and confidence

## 2. Device Adaptation Layer

Goal: adapt the same framework to different glasses hardware and camera layouts.

Planned modules:

- camera backend abstraction
- front-camera vs. dual-eye-camera support
- IMU fusion hooks
- device performance and thermal profiles
- lens and mounting offset compensation

## 3. Tracking and Estimation Layer

Goal: improve accuracy and robustness across users and environments.

Planned modules:

- face and eye landmark extraction
- iris and pupil stabilization
- head pose estimation
- gaze vector estimation
- gaze-to-screen or gaze-to-object mapping
- blink and occlusion handling
- temporal filtering and recovery

## 4. Calibration Layer

Goal: make the framework easy to tune per user and per device.

Planned modules:

- guided calibration UI / flow
- 5-point and 9-point calibration presets
- per-user calibration profile storage
- calibration quality scoring
- calibration replay and recalibration

## 5. Recording and Replay Layer

Goal: support reproducible experiments and customer debugging.

Planned modules:

- session recorder
- feature dump exporter
- offline replay engine
- experiment manifest writer
- annotated report generator

## 6. Configuration Layer

Goal: move tunable values out of code.

Planned modules:

- runtime config loader
- device-specific overrides
- filter parameter presets
- calibration defaults
- exportable experiment profiles

## 7. Packaging and Distribution Layer

Goal: prepare the project for commercial delivery.

Planned modules:

- Python package or wheel build
- SDK-style API documentation
- versioned release artifacts
- model asset management
- reproducible environment setup

## 8. Productization Layer

Goal: support real sales, integration, and support workflows.

Planned modules:

- integration samples
- customer demo app
- license / activation strategy
- telemetry and diagnostics hooks
- update and compatibility policy

## 9. Recommended Build Order

Primary order for the commercial framework path:

1. Freeze the runtime output schema
2. Extract a stable SDK-like API
3. Add device abstraction
4. Add calibration profile management
5. Add configuration presets
6. Add recording and replay
7. Add packaging and release pipeline
8. Add productization hooks

Algorithm refinement can continue in parallel, but should not block the framework shape above.

## 10. Current Status

At the moment, the repository is best described as:

- a working prototype
- a reusable core algorithm library in progress
- not yet a complete SDK
- not yet a commercial framework

The existing code is valuable because it already proves the main sensing and calibration loop, but it still needs packaging, API stability, device abstraction, and product-level lifecycle management before it can be sold as a framework.