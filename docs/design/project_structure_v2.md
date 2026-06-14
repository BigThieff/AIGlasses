# Project Structure v2

This document describes the preferred structure for turning the current prototype into a cleaner AI glasses system project.

## Design Goals

- Keep executable entrypoints thin
- Keep reusable code importable and testable
- Separate generated data from model assets
- Separate configuration from code
- Leave room for future device adaptation

## Recommended Layout

```text
GoogleMediaPipe/
├── AI_Glasses_Gaze_Tracking_Plan.md
├── README.md
├── apps/
│   ├── camera_preview.py
│   ├── calibration_capture.py
│   └── live_gaze_preview.py
├── configs/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── calibration/
│   └── demo/
├── docs/
│   ├── design/
│   ├── experiments/
│   └── reports/
├── models/
├── scripts/
│   ├── evaluation/
│   ├── capture/
│   └── utils/
├── src/
│   └── gaze_tracking/
│       ├── calibration/
│       ├── filtering/
│       ├── tracking/
│       ├── evaluation/
│       └── runtime/
└── tests/
```

## What Each Layer Means

- `apps/`: thin command-line or GUI entrypoints that wire together the core pieces
- `src/gaze_tracking/`: reusable business logic, filtering, mapping, and runtime helpers
- `scripts/`: experimental and maintenance utilities while the project is still evolving
- `configs/`: editable runtime parameters and presets
- `models/`: downloaded or exported model artifacts
- `data/`: generated samples, calibration outputs, and processed datasets

## Why This Structure Helps

The current prototype already works, but the split above makes it easier to:

- replace models without changing code
- compare experiments consistently
- move toward an SDK or service architecture later
- keep device-specific logic separate from core tracking logic

## Migration Strategy

Do not move everything at once.

1. First separate model assets and config files
2. Then introduce a real importable package under `src/gaze_tracking/`
3. Finally move entrypoints into a thin `apps/` layer if the project grows beyond scripts