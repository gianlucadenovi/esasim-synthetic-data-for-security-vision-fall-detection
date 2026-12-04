# Scene simulator

Synthetic CCTV clips of the catalog's events in MuJoCo (G1 actors, props, fixed cameras, randomized conditions) with exact labels

Wire the Event catalog's Catalog output into Catalog and a Generation plan into Plan. Preview: one demo clip in the chosen Environment, every camera streamed live on telemetry channels cam1–cam4, and a top-down scene for the 3D view. Generate: positives and hard negatives of every chosen event in equal amounts, frames at 2 fps with YOLO polygon labels, keypoints for pose tasks, and one metadata record per frame (meta/render.jsonl). No event-specific code: everything comes from the catalog.

An [EsaSim](https://esacode.com/) blueprint block: it runs on a worker, in Python (`backend.py`, `def run(ctx)`).

| | |
|---|---|
| Block | `ws-scene-simulator` · version 1 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |
| Runs on | Any worker |

## Inputs

| Port | Type | Description |
|---|---|---|
| `catalog` Catalog | Files (json, yaml) |  |
| `plan` Plan | Files (json) | Optional. |

## Outputs

| Port | Type | Description |
|---|---|---|
| `frames` Frames and labels | Files (jpg, txt, jsonl, json) |  |
| `previews` Previews | Files (jpg, jsonl) |  |
| `table` Labels per class | Table (csv) |  |
| `metrics` Metrics | Metrics (json) |  |
| `scene` Top-down scene | 3D scene (json) |  |

## Settings

| Key | Type | Default | Description |
|---|---|---|---|
| `mode` Mode | select | `"Generate"` |  |
| `environment` Environment (preview) | text | `"warehouse"` | warehouse, parking_lot, lobby or any environment of the catalog |
| `frames_per_event` Frames per event (without a plan) | number | `150` |  |
| `width` Width | number | `960` |  |
| `height` Height | number | `540` |  |
| `seed` Seed (without a plan) | number | `1` |  |
| `min_pixels` Smallest label (pixels) | number | `120` |  |
| `keep_unrelated` Keep unrelated frames | number | `0.25` | Share of frames that show neither the positive nor the look-alike that are kept |
| `previews` Preview images | number | `150` |  |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
