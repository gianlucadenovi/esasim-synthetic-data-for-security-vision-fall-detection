# Live test

The best box model plus the catalog's rules on a webcam, a video file or a stream: annotated live picture, alerts and an event log

Feed: Browser camera (wire a Camera view into the flow; it sends frames on channel camera), Video file (wire a video in) or Stream URL. Live channels: live (annotated picture) and alerts. Zones: one line per zone, name: x y; x y; ... with x, y between 0 and 1.

An [EsaSim](https://esacode.com/) blueprint block: it runs on a worker, in Python (`backend.py`, `def run(ctx)`).

| | |
|---|---|
| Block | `ws-live-test` · version 1 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |
| Runs on | Any worker, NVIDIA GPU |

## Inputs

| Port | Type | Description |
|---|---|---|
| `models` Models and cards | Files (pt, json) | Several connections. |
| `catalog` Catalog | Files (json, yaml) |  |
| `video` Video file | Files (mp4, mov, avi, mkv, webm) | Optional. |

## Outputs

| Port | Type | Description |
|---|---|---|
| `log` Event log | Table (csv) |  |
| `alerts` Alert frames | Files (jpg) |  |

## Settings

| Key | Type | Default | Description |
|---|---|---|---|
| `feed` Feed | select | `"Browser camera"` |  |
| `url` Stream URL or camera index | text | `"0"` |  |
| `channel` Browser camera channel | text | `"camera"` |  |
| `model` Model file | text | `"D_box.pt"` | A *_box.pt in assets/models; the first one if not found |
| `confidence` Confidence (operating point) | number | `0.35` |  |
| `rules` Rules (empty = all) | text | `""` |  |
| `zones` Zones (image fractions) | textarea | `"restricted: 0.55 0.55; 0.95 0.55; 0.95 0.98; 0.55 0.98\nloiter: 0.05 0.5; 0.45 0.5; 0.45 0.98; 0.05 0.98"` |  |
| `fps` Frames per second | number | `2` |  |
| `minutes` Stop after (minutes) | number | `10` |  |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
