# Generation plan

Which sources make data (render, text-to-video or both), how many frames per event, scale and seed

Wire Plan into the Scene simulator and the Prompt builder. A source that is not chosen makes nothing. Raise Scale to go from a small first run to the full one.

An [EsaSim](https://esacode.com/) blueprint block: it runs on a worker, in Python (`backend.py`, `def run(ctx)`).

| | |
|---|---|
| Block | `ws-generation-plan-2` · version 1 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |
| Runs on | Any worker |

## Outputs

| Port | Type | Description |
|---|---|---|
| `plan` Plan | Files (json) |  |

## Settings

| Key | Type | Default | Description |
|---|---|---|---|
| `source` Source | select | `"render"` |  |
| `frames_render` Rendered frames per event | number | `1500` | Positives per event; hard negatives in the same amount |
| `frames_t2v` Text-to-video frames per event | number | `50` |  |
| `scale` Scale | number | `0.1` |  |
| `seed` Seed | number | `1` |  |
| `seconds_t2v` Text-to-video clip seconds | number | `5` |  |
| `t2v_minutes_per_clip` Expected GPU-minutes per video clip | number | `8` |  |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
