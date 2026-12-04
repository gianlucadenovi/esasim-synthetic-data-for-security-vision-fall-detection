# Prompt builder

Text-to-video prompts for the catalog's events (positives and hard negatives) from its templates and vocabulary

Wire the Event catalog and the Generation plan in, and Prompts into the Text to video (skippable) block. With the plan's source = render the table is empty and no video is made. Its metrics give the expected GPU-hours before anything runs.

An [EsaSim](https://esacode.com/) blueprint block: it runs on a worker, in Python (`backend.py`, `def run(ctx)`).

| | |
|---|---|
| Block | `ws-prompt-builder` · version 1 |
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
| `prompts` Prompts | Table (csv) |  |
| `metrics` Estimate | Metrics (json) |  |

## Settings

| Key | Type | Default | Description |
|---|---|---|---|
| `frames_per_event` Frames per event (without a plan) | number | `50` |  |
| `seconds` Clip seconds (without a plan) | number | `5` |  |
| `expected_kept` Expected share of clips kept | number | `0.65` |  |
| `seed` Seed (without a plan) | number | `1` |  |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
