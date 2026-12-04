# Merge and split

One dataset from rendered, text-to-video and real frames: curation flags applied, split by clip (never by frame), before/after report

Wire the frames of the Scene simulator (Render), the Auto-labeller (Text to video) and the Real data block (Real), the tables of Image quality check and Find duplicates (Flags), and the Event catalog. Real test frames go to test_real, which no training variant reads. Fails if a clip lands in two splits.

An [EsaSim](https://esacode.com/) blueprint block: it runs on a worker, in Python (`backend.py`, `def run(ctx)`).

| | |
|---|---|
| Block | `ws-merge-and-split` · version 1 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |
| Runs on | Any worker |

## Inputs

| Port | Type | Description |
|---|---|---|
| `render` Render | Files | Several connections. Optional. |
| `t2v` Text to video | Files | Several connections. Optional. |
| `real` Real | Files | Several connections. Optional. |
| `flags` Flags | Table (csv) | Several connections. Optional. |
| `catalog` Catalog | Files (json, yaml) |  |

## Outputs

| Port | Type | Description |
|---|---|---|
| `dataset` Dataset | Files (jpg, txt, csv, json) |  |
| `report` Report | Table (csv, md) |  |

## Settings

| Key | Type | Default | Description |
|---|---|---|---|
| `val_pct` Val % (synthetic) | number | `15` |  |
| `test_pct` Test % (synthetic) | number | `15` |  |
| `seed` Seed | number | `1` |  |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
