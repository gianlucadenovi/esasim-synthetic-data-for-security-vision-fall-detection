# Fine-tune YOLO26

Fine-tunes YOLO26 (n, s or m) on one data variant (real / +render / +t2v / +both / synthetic only), one model per task, saved with a model card

Wire the Merge and split dataset in. Same seed and settings across variants so they compare. Live values on telemetry channel train (losses, mAP50, mAP50-95, precision, recall). Each model is saved with a card: catalog version, classes, sources and frame counts, settings, hash of the training files. The test splits are never read.

An [EsaSim](https://esacode.com/) blueprint block: it runs on a worker, in Python (`backend.py`, `def run(ctx)`).

| | |
|---|---|
| Block | `ws-fine-tune-yolo26` · version 1 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |
| Runs on | Any worker, NVIDIA GPU |

## Inputs

| Port | Type | Description |
|---|---|---|
| `dataset` Dataset | Files | Several connections. |

## Outputs

| Port | Type | Description |
|---|---|---|
| `model` Model and card | Files (pt, json) |  |
| `curve` Summary | Table (csv) |  |

## Settings

| Key | Type | Default | Description |
|---|---|---|---|
| `variant` Variant | select | `"D · real + both"` |  |
| `sources` Sources (Custom) | text | `""` | real, render, t2v separated by commas |
| `size` Model size | select | `"n"` |  |
| `epochs` Epochs | number | `60` |  |
| `imgsz` Image size | number | `640` |  |
| `batch` Batch | number | `16` |  |
| `patience` Early stop patience (0 = off) | number | `0` |  |
| `workers` Data loader workers | number | `4` |  |
| `seed` Seed | number | `0` |  |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
