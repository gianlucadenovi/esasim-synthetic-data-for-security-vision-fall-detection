# Export and deploy check

Exports a trained model to ONNX and TensorRT INT8 and measures size, latency (GPU and CPU), mAP lost to INT8 and 2-fps streams per GPU

Wire the models (assets/models) and the curated dataset (INT8 calibration on val frames, accuracy on test frames). TensorRT is a large download: turn on Install TensorRT only after agreeing to it; without it the TensorRT columns say why they are empty.

An [EsaSim](https://esacode.com/) blueprint block: it runs on a worker, in Python (`backend.py`, `def run(ctx)`).

| | |
|---|---|
| Block | `ws-export-and-deploy-check` · version 1 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |
| Runs on | Any worker, NVIDIA GPU |

## Inputs

| Port | Type | Description |
|---|---|---|
| `models` Models and cards | Files (pt, json) | Several connections. |
| `dataset` Dataset | Files | Several connections. Optional. |

## Outputs

| Port | Type | Description |
|---|---|---|
| `table` Deployment table | Table (csv) |  |
| `latency` Latency | Table (csv) |  |
| `exports` Exported models | Files (onnx, engine) |  |
| `metrics` Metrics | Metrics (json) |  |

## Settings

| Key | Type | Default | Description |
|---|---|---|---|
| `model` Model (empty = all) | text | `"D_box.pt"` |  |
| `imgsz` Image size | number | `640` |  |
| `runs` Timed runs | number | `200` |  |
| `headroom` Headroom (share of GPU for the model) | number | `0.6` |  |
| `install_tensorrt` Install TensorRT (1-2 GB download) | bool | `false` |  |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
