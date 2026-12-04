# Evaluate

Scores every event × variant (recall, precision, mAP, false alarms per camera per day, hard negatives, conditions, cost), the rules, and recommends the cheapest source mix

Wire the curated dataset and the models (Fine-tune outputs, or a Project assets block with models/*). Events with real test frames are scored on them; others on the synthetic test split, marked in the test_set column. If synthetic data doesn't help an event, the recommendation says so.

An [EsaSim](https://esacode.com/) blueprint block: it runs on a worker, in Python (`backend.py`, `def run(ctx)`).

| | |
|---|---|
| Block | `ws-evaluate` · version 1 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |
| Runs on | Any worker, NVIDIA GPU |

## Inputs

| Port | Type | Description |
|---|---|---|
| `dataset` Dataset | Files | Several connections. |
| `models` Models and cards | Files (pt, json) | Several connections. |

## Outputs

| Port | Type | Description |
|---|---|---|
| `tables` Tables | Table (csv) | summary, false_alarms, by_condition, hard_negatives, errors, rules, cost |
| `report` Recommendation | Text (md, json) |  |
| `errors_fixed` Errors fixed (vs A) | Files (jpg) |  |
| `errors_left` Errors left | Files (jpg) |  |

## Settings

| Key | Type | Default | Description |
|---|---|---|---|
| `persistence` Persistence (frames before an alarm) | number | `2` |  |
| `fps` Frames per second | number | `2` |  |
| `iou` IoU for a match | number | `0.5` |  |
| `imgsz` Image size | number | `640` |  |
| `max_frames` At most (test frames) | number | `4000` |  |
| `gallery_max` Error images per variant and kind | number | `12` |  |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
