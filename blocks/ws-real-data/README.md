# Real data

A public dataset turned into the catalog's classes (by the event's real_data), split without leakage, heads and faces blurred

Wire the downloaded dataset's files (a Dataset block) and the Event catalog in; Event is the catalog event whose real_data describes it. Read class_ids_by_scenario.csv after the first run to confirm the class mapping. Test frames are marked for test_real, which no model trains on.

An [EsaSim](https://esacode.com/) blueprint block: it runs on a worker, in Python (`backend.py`, `def run(ctx)`).

| | |
|---|---|
| Block | `ws-real-data` · version 1 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |
| Runs on | Any worker |

## Inputs

| Port | Type | Description |
|---|---|---|
| `files` Dataset files | Files | Several connections. |
| `catalog` Catalog | Files (json, yaml) |  |

## Outputs

| Port | Type | Description |
|---|---|---|
| `frames` Frames and labels | Files (jpg, txt, jsonl) |  |
| `report` Report | Table (csv, json) |  |

## Settings

| Key | Type | Default | Description |
|---|---|---|---|
| `event` Event | text | `"person_fallen"` |  |
| `max_images` At most (images, 0 = all) | number | `0` |  |
| `blur_faces` Blur faces OpenCV finds | bool | `true` |  |
| `seed` Seed | number | `1` |  |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
