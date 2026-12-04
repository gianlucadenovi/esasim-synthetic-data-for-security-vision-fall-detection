# Auto-labeller

Labels generated videos for the catalog's classes: frames at 2 fps, an open-vocabulary teacher, VLM checks, and a quality filter that says why it drops clips

Wire the Text to video block's Videos and Table, the Prompt builder's Prompts and the Event catalog in. Teacher: Grounding DINO (base or tiny), SAM 3 (gated: ask for access on Hugging Face first) or YOLO26x as the fallback. Checks with Qwen3-VL. Heads and faces are blurred in the saved frames. With no videos (source render) it makes nothing.

An [EsaSim](https://esacode.com/) blueprint block: it runs on a worker, in Python (`backend.py`, `def run(ctx)`).

| | |
|---|---|
| Block | `ws-auto-labeller` · version 1 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |
| Runs on | Any worker, NVIDIA GPU |

## Inputs

| Port | Type | Description |
|---|---|---|
| `videos` Videos | Files (mp4) | Optional. |
| `table` Videos table | Table (csv) | Optional. |
| `prompts` Prompts | Table (csv) | Optional. |
| `catalog` Catalog | Files (json, yaml) |  |

## Outputs

| Port | Type | Description |
|---|---|---|
| `frames` Frames and labels | Files (jpg, txt, jsonl) |  |
| `previews` Previews | Files (jpg, jsonl) |  |
| `table` Clips kept or dropped | Table (csv) |  |
| `metrics` Metrics | Metrics (json) |  |

## Settings

| Key | Type | Default | Description |
|---|---|---|---|
| `teacher` Teacher | select | `"Grounding DINO base"` |  |
| `vlm` Checks (vision-language model) | select | `"Qwen3-VL 2B Instruct"` |  |
| `vlm_quant` VLM precision | select | `"none"` |  |
| `fps` Frames per second | number | `2` |  |
| `box_threshold` Box threshold | number | `0.35` |  |
| `text_threshold` Text threshold | number | `0.25` |  |
| `min_confidence` Drop clips with a mean score under | number | `0.4` |  |
| `flicker_max` Drop clips whose brightness jumps more than | number | `18` |  |
| `accelerator` Accelerator | select | `"auto"` |  |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
