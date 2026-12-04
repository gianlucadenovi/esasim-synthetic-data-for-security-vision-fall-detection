# Text to video (skippable)

Turns prompts into short videos (up to 10 seconds) with an open text-to-video model downloaded from Hugging Face onto the worker, from small (Wan 2.1, 1.3B) to the best open ones (Wan 2.2 A14B, and LT

Write one prompt per line (what happens, the camera, the light, the style) and how many videos to make of each: each variant starts from its own seed, so one prompt gives as many different videos as asked, and the same seed gives the same video again. A table of prompts (a prompt column) or a text file (one per line) can be connected instead. Every video lasts at most 10 seconds (Seconds: 0 keeps the model's own length, 5 s for most). The model is downloaded the first time into the worker's EsaSim cache (only what the pipeline needs), then read from there. Models: Wan 2.1 T2V 1.3B (480p, Apache-2.0, small: runs on an 8 GB GPU), Kandinsky 5.0 Video Lite 2B distilled (768x512, 16 steps, 5 or 10 seconds, MIT), Wan 2.2 TI2V 5B (720p, Apache-2.0, the default: a 24 GB GPU; slowly on 8 GB), HunyuanVideo 1.5 8.3B (480p, Tencent Hunyuan Community licence: not for the EU, the UK or South Korea; 14 GB and more), LTX-2.3 19B (768x512 with sound, 30 steps), Wan 2.2 T2V A14B (720p, Apache-2.0) and LTX-2.5 19B distilled (960x544 with sound, 8 steps, the best; gated: needs a Hugging Face token): these three want a cloud GPU with 80 GB and a computer with about 96 GB of memory. LTX-2.3 and LTX-2.5 are under the LTX-2 Community licence (free for companies under 10 million US dollars of yearly revenue) and put their sound in the MP4. A model larger than the GPU still runs: its parts move between the computer's memory and the GPU as they are needed (slower), and the block says so. Or any text-to-video model in the diffusers format on Hugging Face (owner/name) or in a folder of the worker, whose licence the block reads and records. Every video is saved as an MP4 (H.264, small enough to open in the dashboard) with a still of its middle frame, and streamed live, whole, as soon as it is made: connect the block's live telemetry straight to a Video review view, which plays each video in full while the next one is being made (Stream live: stills only sends just the stills); videos.csv lists seed, prompt, length, size, steps, sound, time, model and licence; summary.csv gives one row per run that tables from several models join into a comparison; generation.json keeps the settings to make the same videos again. The videos are not filtered: what they show is the prompt's doing; check the model's licence before using them.

An [EsaSim](https://esacode.com/) blueprint block: it runs on a worker, in Python (`backend.py`, `def run(ctx)`).

| | |
|---|---|
| Block | `ws-text-to-video-skippable` · version 2 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |
| Runs on | Any worker, NVIDIA GPU |

## Inputs

| Port | Type | Description |
|---|---|---|
| `prompts` Prompts | Anything (csv, txt, json) | Optional: a table with a prompt column, or a text file with one prompt per line; used instead of the Prompts setting Several connections. Optional. |

## Outputs

| Port | Type | Description |
|---|---|---|
| `videos` Videos | Files (mp4, jpg, json) | video_01_seed1.mp4 … (with sound from LTX-2.x) and its still video_01_seed1.jpg; with several prompts video_01_p1_seed1.mp4 …; generation.json (model, licence, settings, time) |
| `table` Videos table | Table (csv) | videos.csv: n, file, still, prompt_n, prompt, variant, seed, seconds, frames, fps, width, height, steps, guidance, sound, made_in_s, mb, model, licence, device |
| `summary` Summary | Table (csv) | summary.csv, one row: model, repo, parameters_b, size, seconds, frames, fps, steps, device, memory, videos, seconds_per_video, first_video_s, load_s, total_s, licence |

## Settings

| Key | Type | Default | Description |
|---|---|---|---|
| `prompt` Prompts (one per line) | textarea | `"A red fox trots through fresh snow in a birch forest at dawn, its breath steaming in the cold air, soft golden light through the trees, the camera following low beside it, cinematic, photorealistic"` | What the videos show: the subject and what it does, the camera, the light, the style. Several lines: several prompts, each made Videos per prompt times |
| `count` Videos per prompt | number | `4` | How many variants of each prompt: variant k uses seed First seed + k − 1 |
| `seconds` Seconds | number | `0` | Length of each video, at most 10 s. 0: the model's own (5 s). Longer than the model was trained for (Wan: 5 s) moves less well |
| `model` Model | select | `"Wan 2.2 TI2V · 5B · 720p (default, GPU 24 GB)"` | From small to large, all downloaded from Hugging Face the first time: Wan 2.1 1.3B (Apache-2.0), Kandinsky 5.0 Video Lite 2B (MIT), Wan 2.2 TI2V 5B (Apache-2.0, the default), HunyuanVideo 1.5 8.3B (Tencent Hunyuan Community: not for the EU, the UK, South Korea), LTX-2.3 19B with sound, Wan 2.2 A14B |
| `model_id` Other model | text | `""` | With Model: Other: a diffusers text-to-video model on Hugging Face (owner/name) or a folder on the worker. Check its licence |
| `quant` Quantization | select | `"Original (the model's own precision)"` | Original keeps the model as published (recommended). 8-bit about halves the memory of the transformer and the text encoder (in bfloat16), 4-bit about a third: a model that would otherwise be offloaded to the computer's memory can stay whole on the GPU, which is often faster overall; quality drops a |
| `negative` Negative prompt | text | `""` | What the videos should not show. Empty: the model's own (for Wan and LTX-2: blurred, overexposed, static, deformed, extra limbs…); distilled models (Kandinsky Lite, LTX-2.5) ignore it unless Guidance is above 1 |
| `seed` First seed | number | `1` | Variant k of each prompt uses seed + k − 1; the same seed gives the same video. 0: different videos every run |
| `steps` Steps | number | `0` | 0: the model's own (LTX-2.5: 8, Kandinsky Lite: 16, Wan 2.1 1.3B and LTX-2.3: 30, the others: 40 to 50). Fewer: faster, rougher. On LTX-2.5 any other number replaces its own 8-step schedule and makes it worse |
| `guidance` Guidance | number | `0` | How closely to follow the prompt. 0: the model's own (1, that is off, for the distilled Kandinsky Lite and LTX-2.5) |
| `width` Width (px) | number | `0` | 0: the model's size (Wan 2.1: 832, Kandinsky and LTX-2.3: 768, LTX-2.5: 960, Wan 2.2: 1280). Rounded to what the model takes |
| `height` Height (px) | number | `0` | 0: the model's size (Wan 2.1: 480, Kandinsky and LTX-2.3: 512, LTX-2.5: 544, Wan 2.2: 704 or 720). For a vertical video, swap the two |
| `quality` File size | select | `"small (opens in the dashboard)"` | small: each MP4 kept under 4.5 MB, so it is uploaded to EsaSim and plays in the dashboard; high: finer, larger files, which stay on the worker and are fetched when opened |
| `stream` Stream live | select | `"whole videos"` | whole videos: each video is sent live, whole, as soon as it is made, so the Video review view plays it while the next one is being made (connect this block's live telemetry straight to the view); stills only: just a still of each, as the files come at the end |
| `accelerator` Accelerator | select | `"auto"` | auto or NVIDIA GPU: the run goes only to a worker with an NVIDIA GPU, and waits while none is online. CPU: any worker, only for a test: a video takes hours |
| `token` Hugging Face token | secret | (secret) | Empty: the Hugging Face token in the profile of whoever runs the flow. Gives higher download limits; needed for gated models |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
