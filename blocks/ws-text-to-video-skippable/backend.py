# ── EsaSim block ──────────────────────────────────────────────────────
# Text to video (skippable) (ws-text-to-video-skippable) · version 2 · worker block, Python: def run(ctx)
# Turns prompts into short videos (up to 10 seconds) with an open text-to-video model downloaded from Hugging Face onto the worker, from small (Wan 2.1, 1.3B) to the best open ones (Wan 2.2 A14B, and LT
# Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
# Saved: 2026-12-04
#
# Inputs   ctx.inputs["id"] is a list of files: .path .name .size .read_text() .read_json()
#   prompts     Anything (csv, txt, json) Prompts · several · optional · Optional: a table with a prompt column, or a text file with one prompt per line; used instead of the Prompts setting
# Outputs  ctx.output("id", "name.ext") is the path to write; ctx.write_json / ctx.write_text
#   videos      Files (mp4, jpg, json)    Videos · video_01_seed1.mp4 … (with sound from LTX-2.x) and its still video_01_seed1.jpg; with several prompts video_01_p1_seed1.mp4 …; generation.json (model, licence, settings, time)
#   table       Table (csv)               Videos table · videos.csv: n, file, still, prompt_n, prompt, variant, seed, seconds, frames, fps, width, height, steps, guidance, sound, made_in_s, mb, model, licence, device
#   summary     Table (csv)               Summary · summary.csv, one row: model, repo, parameters_b, size, seconds, frames, fps, steps, device, memory, videos, seconds_per_video, first_video_s, load_s, total_s, licence
#   telemetry   Live telemetry            ctx.telemetry("channel", data) while it runs
# Settings ctx.params["key"]
#   prompt      textarea  Prompts (one per line) = "A red fox trots through fresh snow in a birch forest at dawn, its breath steaming i…
#   count       number    Videos per prompt = 4
#   seconds     number    Seconds = 0
#   model       select    Model = "Wan 2.2 TI2V \u00b7 5B \u00b7 720p (default, GPU 24 GB)" of Wan 2.1 · 1.3B · 480p (small, GPU 8 GB) …
#   model_id    text      Other model = ""
#   quant       select    Quantization = "Original (the model's own precision)" of Original (the model's own precision) | 8-bit dynamic…
#   negative    text      Negative prompt = ""
#   seed        number    First seed = 1
#   steps       number    Steps = 0
#   guidance    number    Guidance = 0
#   width       number    Width (px) = 0
#   height      number    Height (px) = 0
#   quality     select    File size = "small (opens in the dashboard)" of small (opens in the dashboard) | high (larger files)
#   stream      select    Stream live = "whole videos" of whole videos | stills only
#   accelerator select    Accelerator = "auto" of auto | NVIDIA GPU | CPU (hours per video)
#   token       secret    Hugging Face token = (environment variable ESASIM_SECRET_TOKEN)
# Runs on  Any worker, NVIDIA GPU. Return a dict to fill the "result" output.
# Packages torch[cuda], diffusers>=0.42.1, transformers>=5.21, accelerate, safetensors, sentencepiece, protobuf, ftfy, huggingface_hub, imageio-ffmpeg, psutil, pillow, numpy (installed by the worker with pip when missing)
# EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
# ── end of EsaSim block header ────────────────────────────────────────

"""Text to video: an open text-to-video model, downloaded once into this machine's EsaSim cache, turns prompts into
short videos (at most 10 seconds) on the machine's NVIDIA GPU. Each variant of a prompt has its own seed (the noise the
model starts from), so one prompt gives as many different videos as asked. Every video is encoded as an MP4 and
streamed live, whole, to the Video review view as soon as it is made (in pieces of live telemetry), with a still of
its middle frame; the files, a table of what made each one and a summary are the block's results.

A model larger than the GPU still runs: whole on the GPU when it fits, else its parts take turns on it, else its layers
are streamed from the computer's memory group by group as they are needed (diffusers' group offloading), which lets an
8 GB GPU run models whose text encoder alone is larger than that."""
import base64
import csv
import inspect
import json
import os
import subprocess
import platform
import threading
import time

# Presets, from small to large. size: (width, height); fps: the model's frame rate; mult: frame counts are mult*k+1;
# align: width and height are multiples of it; seconds: the model's own length; vram: GPU memory (GB) to hold the whole
# pipeline (less still works, more slowly); ram: the computer's memory (GB) needed when the model waits there.
WAN_NEG = ("Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, "
           "low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, "
           "misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards")
LTX2_LICENCE = ("LTX-2 is under the LTX-2 Community licence: free, also for commercial use, for companies and people with less than "
                "10 million US dollars of yearly revenue; larger ones need a paid licence from Lightricks. Check it before using the model or its videos.")
LTX2_DISTILLED = {"stg_scale": 0.0, "modality_scale": 1.0, "audio_guidance_scale": 1.0, "audio_stg_scale": 0.0, "audio_modality_scale": 1.0}
PRESETS = {
    "Wan 2.1 · 1.3B · 480p (small, GPU 8 GB)": {
        "repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "short": "Wan 2.1 1.3B", "params_b": 1.3, "family": "wan",
        "size": (832, 480), "fps": 16, "mult": 4, "align": 16, "seconds": 5.0, "steps": 30, "guidance": 5.0, "flow_shift": 3.0,
        "negative": WAN_NEG, "vae_fp32": True, "vram": 16, "ram": 24, "licence": "apache-2.0"},
    "Kandinsky 5.0 Video Lite · 2B · 16 steps, 5 or 10 s (GPU 12 GB)": {
        "repo": "kandinskylab/Kandinsky-5.0-T2V-Lite-distilled16steps-5s-Diffusers",
        "repo_long": "kandinskylab/Kandinsky-5.0-T2V-Lite-distilled16steps-10s-Diffusers", "short": "Kandinsky 5.0 Video Lite", "params_b": 2.0,
        "family": "kandinsky", "size": (768, 512), "fps": 24, "mult": 4, "align": 64, "seconds": 5.0, "steps": 16, "guidance": 1.0,
        "negative": "", "vram": 24, "ram": 32, "licence": "mit"},
    "Wan 2.2 TI2V · 5B · 720p (default, GPU 24 GB)": {
        "repo": "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "short": "Wan 2.2 TI2V 5B", "params_b": 5.0, "family": "wan",
        "size": (1280, 704), "fps": 24, "mult": 4, "align": 32, "seconds": 5.0, "steps": 40, "guidance": 5.0,
        "negative": WAN_NEG, "vae_fp32": True, "vram": 24, "ram": 32, "licence": "apache-2.0"},
    "HunyuanVideo 1.5 · 8.3B · 480p (GPU 14 GB, licence)": {
        "repo": "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v", "short": "HunyuanVideo 1.5", "params_b": 8.3, "family": "hunyuan",
        "size": (848, 480), "fps": 24, "mult": 4, "align": 16, "seconds": 5.0, "steps": 50, "guidance": 6.0,
        "negative": "", "vram": 32, "ram": 48, "licence": "tencent-hunyuan-community",
        "note": "HunyuanVideo 1.5 is under the Tencent Hunyuan Community licence, which does not apply in the European Union, the United Kingdom or South Korea, and asks for a licence from Tencent past 100 million monthly users: check it before using the model or its videos."},
    "LTX-2.3 · 19B · with sound · 768x512 (GPU 80 GB, licence)": {
        "repo": "diffusers/LTX-2.3-Diffusers", "short": "LTX-2.3", "params_b": 19.0, "family": "ltx2", "sound": True,
        "size": (768, 512), "fps": 24, "mult": 8, "align": 32, "seconds": 5.0, "steps": 30, "guidance": 3.0, "negative": "ltx2",
        "extra": {"frame_rate": 24}, "vram": 80, "ram": 96, "licence": "ltx-2-community-license", "cpu": False, "note": LTX2_LICENCE},
    "Wan 2.2 T2V · A14B · 720p (GPU 80 GB)": {
        "repo": "Wan-AI/Wan2.2-T2V-A14B-Diffusers", "short": "Wan 2.2 T2V A14B", "params_b": 27.0, "family": "wan",
        "size": (1280, 720), "fps": 16, "mult": 4, "align": 16, "seconds": 5.0, "steps": 40, "guidance": 4.0, "guidance_2": 3.0,
        "negative": WAN_NEG, "vae_fp32": True, "vram": 80, "ram": 96, "licence": "apache-2.0", "cpu": False},
    "LTX-2.5 · 19B · with sound · 960x544 (best, GPU 80 GB, token, licence)": {
        "repo": "Lightricks/LTX-2.5-Diffusers", "short": "LTX-2.5", "params_b": 19.0, "family": "ltx2", "sound": True,
        "size": (960, 544), "fps": 24, "mult": 8, "align": 32, "seconds": 5.0, "steps": 8, "guidance": 1.0, "sigmas": "distilled",
        "negative": "ltx2", "extra": dict(LTX2_DISTILLED, frame_rate=24), "vram": 80, "ram": 96, "licence": "ltx-2-community-license", "cpu": False,
        "note": LTX2_LICENCE + " The model is gated: accept its conditions on huggingface.co/Lightricks/LTX-2.5-Diffusers and save your token in Profile > Keys."},
}
OTHER = "Other (Hugging Face id or folder below)"
# Models chosen as Model: Other by their Hugging Face id that the block knows how to run (a Studio picks them this way).
H3_LICENCE = ("MiniMax-H3 is under the MiniMax H3 Community License: read its LICENSE on huggingface.co/MiniMaxAI/MiniMax-H3 before using the "
              "model or its videos. The open-weight grant does not cover every territory (reports name the EU, the UK, South Korea and the "
              "United States); there MiniMax asks organisations to apply for a licence.")
KNOWN = {
    "MiniMaxAI/MiniMax-H3": {
        "repo": "MiniMaxAI/MiniMax-H3", "short": "MiniMax-H3", "params_b": 33.0, "family": "minimax_h3", "sound": True, "modular": True,
        "size": (1344, 768), "fps": 24, "mult": 17, "plus": 5, "align": 16, "seconds": 5.0, "steps": 30, "guidance": 1.0, "negative": "",
        "skip_parts": ["transformer_ref"], "need_vram": 70, "need_ram": 96, "vram": 80, "ram": 128,
        "licence": "minimax-h3-community-license-agreement", "cpu": False, "note": H3_LICENCE},
}
DEFAULT = "Wan 2.2 TI2V · 5B · 720p (default, GPU 24 GB)"
# names of the presets in earlier versions of the block, as flows saved them. LTX-Video 0.9.5 was removed (its videos
# were too rough: animals with extra legs): flows that chose it now get the default.
ALIASES = {"Wan 2.1 · 1.3B · 480p (default, GPU 8 GB)": "Wan 2.1 · 1.3B · 480p (small, GPU 8 GB)",
           "Wan 2.1 · 1.3B · 480p (GPU 8 GB)": "Wan 2.1 · 1.3B · 480p (small, GPU 8 GB)",
           "Wan 2.2 TI2V · 5B · 720p (GPU 24 GB)": DEFAULT,
           "Wan 2.2 T2V · A14B · 720p (best, GPU 80 GB)": "Wan 2.2 T2V · A14B · 720p (GPU 80 GB)",
           "LTX-Video 0.9.5 · 2B · 768x512 (fastest, GPU 8 GB)": DEFAULT,
           "LTX-Video 0.9.5 · 2B · 768x512 (default, fastest, GPU 8 GB)": DEFAULT}
WEIGHTS = (".safetensors", ".bin")
PLACES = ["gpu", "parts", "layers"]                                     # where the model waits, from the fastest
PLACE_TEXT = {"gpu": "on the GPU", "parts": "one part at a time on the GPU", "layers": "its layers streamed from the computer's memory group by group"}
MAX_SECONDS = 10.0
# Copying the next layers on a second CUDA stream (from pinned memory) while the current ones compute is faster, but on
# Windows it has crashed the GPU ("unspecified launch failure") after a few videos: there the copies wait their turn.
STREAMS = platform.system() != "Windows" and os.environ.get("ESASIM_OFFLOAD_STREAMS", "1") != "0" or os.environ.get("ESASIM_OFFLOAD_STREAMS") == "1"
SMALL_MB = 4.5            # under 5 MB a result file is uploaded to EsaSim and plays in the dashboard
STREAM_MAX_MB = 8.0       # larger videos are not streamed live (their still is)
PIECE = 42000             # bytes per live piece: 56 KB once in base64, under the 60 KB of a telemetry item


def run(ctx):
    p = ctx.params
    # Skippable: a prompts table wired in but empty (the plan's source is render) makes nothing, and the flow goes on.
    if ctx.inputs.get("prompts") and not read_prompts(ctx.inputs.get("prompts", [])):
        ctx.log("The prompts table is empty (source: render): no video made.")
        with open(ctx.output("table", "videos.csv"), "w", newline="") as fh:
            fh.write("n,file,still,prompt_n,prompt,variant,seed,seconds,frames,fps,width,height,steps,guidance,sound,made_in_s,mb,model,licence,device\n")
        with open(ctx.output("summary", "summary.csv"), "w", newline="") as fh:
            fh.write("model,videos,total_s\nnone,0,0\n")
        ctx.write_json("videos", "generation.json", {"videos": 0, "skipped": "empty prompts table"})
        return {"videos": 0, "skipped": True}
    os.environ.setdefault("HF_HOME", cache_dir("huggingface"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")                  # plain downloads into the cache: their progress can be followed
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("DIFFUSERS_VERBOSITY", "error")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # fewer out-of-memory errors from fragmentation
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    import torch
    try:
        from diffusers.utils import logging as dlog
        dlog.disable_progress_bar()
        dlog.set_verbosity_error()
        from huggingface_hub.utils import logging as hlog
        hlog.set_verbosity_error()
    except Exception:
        pass
    token = os.environ.get(str(p.get("token_env") or "")) or None
    if token:
        ctx.log("Hugging Face token: %s." % ("from the profile of who runs the flow" if p.get("token_from") == "profile" else "this block's own"))

    # what to make: the model, the prompts, the length and size
    choice = str(p.get("model") or DEFAULT)
    choice = ALIASES.get(choice, choice)
    if choice == OTHER:
        repo = str(p.get("model_id") or "").strip()
        if not repo:
            raise RuntimeError("Model: Other needs a Hugging Face model id (owner/name) or a folder with a diffusers text-to-video model.")
        pre = {"repo": repo, "short": repo.rstrip("/").split("/")[-1], "family": "other", "size": (832, 480), "fps": 16, "mult": 4, "align": 16,
               "seconds": 5.0, "steps": 40, "guidance": 5.0, "negative": "", "vram": 0, "ram": 0}
        if repo.rstrip("/") in KNOWN:
            pre = dict(KNOWN[repo.rstrip("/")])
    elif choice in PRESETS:
        pre = dict(PRESETS[choice])
    else:
        raise RuntimeError("Model: one of %s." % ", ".join(list(PRESETS) + [OTHER]))
    pre["quant"] = quant_mode(p.get("quant"))
    if pre["quant"] and pre.get("need_vram"):                  # quantized, a large model needs less of the GPU
        pre["need_vram"] = int(pre["need_vram"] * (0.35 if pre["quant"] == "w4" else 0.55) + 0.5)
    dev, backend, kind = pick_device(p.get("accelerator", "auto"))
    if kind == "cpu" and pre.get("cpu") is False:
        raise RuntimeError("%s is far too large for a CPU: run the flow on a machine with a large NVIDIA GPU, or choose a smaller model." % pre["short"])
    if kind == "nvidia" and (pre.get("need_vram") or pre.get("need_ram")):      # before downloading: can this machine run it at all?
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        try:
            import psutil
            ram_gb = psutil.virtual_memory().total / 1e9
        except Exception:
            ram_gb = 0
        if vram_gb < pre.get("need_vram", 0) or (ram_gb and ram_gb < pre.get("need_ram", 0)):
            raise RuntimeError("%s needs a GPU with about %d GB and a computer with about %d GB of memory; this machine has %.0f GB and %.0f GB. "
                               "Run it on a cloud machine with an 80 GB GPU (H100, A100 80 GB), or choose a smaller model. Nothing was downloaded." % (
                                   pre["short"], pre.get("vram") or pre.get("need_vram", 0), pre.get("ram") or pre.get("need_ram", 0), vram_gb, ram_gb))
    prompts = read_prompts(ctx.inputs.get("prompts", []))
    if not prompts:
        prompts = [x.strip() for x in str(p.get("prompt") or "").splitlines() if x.strip()]
    if not prompts:
        raise RuntimeError("No prompt: write one in Prompts (one per line), or connect a table of prompts.")
    per = max(1, min(1000, int(p.get("count") or 1)))
    total = len(prompts) * per
    seed0 = int(p.get("seed") or 0)
    if seed0 <= 0:
        seed0 = int.from_bytes(os.urandom(3), "big")                  # 0: new videos every run
    want_s = float(p.get("seconds") or 0) or pre["seconds"]
    if want_s > MAX_SECONDS:
        ctx.log("Seconds: %g asked; videos last at most %g s." % (want_s, MAX_SECONDS))
    want_s = max(0.5, min(MAX_SECONDS, want_s))
    if pre.get("repo_long") and want_s > 5.5:
        pre["repo"] = pre["repo_long"]                                # Kandinsky's 10-second model for lengths over 5 s
    fps = int(pre["fps"])
    frames = frame_count(want_s, fps, int(pre["mult"]), int(pre.get("plus", 1)))
    if want_s > pre["seconds"] + 0.5 and not pre.get("repo_long"):
        ctx.log("Note: %s was trained on videos of about %g s; at %.1f s it may move less well or repeat itself." % (pre["short"], pre["seconds"], (frames - 1) / fps))
    w0, h0 = pre["size"]
    width = snap(int(p.get("width") or 0) or w0, pre["align"])
    height = snap(int(p.get("height") or 0) or h0, pre["align"])
    if kind == "cpu" and not (p.get("width") or p.get("height")):
        width, height = snap(w0 // 2, pre["align"]), snap(h0 // 2, pre["align"])   # on a CPU, a quarter of the pixels
    steps = int(p.get("steps") or 0) or pre["steps"]
    guidance = float(p.get("guidance")) if p.get("guidance") not in (None, "", 0, "0") else pre["guidance"]
    negative = str(p.get("negative") or "").strip() or pre.get("negative") or ""
    if negative == "ltx2":
        try:
            from diffusers.pipelines.ltx2.utils import DEFAULT_NEGATIVE_PROMPT as negative
        except Exception:
            negative = "worst quality, inconsistent motion, blurry, jittery, distorted, deformed, extra limbs, watermark"
    sigmas = None
    if pre.get("sigmas") == "distilled" and not int(p.get("steps") or 0):
        try:
            from diffusers.pipelines.ltx2.utils import DISTILLED_SIGMA_VALUES
            sigmas = list(DISTILLED_SIGMA_VALUES)                     # the distilled model's own 8 steps
            steps = len(sigmas)
        except Exception:
            pass
    small = not str(p.get("quality") or "small").lower().startswith("high")
    stream = not str(p.get("stream") or "whole").lower().startswith("still")
    if kind == "cpu":
        ctx.log("On the CPU a video takes hours: this is for a test only. A machine with an NVIDIA GPU makes it in minutes.")

    # the model: downloaded once (only the files the pipeline needs), then read from the cache
    t0 = time.time()
    src, variant, licence, gb = fetch(ctx, pre["repo"], token, pre.get("skip_parts"))
    if pre.get("licence") and (not licence or licence.lower() in ("other", "unknown")):
        licence = pre["licence"]                                      # the card says "other": the preset knows which
    ctx.log("Model %s (licence: %s), %s." % (pre["repo"], licence or "not stated", backend))
    if pre.get("note"):
        ctx.log("Note: " + pre["note"])
    elif licence and any(k in licence.lower() for k in ("nc", "non-commercial", "noncommercial", "research")):
        ctx.log("Note: the licence %s limits how the videos and the model may be used: check it before using them." % licence)
    elif not licence or licence.lower() in ("other", "unknown"):
        ctx.log("Note: the model card states no standard licence: check its terms before using the videos.")
    pipe, memory = load_pipeline(ctx, src, variant, dev, kind, pre, gb)
    sig = call_params(pipe)
    ctx.log("Loaded in %.0f s (%s). %d video%s: %d prompt%s x %d, %.1f s each (%d frames at %d fps), %dx%d px, %d steps, guidance %g, seeds %d to %d." % (
        time.time() - t0, memory, total, "s" if total != 1 else "", len(prompts), "s" if len(prompts) != 1 else "", per,
        (frames - 1) / fps, frames, fps, width, height, steps, guidance, seed0, seed0 + per - 1))

    state = {"n": 0, "t_step": None, "step_times": []}
    digits = max(2, len(str(total)))

    def on_step(pipe_, step, timestep, kw):
        now = time.time()
        if state["t_step"] is not None:
            state["step_times"].append(now - state["t_step"])
        state["t_step"] = now
        done = state["n"] * steps + step + 1
        left = ""
        if len(state["step_times"]) >= 2:
            per_step = sum(state["step_times"][-10:]) / len(state["step_times"][-10:])
            secs = per_step * (total * steps - done)
            left = ", about %s left" % human(secs)
        ctx.progress(5 + 94 * done / (total * steps), "video %d of %d, step %d of %d%s" % (state["n"] + 1, total, step + 1, steps, left))
        ctx.telemetry("step", {"video": state["n"] + 1, "of": total, "step": step + 1, "steps": steps,     # for the views: progress inside a video
                               "percent": round(5 + 94 * done / (total * steps), 1), "left": left[len(", about "):-len(" left")] if left else ""})
        return kw

    rows, t_gen = [], time.time()
    for n in range(total):
        pi, v = divmod(n, per)
        text, seed = prompts[pi], seed0 + v
        state["n"], state["t_step"] = n, None
        stem = "video_%0*d_%sseed%d" % (digits, n + 1, "p%d_" % (pi + 1) if len(prompts) > 1 else "", seed)
        t1 = time.time()
        args = {"prompt": text, "num_inference_steps": steps, "num_frames": frames, "width": width, "height": height,
                "guidance_scale": guidance, "generator": torch.Generator(device="cpu").manual_seed(seed), "output_type": "np"}
        if sigmas:
            args["sigmas"] = sigmas                                   # a distilled model: its own schedule instead of a step count
            del args["num_inference_steps"]
        if negative and guidance > 1.0:
            args["negative_prompt"] = negative
        if pre.get("guidance_2") is not None:
            args["guidance_scale_2"] = pre["guidance_2"]
        args.update(pre.get("extra") or {})
        if pre.get("modular"):
            args["_modular"] = True
        if "frame_rate" in args:
            args["frame_rate"] = fps
        if "callback_on_step_end" in sig:
            args["callback_on_step_end"] = on_step
        while True:
            try:
                video, audio = generate(pipe, args, sig, guidance)
                break
            except (torch.cuda.OutOfMemoryError, MemoryError):
                pass                                                  # out of GPU memory: below, the next lighter placement
            except Exception as e:
                if "CUDA error" not in str(e) and type(e).__name__ != "AcceleratorError":
                    raise
                # The GPU stopped (a driver reset, heat, memory): it cannot go on in this process. Keep what was made.
                if rows:
                    write_results(ctx, rows, pre, frames, fps, steps, backend, memory, total, t_gen, t0, licence, prompts, negative, guidance, per, seed0, width, height, partial=True)
                raise RuntimeError("The GPU stopped with a CUDA error (%s) while making video %d of %d; the %d made before it are kept. "
                                   "On Windows this is usually the driver resetting the GPU (it also drives the screen), a GPU running hot or "
                                   "overclocked, or too little free memory. Close other programs that use the GPU and run again%s." % (
                                       str(e).splitlines()[0].replace("CUDA error: ", "")[:120], n + 1, total, len(rows),
                                       "; to make only the rest, set First seed to %d and Videos per prompt to %d" % (seed, total - n) if len(prompts) == 1 else "")) from None
            # not enough GPU memory for this placement: the next lighter one (parts taking turns, then layers streamed)
            level = PLACES.index(memory_level(memory)) + 1 if kind == "nvidia" else len(PLACES)
            if level >= len(PLACES):
                raise RuntimeError("Out of memory even with the model streamed from the computer's memory: make the videos smaller "
                                   "(Width, Height) or shorter (Seconds), or choose a smaller model.")
            ctx.log("The GPU ran out of memory (%s): going on with %s (slower)." % (memory, PLACE_TEXT[PLACES[level]]))
            pipe = None
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            pipe, memory = load_pipeline(ctx, src, variant, dev, kind, pre, gb, force=PLACES[level])
            state["t_step"] = None
        secs = time.time() - t1
        arr = to_uint8(video)
        path = ctx.output("videos", stem + ".mp4")
        sound = audio_track(audio, pipe)
        mb, crf = encode(arr, fps, path, small, sound)
        still = ctx.output("videos", stem + ".jpg")
        from PIL import Image
        mid = Image.fromarray(arr[len(arr) // 2])
        mid.save(still, quality=88)
        label = "video %d of %d · seed %d%s" % (n + 1, total, seed, " · prompt %d" % (pi + 1) if len(prompts) > 1 else "")
        for w_, q_ in ((448, 74), (384, 66), (320, 58)):              # the still, live (under 43 KB)
            try:
                ctx.picture("video", mid, width=w_, quality=q_, i=n + 1, of=total, file=stem + ".mp4", seed=seed, label=label,
                            prompt=text[:300], seconds=round((len(arr) - 1) / fps, 2))
                break
            except ValueError:
                continue
        if stream:
            send_video(ctx, path, stem + ".mp4", n + 1, total, seed, label, text)
        if "callback_on_step_end" not in sig:
            ctx.progress(5 + 94 * (n + 1) / total, "video %d of %d made" % (n + 1, total))
        ctx.telemetry("generate", {"n": n + 1, "of": total, "seconds": round(secs, 1), "seed": seed, "mb": round(mb, 2)})
        rows.append({"n": n + 1, "file": stem + ".mp4", "still": stem + ".jpg", "prompt_n": pi + 1, "prompt": text, "variant": v + 1, "seed": seed,
                     "seconds": round((len(arr) - 1) / fps, 2), "frames": len(arr), "fps": fps, "width": arr.shape[2], "height": arr.shape[1],
                     "steps": steps, "guidance": guidance, "sound": "yes" if sound else "no", "made_in_s": round(secs, 1), "mb": round(mb, 2), "model": pre["repo"],
                     "licence": licence or "", "device": backend,
                     "quantization": QUANT_NAMES.get(pre.get("quant_used"), "original")})
        ctx.log("%s.mp4: %.0f s to make, %.1f MB%s." % (stem, secs, mb, "" if mb <= SMALL_MB or not small else " (over 5 MB: it stays on the machine, fetched when opened)"))
    took = time.time() - t_gen
    summary = write_results(ctx, rows, pre, frames, fps, steps, backend, memory, total, t_gen, t0, licence, prompts, negative, guidance, per, seed0, width, height)
    first = rows[0]["made_in_s"]
    big = sum(1 for r in rows if r["mb"] > SMALL_MB)
    ctx.log("%d video%s in %s (%s each) on %s.%s" % (total, "s" if total != 1 else "", human(took), human(took / total), backend,
            " %d of them are over 5 MB: they stay on the machine and are fetched when opened." % big if big else ""))
    return {"videos": total, "seconds_per_video": summary["seconds_per_video"], "first_video_s": first, "total_s": round(took, 1),
            "device": backend, "memory": memory, "model": pre["short"], "licence": licence or ""}


def write_results(ctx, rows, pre, frames, fps, steps, backend, memory, total, t_gen, t0, licence, prompts, negative, guidance, per, seed0, width, height, partial=False):
    """videos.csv, summary.csv and generation.json for the videos made (all of them, or those before a failure)."""
    took = time.time() - t_gen
    with open(ctx.output("table", "videos.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    first = rows[0]["made_in_s"]
    rest = [r["made_in_s"] for r in rows[1:]] or [first]
    summary = {"model": pre["short"], "repo": pre["repo"], "parameters_b": pre.get("params_b", ""), "size": "%dx%d" % (rows[0]["width"], rows[0]["height"]),
               "seconds": rows[0]["seconds"], "frames": frames, "fps": fps, "steps": steps, "device": backend, "memory": memory, "videos": len(rows),
               "seconds_per_video": round(sum(rest) / len(rest), 1), "first_video_s": first, "load_s": round(t_gen - t0, 1), "total_s": round(took, 1),
               "licence": licence or "", "quantization": QUANT_NAMES.get(pre.get("quant_used"), "original")}
    with open(ctx.output("summary", "summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary.keys()))
        w.writeheader()
        w.writerow(summary)
    ctx.write_json("videos", "generation.json", {"model": pre["repo"], "licence": licence, "device": backend, "memory": memory, "prompts": prompts,
                                                 "negative": negative if guidance > 1.0 else "", "videos_per_prompt": per, "seed_first": seed0,
                                                 "seconds": round((frames - 1) / fps, 2), "frames": frames, "fps": fps, "width": width, "height": height,
                                                 "steps": steps, "guidance": guidance, "total_s": round(took, 1),
                                                 "videos_made": len(rows), "videos_asked": total, "stopped_early": partial})
    return summary


# ---------------------------------------------------------------------------------------------------- generation
def memory_level(memory):
    return next((k for k, v in PLACE_TEXT.items() if v == memory), "layers")


def call_params(pipe):
    try:
        return set(inspect.signature(pipe.__call__).parameters)
    except (TypeError, ValueError):
        return set()


def generate_modular(pipe, args):
    """One video and its sound from a Modular Diffusers pipeline (MiniMax-H3): the state it returns holds videos, audio and
    sampling_rate. Guidance is distilled into its weights: no guidance scale, no negative prompt."""
    import torch
    import numpy as np
    a = {k: args[k] for k in ("prompt", "num_inference_steps", "num_frames", "width", "height", "generator") if k in args}
    with torch.inference_mode():
        state = pipe(**a)
    get = state.get if hasattr(state, "get") else (lambda k: getattr(state, k, None))
    videos, audio, rate = get("videos"), get("audio"), get("sampling_rate")
    frames = videos[0] if isinstance(videos, (list, tuple)) or getattr(videos, "ndim", 0) == 5 else videos
    if hasattr(frames, "cpu"):
        frames = frames.float().cpu().numpy()
    if isinstance(frames, np.ndarray) and frames.ndim == 4:
        if frames.shape[0] in (1, 3) and frames.shape[1] > 3 and frames.shape[-1] not in (1, 3):
            frames = frames.transpose(1, 2, 3, 0)                     # (channels, frames, h, w) to (frames, h, w, channels)
        if frames.dtype != np.uint8 and frames.min() < -0.01:
            frames = (frames + 1.0) / 2.0                             # -1..1 to 0..1
    if isinstance(audio, (list, tuple)):
        audio = audio[0] if audio else None
    elif audio is not None and getattr(audio, "ndim", 0) == 3:
        audio = audio[0]
    try:
        pipe._esasim_rate = int(rate[0] if isinstance(rate, (list, tuple)) else rate) if rate else 0
    except Exception:
        pass
    return frames, audio


def generate(pipe, args, sig, guidance):
    """One video: only the arguments this pipeline takes (each model has its own), guidance set the way it wants it."""
    import torch
    if args.get("_modular"):
        return generate_modular(pipe, args)
    a = {k: v for k, v in args.items() if k in sig} if sig else dict(args)
    if "guidance_scale" not in sig and getattr(pipe, "guider", None) is not None and hasattr(pipe.guider, "new"):
        try:
            pipe.guider = pipe.guider.new(guidance_scale=guidance)    # HunyuanVideo 1.5 sets guidance on its guider
        except Exception:
            pass
    with torch.inference_mode():
        out = pipe(**a)
    audio = None
    if isinstance(out, tuple):                                        # (video, audio) when return_dict is off
        out, audio = out[0], (out[1] if len(out) > 1 else None)
    else:
        audio = getattr(out, "audio", None)                           # LTX-2 makes the sound with the picture
    frames = getattr(out, "frames", out)
    frames = frames[0] if isinstance(frames, (list, tuple)) or getattr(frames, "ndim", 0) == 5 else frames
    if audio is not None and getattr(audio, "ndim", 0) == 3:
        audio = audio[0]                                              # (channels, samples) of the first video
    return frames, audio


def audio_track(audio, pipe):
    """(samples as 16-bit integers (samples, channels), sample rate) from the model's sound, or None."""
    if audio is None:
        return None
    import numpy as np
    a = audio.float().cpu().numpy() if hasattr(audio, "cpu") else np.asarray(audio, dtype="float32")
    if a.ndim == 1:
        a = a[None, :]
    if a.shape[0] > a.shape[-1]:
        a = a.T                                                       # (samples, channels) given: back to (channels, samples)
    if a.size == 0 or not np.isfinite(a).all():
        return None
    rate = 0
    for part, key in (("vocoder", "output_sampling_rate"), ("vocoder", "sampling_rate"), ("audio_vae", "sample_rate")):
        cfg = getattr(getattr(pipe, part, None), "config", None)
        rate = int(getattr(cfg, key, 0) or (cfg.get(key, 0) if hasattr(cfg, "get") else 0) or 0)
        if rate:
            break
    rate = int(getattr(pipe, "_esasim_rate", 0) or 0) or rate          # a modular pipeline says its own rate
    pcm = (np.clip(a, -1.0, 1.0).T * 32767.0).astype("<i2")
    return pcm, rate or 24000


def to_uint8(video):
    """Frames as one array (frames, height, width, 3) of bytes, whatever the pipeline gave (floats 0-1, PIL images)."""
    import numpy as np
    if isinstance(video, (list, tuple)) and video and hasattr(video[0], "convert"):
        return np.stack([np.asarray(f.convert("RGB")) for f in video])
    arr = np.asarray(video)
    if arr.ndim == 4 and arr.shape[1] in (1, 3) and arr.shape[-1] not in (1, 3):
        arr = arr.transpose(0, 2, 3, 1)                               # (frames, channels, h, w)
    if arr.dtype != np.uint8:
        arr = (np.clip(arr.astype("float32"), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    return arr


def frame_count(seconds, fps, mult, plus=1):
    """Frames for a length: the model takes mult*k+1 of them; never past 10 seconds."""
    k = max(1, int(round(seconds * fps / mult)))
    while k > 1 and (k * mult + plus - 1) / fps > MAX_SECONDS + 1e-6:
        k -= 1
    return k * mult + plus


def snap(v, align):
    return max(align, int(round(v / align)) * align)


def encode(arr, fps, path, small, sound=None):
    """H.264 MP4 that plays in every browser (yuv420p, the index at the front), with the model's sound as AAC when it
    makes one. small: under 4.5 MB when it can be (the quality is lowered step by step until it fits), so EsaSim keeps
    it and it plays in the dashboard."""
    import imageio_ffmpeg
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    n, h, w = arr.shape[0], arr.shape[1], arr.shape[2]
    w2, h2 = w - w % 2, h - h % 2                                     # H.264 wants even sizes
    data = arr[:, :h2, :w2, :].tobytes() if (w2, h2) != (w, h) else arr.tobytes()
    wav = None
    if sound is not None:
        import wave
        pcm, rate = sound
        wav = path[:-4] + ".sound.wav"
        with wave.open(wav, "wb") as fh:
            fh.setnchannels(pcm.shape[1])
            fh.setsampwidth(2)
            fh.setframerate(int(rate))
            fh.writeframes(pcm.tobytes())
    crfs = [20, 24, 28, 32, 36] if small else [16]
    try:
        for crf in crfs:
            cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (w2, h2), "-r", str(fps), "-i", "-"]
            if wav:
                cmd += ["-i", wav, "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "96k" if small else "192k"]
            cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", path]
            r = subprocess.run(cmd, input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if r.returncode != 0:
                raise RuntimeError("Could not encode the video (ffmpeg): %s" % r.stderr.decode("utf-8", "replace")[-400:])
            mb = os.path.getsize(path) / 1e6
            if not small or mb <= SMALL_MB:
                return mb, crf
        return mb, crfs[-1]
    finally:
        if wav:
            try:
                os.remove(wav)
            except OSError:
                pass


def send_video(ctx, path, name, i, of, seed, label, prompt):
    """The whole MP4, live: in pieces of live telemetry (channel clip) that the Video review view puts back together and
    plays while the next video is being made. Sent one piece at a time, slowly, so the worker's reports stay small."""
    size = os.path.getsize(path)
    if size > STREAM_MAX_MB * 1e6:
        ctx.log("%s is %.1f MB: too large to stream live (its still is shown; the file comes with the results)." % (name, size / 1e6))
        return
    with open(path, "rb") as fh:
        data = fh.read()
    parts = max(1, (len(data) + PIECE - 1) // PIECE)
    for k in range(parts):
        item = {"file": name, "part": k, "parts": parts, "b64": base64.b64encode(data[k * PIECE:(k + 1) * PIECE]).decode("ascii")}
        if k == 0:
            item.update({"i": i, "of": of, "seed": seed, "label": label, "prompt": prompt[:300], "bytes": len(data), "mime": "video/mp4"})
        ctx.telemetry("clip", item)
        time.sleep(0.35)                                              # about 160 KB a second: the worker's reports stay far under
                                                                      # what web hosts take in one request, even on a slow uplink


# ---------------------------------------------------------------------------------------------------- the model
def fetch(ctx, repo, token, skip=None):
    """(folder or repo id, variant, licence, GB): a local folder as it is; a Hugging Face model downloaded into the cache,
    only the files the pipeline needs, with the download's progress."""
    if os.path.isdir(repo):
        return repo, None, licence_in(repo), dir_size_tree(repo) / 1e9
    from huggingface_hub import HfApi, snapshot_download
    try:
        info = HfApi().model_info(repo, files_metadata=True, token=token)
    except Exception as e:
        try:                                                          # offline, or the hub unreachable: the cached copy
            path = snapshot_download(repo, local_files_only=True)
            ctx.log("Hugging Face not reachable (%s): using the model in the cache." % type(e).__name__)
            return path, None, licence_in(path), dir_size_tree(path) / 1e9
        except Exception:
            raise RuntimeError("Could not reach Hugging Face for %s (%s), and the model is not in this machine's cache yet." % (repo, e))
    files = {s.rfilename: (s.size or 0) for s in info.siblings}
    if getattr(info, "gated", False) and not token:
        raise RuntimeError("%s is gated on Hugging Face: accept its conditions on huggingface.co/%s, and save your token in your EsaSim profile (Profile > Keys) or paste it in this block's Hugging Face token." % (repo, repo))
    comps = None
    if "model_index.json" in files:
        from huggingface_hub import hf_hub_download
        with open(hf_hub_download(repo, "model_index.json", token=token), encoding="utf-8") as fh:
            idx = json.load(fh)
        comps = {k for k, v in idx.items() if isinstance(v, list) and len(v) in (2, 3) and v[0]}
        comps = pipeline_parts(idx.get("_class_name"), comps)
        if skip:
            comps = {c for c in comps if c not in skip}               # parts of other tasks (MiniMax-H3's reference transformer)
    card = getattr(info, "card_data", None) or {}
    licence = (card.get("license_name") or card.get("license") if hasattr(card, "get") else None) or \
        next((t.split(":", 1)[1] for t in (info.tags or []) if t.startswith("license:")), None)
    want, variant = choose_files(files, comps)
    total = sum(files[f] for f in want)
    import shutil
    free = shutil.disk_usage(os.environ["HF_HOME"]).free
    blobs = os.path.join(os.environ["HF_HOME"], "hub", "models--" + repo.replace("/", "--"), "blobs")
    have = dir_size(blobs)
    if total - have > free * 0.95:
        raise RuntimeError("Not enough disk space for %s: %.1f GB to download, %.1f GB free where the worker keeps its cache." % (repo, (total - have) / 1e9, free / 1e9))
    if total - have > 1e8:
        ctx.log("Downloading %s: %d files, %.1f GB (only the first time; then from the cache)." % (repo, len(want), (total - have) / 1e9))
    stop = threading.Event()
    start = dir_size(blobs)

    def watch():
        while not stop.wait(1.0):
            got = max(0, dir_size(blobs) - start)
            if total:
                ctx.progress(min(5, 5 * got / total), "downloading the model: %.1f of %.1f GB" % (got / 1e9, max(0, total - have) / 1e9))
                ctx.telemetry("download", {"gb": round(got / 1e9, 2), "of_gb": round(max(0, total - have) / 1e9, 2)})
    th = threading.Thread(target=watch, daemon=True)
    th.start()
    try:
        path = snapshot_download(repo, allow_patterns=want, token=token)
    finally:
        stop.set()
        th.join(2)
    return path, variant, licence, total / 1e9


def pipeline_parts(cls, comps):
    """Of the parts a repository lists, those its pipeline takes: some repositories also ship parts for other recipes
    (LTX-2.5: a diffusion decoder, upsamplers, a second transformer) that would only take disk space."""
    try:
        import diffusers
        takes = set(inspect.signature(getattr(diffusers, cls).__init__).parameters) - {"self"}
        keep = {c for c in comps if c in takes}
        return keep or comps
    except Exception:
        return comps


def choose_files(files, comps=None):
    """The pipeline's description, configs and tokenizers, and for each component one set of weights: fp16/bf16
    safetensors where they exist, else safetensors, else .bin. Other runtimes' copies and single-file checkpoints at
    the top of the repository are skipped."""
    names = list(files)
    other = ("onnx", "openvino", ".msgpack", ".h5", ".ckpt", ".pb", ".pt", ".pth", ".gguf", "flax_model", "tf_model")
    small = [n for n in names if "/" in n and not n.endswith(WEIGHTS) and not any(k in n.lower() for k in other)
             and not n.split("/")[-1].startswith(".") and (files.get(n) or 0) < 50e6]
    small += [n for n in names if n in ("model_index.json", "modular_model_index.json")]
    if comps is None:
        comps = {n.split("/")[0] for n in names if "/" in n}
    small = [n for n in small if "/" not in n or n.split("/")[0] in comps]
    comps = sorted(comps)
    fp16 = any(n.endswith(".fp16.safetensors") for n in names)
    want = list(small)
    for c in comps:
        inside = [n for n in names if n.startswith(c + "/") and n.endswith(WEIGHTS) and n.count("/") == 1 and not any(k in n.lower() for k in other)]
        if not inside:
            continue
        pick = [n for n in inside if n.endswith(".fp16.safetensors")] if fp16 else []
        pick = pick or [n for n in inside if n.endswith(".safetensors") and ".fp16." not in n]
        pick = pick or [n for n in inside if n.endswith(".bin") and ".fp16." not in n]
        pick = pick or inside
        want += pick
    if "model_index.json" not in names:
        raise RuntimeError("Not a diffusers pipeline (no model_index.json): give a model in the diffusers format.")
    return sorted(set(want)), ("fp16" if fp16 else None)


def load_pipeline(ctx, src, variant, dev, kind, pre, gb, force=None):
    """The pipeline, placed in memory as the GPU allows: whole on the GPU; its parts taking turns on it; or (an 8 GB GPU
    with a 10 GB text encoder) its layers streamed from the computer's memory group by group as they are needed."""
    import torch
    from diffusers import DiffusionPipeline
    dtype = torch.bfloat16 if kind == "nvidia" else torch.float32
    if pre.get("modular"):
        return load_modular(ctx, src, dev, kind, pre, gb, force)
    args = {"torch_dtype": dtype}
    if variant:
        args["variant"] = variant
    try:
        pipe = DiffusionPipeline.from_pretrained(src, **args)
    except (ImportError, AttributeError, ValueError, KeyError, TypeError) as e:
        import diffusers
        import transformers
        raise RuntimeError("Could not load %s with diffusers %s and transformers %s (%s: %s). A model newer than these packages needs "
                           "newer ones: the block asks for those it was tested with; for an Other model, update diffusers and "
                           "transformers on the machine." % (pre["short"], diffusers.__version__, transformers.__version__,
                                                              type(e).__name__, str(e).splitlines()[0][:300] if str(e) else "")) from None
    if pre.get("vae_fp32") and getattr(pipe, "vae", None) is not None:
        pipe.vae.to(torch.float32)                                    # Wan's video decoder is sharper in full precision
    if pre.get("flow_shift") and getattr(pipe, "scheduler", None) is not None:
        try:
            from diffusers import UniPCMultistepScheduler
            pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=pre["flow_shift"])
        except Exception:
            pass
    if hasattr(pipe, "set_progress_bar_config"):
        pipe.set_progress_bar_config(disable=True)
    pre["quant_used"] = None
    if pre.get("quant"):                                              # before placing it: a quantized model may fit the GPU whole
        pre["quant_used"] = quantize_parts(ctx, torch, [(n, m) for n, m in pipe.components.items() if n.startswith(("transformer", "text_encoder"))],
                                           pre["quant"], kind)[0]
    if kind != "nvidia":
        return pipe.to(dev), "CPU"
    mods = {n: m for n, m in pipe.components.items() if isinstance(m, torch.nn.Module)}
    size = {n: module_bytes(m) for n, m in mods.items()}
    total, biggest = sum(size.values()), max(size.values() or [0])
    vram = torch.cuda.get_device_properties(0).total_memory
    work = max(2.5e9, 0.18 * vram)                                    # room for the video's own data while it is made
    try:
        import psutil
        ram = psutil.virtual_memory().total
    except Exception:
        ram = 0
    gib = lambda b: b / 1e9                                           # noqa: E731
    if pre.get("quant_used") == "w4" or (force in (None, "gpu") and total + work <= vram * 0.95):
        pipe.to(dev)                                                  # (4-bit weights cannot be offloaded: always whole)
        memory = PLACE_TEXT["gpu"]
    elif force in (None, "parts") and (biggest + work <= vram * 0.95 or (pre.get("quant_used") and biggest <= vram * 0.85)) \
            and hasattr(pipe, "enable_model_cpu_offload"):
        # (quantized: whole parts move to the GPU in turn, which works with quantized weights; streaming them does not)
        pipe.enable_model_cpu_offload()
        memory = PLACE_TEXT["parts"]
        ctx.log("%s takes %.1f GB, the GPU has %.1f GB: its parts take turns on the GPU (a little slower)." % (pre["short"], gib(total), gib(vram)))
    else:
        if ram and total > ram * 0.85:
            raise RuntimeError("%s takes %.0f GB and this computer has %.0f GB of memory: it needs a machine with more memory (about %d GB) "
                               "and a larger GPU (a cloud machine), or choose a smaller model." % (pre["short"], gib(total), gib(ram), pre.get("ram") or int(gib(total) * 1.3)))
        if pre.get("quant_used"):
            raise RuntimeError("%s quantized to %s still takes %.1f GB in its largest part, and this GPU has %.1f GB: quantized weights cannot be "
                               "streamed to the GPU layer by layer. Choose 4-bit weights (it then fits whole), or Original (streamed, slower)."
                               % (pre["short"], QUANT_NAMES.get(pre["quant_used"]), gib(biggest), gib(vram)))
        memory = group_offload(ctx, pipe, mods, size, dev, vram, work, ram)
        ctx.log("%s takes %.1f GB, the GPU has %.1f GB: %s (it works on this GPU, more slowly than on one that holds it; "
                "the computer needs about %.0f GB of free memory for it)." % (pre["short"], gib(total), gib(vram), memory, gib(total) * 1.2))
    try:
        if vram < 20e9 and getattr(pipe, "vae", None) is not None and hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()                                  # the video decoded in tiles: no memory peak at the end
    except Exception:
        pass
    return pipe, memory


def load_modular(ctx, src, dev, kind, pre, gb, force=None):
    """A Modular Diffusers pipeline (MiniMax-H3): its parts loaded without those the task does not use, then placed whole on
    the GPU when it holds them, else taking turns on it (the components manager's automatic offloading)."""
    import torch
    from diffusers import ModularPipeline
    try:
        from diffusers import ComponentsManager
    except ImportError:
        ComponentsManager = None
    vram = torch.cuda.get_device_properties(0).total_memory if kind == "nvidia" else 0
    qf = (0.35 if pre.get("quant") == "w4" else 0.55) if pre.get("quant") else 1.0
    whole = kind != "nvidia" or pre.get("quant") == "w4" or (force in (None, "gpu") and gb * qf * 1e9 + max(8e9, 0.15 * vram) <= vram * 0.95)
    cm = None if whole or ComponentsManager is None else ComponentsManager()
    try:
        pipe = ModularPipeline.from_pretrained(src, components_manager=cm) if cm is not None else ModularPipeline.from_pretrained(src)
        names = [n for n in (getattr(pipe, "pretrained_component_names", None) or getattr(pipe, "component_names", None) or [])
                 if n not in (pre.get("skip_parts") or [])]
        try:
            pipe.load_components(names=names or None, torch_dtype=torch.bfloat16)
        except TypeError:
            pipe.load_components(names=names or None, dtype=torch.bfloat16)
    except (ImportError, AttributeError, ValueError, KeyError, TypeError, OSError) as e:
        import diffusers
        raise RuntimeError("Could not load %s with diffusers %s (%s: %s). It needs diffusers 0.40 or newer, with its Modular Diffusers blocks." % (
            pre["short"], diffusers.__version__, type(e).__name__, str(e).splitlines()[0][:300] if str(e) else "")) from None
    pre["quant_used"] = None
    if pre.get("quant"):
        pre["quant_used"] = quantize_parts(ctx, torch, [(n, getattr(pipe, n, None)) for n in names if n.startswith(("transformer", "text_encoder"))],
                                           pre["quant"], kind)[0]
    if cm is None:
        pipe.to(dev)
        memory = PLACE_TEXT["gpu"] if kind == "nvidia" else "CPU"
    else:
        cm.enable_auto_cpu_offload(device=dev)
        memory = PLACE_TEXT["parts"]
        ctx.log("%s takes %.0f GB, the GPU has %.0f GB: its parts take turns on the GPU (a little slower)." % (pre["short"], gb, vram / 1e9))
    return pipe, memory


def group_offload(ctx, pipe, mods, size, dev, vram, work, ram=0):
    """Each large part's layers wait in the computer's memory and come to the GPU group by group as they are needed,
    the next group copied while the current one computes (diffusers' group offloading); small parts stay on the GPU."""
    import torch
    room, keep = vram * 0.95 - work, []
    for n in sorted(mods, key=lambda k: size[k]):
        if size[n] <= min(room, 1.5e9):                               # the video decoder and other small parts
            keep.append(n)
            room -= size[n]
    if hasattr(pipe, "enable_group_offload"):
        try:
            pipe.enable_group_offload(onload_device=dev, offload_device=torch.device("cpu"), offload_type="leaf_level", use_stream=STREAMS,
                                      low_cpu_mem_usage=bool(ram) and sum(size.values()) > ram * 0.4, exclude_modules=keep)
            return PLACE_TEXT["layers"]
        except Exception as e:
            ctx.log("Group offloading is not available here (%s: %s): the layers come one by one instead." % (type(e).__name__, str(e)[:200]))
    pipe.enable_sequential_cpu_offload()
    return "its layers brought from the computer's memory one by one"




def pick_device(want):
    """(device, label, kind): the machine's NVIDIA GPU, or the CPU when asked by name."""
    import torch
    w = str(want or "auto").strip().lower()
    if w.startswith("cpu"):
        return torch.device("cpu"), "CPU (%d threads)" % torch.get_num_threads(), "cpu"
    if torch.cuda.is_available():
        n = torch.cuda.get_device_name(0)
        return torch.device("cuda"), (n if n.upper().startswith("NVIDIA") else "NVIDIA " + n), "nvidia"
    raise RuntimeError("Text to video needs an NVIDIA GPU, and this machine has none usable from PyTorch %s (a Tenstorrent card cannot run "
                       "these models yet). Run the flow on a machine with an NVIDIA GPU (Project > Compute), or set Accelerator to "
                       "CPU for a test: a short video then takes hours." % torch.__version__)


# ---------------------------------------------------------------------------------------------------- helpers
def read_prompts(files):
    """Prompts from a table (a column named prompt, or the first column) or a text file (one per line)."""
    out = []
    for f in files:
        n = f.name.lower()
        if n.endswith(".csv"):
            with open(f.path, newline="", encoding="utf-8", errors="replace") as fh:
                rows = list(csv.DictReader(fh))
            if rows:
                key = next((k for k in rows[0] if k and k.strip().lower() == "prompt"), list(rows[0])[0])
                out += [str(r.get(key) or "").strip() for r in rows]
        elif n.endswith(".txt"):
            out += [x.strip() for x in f.read_text().splitlines()]
        elif n.endswith(".json"):
            d = f.read_json()
            out += [str(x).strip() for x in (d if isinstance(d, list) else d.get("prompts", []))]
    return [x for x in out if x]


def human(s):
    s = int(round(s))
    return "%d s" % s if s < 90 else "%d min" % round(s / 60) if s < 5400 else "%.1f h" % (s / 3600)


def licence_in(folder):
    for name in ("README.md", "readme.md"):
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            with open(path, encoding="utf-8", errors="replace") as fh:
                for line in fh.read(4000).splitlines():
                    if line.strip().lower().startswith(("license_name:", "license:")):
                        return line.split(":", 1)[1].strip()
    return None


def dir_size(d):
    total = 0
    if os.path.isdir(d):
        for e in os.scandir(d):
            try:
                total += e.stat().st_size
            except OSError:
                pass
    return total


def dir_size_tree(d):
    total = 0
    for root, _, fs in os.walk(d):
        for f in fs:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def cache_dir(sub):
    base = os.environ.get("ESASIM_DATA_DIR")
    if not base:
        here = os.path.abspath(os.getcwd())
        jobs = os.path.dirname(os.path.dirname(here))
        base = os.path.dirname(jobs) if os.path.basename(jobs) == "jobs" else here
    d = os.path.join(base, "cache", sub)
    os.makedirs(d, exist_ok=True)
    return d


# ---------------------------------------------------------------- quantization (shared by EsaSim's generative blocks)
# Original: the model as published. 8-bit dynamic: Linear layers with int8 weights, activations quantized on the fly
# (torchao; PyTorch's own on a CPU without it). 8-bit weights / 4-bit weights: weight-only (torchao; 4-bit on NVIDIA only).
# Small parts (under 30M parameters) and decoders (VAE, vocoder) stay as they are.
QUANT_ORIGINAL = "Original (the model's own precision)"
QUANT_OPTIONS = [QUANT_ORIGINAL, "8-bit dynamic (weights and activations)", "8-bit weights", "4-bit weights (NVIDIA GPU)"]


def quant_mode(value):
    s = str(value or "").strip().lower()
    if s.startswith("8-bit dyn") or s in ("dyn8", "int8 dynamic", "dynamic"):
        return "dyn8"
    if s.startswith("8") or s in ("w8", "int8"):
        return "w8"
    if s.startswith("4") or s in ("w4", "int4", "nf4"):
        return "w4"
    return None


QUANT_NAMES = {"dyn8": "8-bit dynamic", "w8": "8-bit weights", "w4": "4-bit weights"}


def quant_dtype(torch, mode, kind, dtype):
    """The dtype to load the model in: 4-bit weights on an NVIDIA GPU compute in bfloat16."""
    return torch.bfloat16 if mode == "w4" and kind == "nvidia" else dtype


def _torchao(ctx):
    """torchao in a folder of its own (no dependencies: it never changes this worker's torch), installed once."""
    import importlib
    import subprocess
    import sys
    try:
        import torchao  # noqa: F401
        from torchao.quantization import quantize_  # noqa: F401
        return True
    except Exception:
        pass
    try:
        from importlib.metadata import version
        tv = version("torch")
    except Exception:
        tv = "unknown"
    base = os.environ.get("ESASIM_DATA_DIR") or os.environ.get("HF_HOME") or os.path.expanduser("~")
    folder = os.path.join(base, "esasim-torchao", "torch-" + "".join(c if c.isalnum() or c == "." else "-" for c in tv))
    marker = os.path.join(folder, ".ready")
    if not os.path.exists(marker):
        ctx.log("Installing torchao for quantization (once per worker)...")
        os.makedirs(folder, exist_ok=True)
        r = subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", "--disable-pip-version-check", "--no-input",
                            "--prefer-binary", "--target", folder, "--no-deps", "torchao"], capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        if r.returncode != 0:
            ctx.log("torchao could not be installed: %s" % ((r.stderr or r.stdout).strip().splitlines() or ["?"])[-1][:300])
            return False
        open(marker, "w").close()
    if folder not in sys.path:
        sys.path.insert(0, folder)
    try:
        importlib.invalidate_caches()
        import torchao  # noqa: F401
        from torchao.quantization import quantize_  # noqa: F401
        return True
    except Exception as e:
        ctx.log("torchao does not load with this torch (%s): %s" % (tv, str(e).splitlines()[0][:300] if str(e) else type(e).__name__))
        return False


def _ao_config(mode):
    from torchao import quantization as q
    names = {"dyn8": ("Int8DynamicActivationInt8WeightConfig", "int8_dynamic_activation_int8_weight"),
             "w8": ("Int8WeightOnlyConfig", "int8_weight_only"), "w4": ("Int4WeightOnlyConfig", "int4_weight_only")}[mode]
    for n in names:
        f = getattr(q, n, None)
        if f is None:
            continue
        if mode != "w4":
            return f()
        try:                                                    # tinygemm: CUDA, bfloat16, no extra package
            return f(group_size=128, int4_packing_format="tile_packed_to_4d")
        except TypeError:
            return f(group_size=128)
    raise RuntimeError("this torchao has no %s" % names[0])


def _quantize_on_gpu(torch, m, cfg):
    """4-bit: each group of Linear layers brought to the GPU in bfloat16 and quantized there, one group at a time (no
    full-size copy of the model on the GPU); then the rest of the module follows."""
    from torchao.quantization import quantize_
    lin = torch.nn.Linear
    for parent in list(m.modules()):
        kids = [c for c in parent.children() if type(c) is lin]
        if not kids:
            continue
        for c in kids:
            c.to(device="cuda", dtype=torch.bfloat16)
        quantize_(parent, cfg, filter_fn=lambda mod, fqn: type(mod) is lin and "." not in fqn)
    m.to(device="cuda", dtype=torch.bfloat16)


TEXT_SIDE = ("attn2.to_k", "attn2.to_v", "add_k_proj", "add_v_proj", "add_q_proj", "context_embedder", "txt_", "text", "caption",
             "encoder_hid", "cross_attn.k", "cross_attn.v", "cross_attention.k", "cross_attention.v")


def _reads_text(fqn):
    """A Linear layer whose input is the prompt's embeddings (diffusers and transformers names)."""
    f = fqn.lower()
    return any(k in f for k in TEXT_SIDE)


def _tensor_bytes(t):
    """Bytes of a tensor; a quantized tensor subclass (torchao) counts the tensors it is made of."""
    flat = getattr(t, "__tensor_flatten__", None)
    if flat is not None and type(t).__name__ not in ("Tensor", "Parameter"):
        try:
            names = flat()[0]
            return sum(_tensor_bytes(getattr(t, a)) for a in names if getattr(t, a, None) is not None)
        except Exception:
            pass
    return t.numel() * t.element_size()


def module_bytes(m):
    """Memory of a module's weights as they are now (quantized weights count their packed size)."""
    total = sum(_tensor_bytes(t) for t in list(m.parameters()) + list(m.buffers()))
    for sub in m.modules():                                     # torch.ao dynamic Linear: packed int8 weights
        pk = getattr(sub, "_packed_params", None)
        if pk is not None:
            try:
                w, b = pk._weight_bias()
                total += w.numel() + (b.numel() * b.element_size() if b is not None else 0)
            except Exception:
                pass
    return total


def quantize_parts(ctx, torch, parts, mode, kind):
    """Quantize the large parts of a model in place. parts: [(name, module)]; kind: nvidia, cpu or tenstorrent.
    Returns (mode used or None, bytes before, bytes after). Everything that cannot be done is said in the log."""
    if not mode:
        return None, 0, 0
    if kind == "tenstorrent":
        ctx.log("Quantization: not on the Tenstorrent chip yet; the model runs as it is.")
        return None, 0, 0
    if mode == "w4" and kind != "nvidia":
        ctx.log("Quantization: 4-bit weights need an NVIDIA GPU; on this %s, 8-bit weights instead." % kind.upper())
        mode = "w8"
    big = [(n, m) for n, m in parts if m is not None and isinstance(m, torch.nn.Module)
           and sum(p.numel() for p in m.parameters()) >= 30e6]
    if not big:
        ctx.log("Quantization: no part of this model is large enough to be worth it; it runs as it is.")
        return None, 0, 0
    before = sum(module_bytes(m) for _, m in big)
    if mode == "w4":                                            # 4-bit weights must stay on the GPU: do they fit?
        try:
            free = torch.cuda.mem_get_info()[0]
            need = sum(sum(p.numel() for p in m.parameters()) for _, m in big) * 0.6
            if need > free * 0.85:
                ctx.log("Quantization: in 4-bit the model would take about %.1f GB of the GPU's %.1f GB free, and 4-bit weights cannot be "
                        "offloaded: 8-bit weights instead (they can take turns on the GPU)." % (need / 1e9, free / 1e9))
                mode = "w8"
        except Exception:
            pass
    ao = {"ok": None}

    def ao_ok():                                                # torchao, looked for (and installed) once
        if ao["ok"] is None:
            ao["ok"] = _torchao(ctx)
        return ao["ok"]
    # on a CPU, 8-bit dynamic is PyTorch's own (fbgemm kernels): torchao's int8 path can be many times slower there
    use_ao = not (mode == "dyn8" and kind == "cpu") and ao_ok()
    if not use_ao:
        if kind == "cpu":
            if mode != "dyn8":
                ctx.log("Quantization: torchao is not available; 8-bit dynamic (PyTorch's own) instead.")
            mode, use_ao = "dyn8", False
        else:
            ctx.log("Quantization: torchao is not available on this worker; the model runs as it is.")
            return None, 0, 0
    import warnings
    warnings.filterwarnings("ignore", message=".*(quantiz|deprecat|tensor.detach).*")
    done = []
    for name, m in big:
        n = sum(p.numel() for p in m.parameters())
        # text encoders: weights only, even in 8-bit dynamic: their activations have outliers that int8 clips, and the
        # prompt is lost (an image of something else)
        m_mode = "w8" if mode == "dyn8" and "text" in name.lower() else mode
        try:
            if m_mode == "dyn8":
                # layers that read the text (cross-attention keys and values, text streams) keep int8 weights only:
                # quantizing their input clips the prompt's outliers and the image no longer follows it
                lin = [k for k, c in m.named_modules() if type(c) is torch.nn.Linear]
                text_side = [k for k in lin if _reads_text(k)]
                if not use_ao and any(p.dtype != torch.float32 for p in m.parameters()):
                    m.float()                                   # torch.ao dynamic quantization takes float32 Linear layers
                if text_side and ao_ok():
                    from torchao.quantization import quantize_
                    quantize_(m, _ao_config("w8"), filter_fn=lambda mod, fqn: type(mod) is torch.nn.Linear and _reads_text(fqn))
                if not use_ao:
                    qc = torch.ao.quantization.default_dynamic_qconfig
                    torch.ao.quantization.quantize_dynamic(m, {k: qc for k in lin if not _reads_text(k)}, dtype=torch.qint8, inplace=True)
                else:
                    from torchao.quantization import quantize_
                    quantize_(m, _ao_config("dyn8"), filter_fn=lambda mod, fqn: type(mod) is torch.nn.Linear and not _reads_text(fqn))
            else:
                if not ao_ok():
                    ctx.log("Quantization: %s stays as it is (weight-only 8-bit needs torchao)." % name)
                    continue
                from torchao.quantization import quantize_
                if m_mode == "w4":
                    try:
                        _quantize_on_gpu(torch, m, _ao_config("w4"))
                    except Exception as e:
                        ctx.log("Quantization: 4-bit is not available here (%s): 8-bit weights for %s." % (str(e).splitlines()[0][:160] if str(e) else type(e).__name__, name))
                        quantize_(m, _ao_config("w8"))
                else:
                    quantize_(m, _ao_config(m_mode))
            done.append("%s %.2fB%s" % (name, n / 1e9, " (weights only)" if m_mode != mode else ""))
        except Exception as e:
            ctx.log("Quantization: %s stays as it is (%s: %s)." % (name, type(e).__name__, str(e).splitlines()[0][:200] if str(e) else ""))
    after = sum(module_bytes(m) for _, m in big)
    if not done:
        return None, before, before
    ctx.log("Quantization: %s on %s: %.2f GB -> %.2f GB." % (QUANT_NAMES[mode], ", ".join(done), before / 1e9, after / 1e9))
    return mode, before, after
