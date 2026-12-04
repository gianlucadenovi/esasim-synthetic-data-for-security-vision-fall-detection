# ── EsaSim block ──────────────────────────────────────────────────────
# Auto-labeller (ws-auto-labeller) · version 1 · worker block, Python: def run(ctx)
# Labels generated videos for the catalog's classes: frames at 2 fps, an open-vocabulary teacher, VLM checks, and a quality filter that says why it drops clips
# Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
# Saved: 2026-12-04
#
# Inputs   ctx.inputs["id"] is a list of files: .path .name .size .read_text() .read_json()
#   videos      Files (mp4)               Videos · optional
#   table       Table (csv)               Videos table · optional
#   prompts     Table (csv)               Prompts · optional
#   catalog     Files (json, yaml)        Catalog
# Outputs  ctx.output("id", "name.ext") is the path to write; ctx.write_json / ctx.write_text
#   frames      Files (jpg, txt, jsonl)   Frames and labels
#   previews    Files (jpg, jsonl)        Previews
#   table       Table (csv)               Clips kept or dropped
#   metrics     Metrics (json)            Metrics
#   telemetry   Live telemetry            ctx.telemetry("channel", data) while it runs
# Settings ctx.params["key"]
#   teacher     select    Teacher = "Grounding DINO base" of Grounding DINO base | Grounding DINO tiny | SAM 3 | YOLO26x (COCO)
#   vlm         select    Checks (vision-language model) = "Qwen3-VL 2B Instruct" of Qwen3-VL 2B Instruct | Qwen3-VL 4B Instruct | none
#   vlm_quant   select    VLM precision = "none" of none | 4-bit
#   fps         number    Frames per second = 2
#   box_threshold number    Box threshold = 0.35
#   text_threshold number    Text threshold = 0.25
#   min_confidence number    Drop clips with a mean score under = 0.4
#   flicker_max number    Drop clips whose brightness jumps more than = 18
#   accelerator select    Accelerator = "auto" of auto | CPU
# Runs on  Any worker, NVIDIA GPU. Return a dict to fill the "result" output.
# Packages torch, transformers>=4.57, ultralytics>=8.4.0, opencv-python-headless, pillow, accelerate (installed by the worker with pip when missing)
# EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
# ── end of EsaSim block header ────────────────────────────────────────

"""Auto-label generated videos: frames at 2 fps, an open-vocabulary teacher for the boxes, a vision-language model for
the checks, and a quality filter that drops bad clips and says why.

Generic: what to look for comes from the catalog. Each class has a teacher: `detect` (the words the open-vocabulary
model looks for), optionally `coco` (the COCO names YOLO26x may use instead), `shape` (a condition on the box, w and
h in pixels) and `check` + `expect` (a yes/no question the vision-language model answers on the crop: "Is this person
lying on the floor?" yes). Classes that share a detection and a question are decided by one answer (hard hat yes /
no). Segmentation classes get masks: from SAM 3 directly, or from SAM 2.1 prompted with the teacher's box.

Teachers: Grounding DINO (base or tiny), SAM 3 (gated on Hugging Face: ask for access first), or YOLO26x (COCO classes
only). Checks: Qwen3-VL (2B or 4B Instruct). Models are loaded one after the other, so an 8 GB GPU is enough.

Quality filter, per clip, each with its reason: flicker (the picture's brightness jumps between frames), the action
not seen (a positive clip where the teacher never finds the event's classes), a look-alike that is really a positive
(a hard-negative clip where the event's classes are found), the clip does not match its prompt or its people are
malformed (the vision-language model on three frames), the teacher not confident (mean score under the threshold).

No faces: heads are blurred in the saved frames (the top of each upright person and each head box, plus faces found
by OpenCV's cascade). Output: images/t2v/<event>/*.jpg, labels/t2v/<event>/*.txt (YOLO polygons; a box is a
rectangle), meta/t2v.jsonl (labels "automatic", teacher scores), clips.csv (kept or dropped, and why), previews,
and t2v_metrics.json with the GPU-minutes per 1,000 kept frames (generation and labelling together).
"""
import csv
import gc
import json
import math
import os
import re
import time

COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light", "fire hydrant", "stop sign",
        "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
        "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
        "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv",
        "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
        "scissors", "teddy bear", "hair drier", "toothbrush"]
TEACHERS = {"Grounding DINO base": "IDEA-Research/grounding-dino-base", "Grounding DINO tiny": "IDEA-Research/grounding-dino-tiny",
            "SAM 3": "facebook/sam3", "YOLO26x (COCO)": "yolo26x.pt"}
VLMS = {"Qwen3-VL 2B Instruct": "Qwen/Qwen3-VL-2B-Instruct", "Qwen3-VL 4B Instruct": "Qwen/Qwen3-VL-4B-Instruct", "none": None}


def phrases(det):
    return [x.strip().lower() for x in re.split(r"[.;,]", str(det or "")) if x.strip()]


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def nms(dets, thr=0.6):
    out = []
    for d in sorted(dets, key=lambda x: -x["score"]):
        if all(iou(d["box"], o["box"]) < thr for o in out):
            out.append(d)
    return out


def free(*objs):
    for o in objs:
        del o
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def run(ctx):
    t0 = time.time()
    p = ctx.params
    import numpy as np
    import cv2
    cat = None
    for f in ctx.inputs.get("catalog", []) or []:
        if f.name.endswith("catalog.json"):
            cat = f.read_json()
    if not cat:
        raise ValueError("Wire the Event catalog block's catalog output into Catalog.")
    prompts = []
    for f in ctx.inputs.get("prompts", []) or []:
        if f.name.endswith(".csv"):
            prompts += list(csv.DictReader(open(f.path, newline="", encoding="utf-8")))
    vids_tab = []
    for f in ctx.inputs.get("table", []) or []:
        if f.name.endswith(".csv"):
            vids_tab += list(csv.DictReader(open(f.path, newline="", encoding="utf-8")))
    gen_s = sum(float(r.get("made_in_s") or 0) for r in vids_tab)
    files = {f.name: f for f in ctx.inputs.get("videos", []) or []}
    videos = [f for n, f in sorted(files.items()) if n.lower().endswith(".mp4")]
    classes = cat["classes"]
    if not videos:
        ctx.log("No videos (source render only, or nothing generated): nothing to label.")
        ctx.write_text("frames", "meta/t2v.jsonl", "")
        ctx.write_json("metrics", "t2v_metrics.json", {"source": "text_to_video", "frames": 0, "clips": 0, "skipped": True})
        with open(ctx.output("table", "clips.csv"), "w", newline="") as fh:
            csv.writer(fh).writerow(["clip", "event", "sample", "kept", "reason", "prompt"])
        return {"frames": 0}
    by_prompt = {}
    for r in prompts:
        by_prompt.setdefault(r["prompt"].strip(), []).append(r)
    row_of = {}
    for r in vids_tab:
        nm = os.path.basename(r.get("file") or "")
        lst = by_prompt.get((r.get("prompt") or "").strip()) or []
        row_of[nm] = lst[0] if lst else {"event": "", "sample": "positive", "prompt": r.get("prompt", "")}
    fps_out = float(p.get("fps") or 2.0)
    box_thr, txt_thr = float(p.get("box_threshold") or 0.35), float(p.get("text_threshold") or 0.25)
    min_conf = float(p.get("min_confidence") or 0.40)
    flicker_max = float(p.get("flicker_max") or 18.0)
    teacher = str(p.get("teacher") or "Grounding DINO base")
    vlm_name = str(p.get("vlm") or "Qwen3-VL 2B Instruct")
    import torch
    dev = "cuda" if torch.cuda.is_available() and str(p.get("accelerator") or "auto") != "CPU" else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32

    # 1 · frames at 2 fps, and the flicker of each clip
    clips = []
    for v in videos:
        cap = cv2.VideoCapture(v.path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 16.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        allf, lum = [], []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            allf.append(fr)
            lum.append(float(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).mean()))
        cap.release()
        if not allf:
            clips.append({"name": v.name, "frames": [], "drop": "unreadable video"})
            continue
        dur = len(allf) / fps
        idx = [min(len(allf) - 1, int(((i + 0.5) / fps_out) * fps)) for i in range(max(1, int(dur * fps_out)))]
        jumps = np.abs(np.diff(lum)) if len(lum) > 1 else np.zeros(1)
        flick = float(np.percentile(jumps, 98)) if len(jumps) else 0.0
        meta = row_of.get(v.name) or {"event": "", "sample": "positive", "prompt": ""}
        clips.append({"name": v.name, "frames": [allf[i] for i in idx], "times": [i / fps for i in idx], "flicker": flick, "meta": meta,
                      "drop": "flicker (brightness jumps %.0f)" % flick if flick > flicker_max else None})
        del allf
    ctx.progress(10, "%d clips read" % len(clips))

    # 2 · the teacher's detections
    det_words = sorted({ph for c in classes for ph in phrases((c.get("teacher") or {}).get("detect"))})
    seg_classes = {c["id"] for c in classes if c["task"] == "segment"}
    used = teacher
    dets = {}                      # (clip index, frame index) -> [{box, score, phrase, mask}]

    def run_gdino(model_id):
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        proc = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id, torch_dtype=dtype).to(dev).eval()
        text = ". ".join(det_words) + "."
        for ci, c in enumerate(clips):
            if c["drop"]:
                continue
            for fi, fr in enumerate(c["frames"]):
                from PIL import Image
                im = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
                inp = proc(images=im, text=text, return_tensors="pt").to(dev)
                if dtype == torch.float16:
                    inp["pixel_values"] = inp["pixel_values"].half()
                with torch.no_grad():
                    out = model(**inp)
                try:
                    res = proc.post_process_grounded_object_detection(out, inp["input_ids"], threshold=box_thr, text_threshold=txt_thr, target_sizes=[im.size[::-1]])[0]
                except TypeError:
                    res = proc.post_process_grounded_object_detection(out, inp["input_ids"], box_threshold=box_thr, text_threshold=txt_thr, target_sizes=[im.size[::-1]])[0]
                labs = res.get("text_labels", res.get("labels"))
                lst = []
                for b, s, l in zip(res["boxes"].tolist(), res["scores"].tolist(), labs):
                    l = str(l).lower().strip()
                    ph = next((w for w in det_words if w == l), None) or next((w for w in det_words if w in l or l in w), None)
                    if ph:
                        lst.append({"box": [float(x) for x in b], "score": float(s), "phrase": ph})
                dets[(ci, fi)] = lst
            ctx.progress(10 + int(40 * (ci + 1) / len(clips)), "teacher: clip %d of %d" % (ci + 1, len(clips)))
        free(model, proc)

    def run_sam3():
        from transformers import Sam3Processor, Sam3Model
        from PIL import Image
        proc = Sam3Processor.from_pretrained(TEACHERS["SAM 3"])
        model = Sam3Model.from_pretrained(TEACHERS["SAM 3"], torch_dtype=dtype).to(dev).eval()
        for ci, c in enumerate(clips):
            if c["drop"]:
                continue
            for fi, fr in enumerate(c["frames"]):
                im = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
                lst = []
                for w in det_words:
                    inp = proc(images=im, text=w, return_tensors="pt").to(dev)
                    with torch.no_grad():
                        out = model(**inp)
                    res = proc.post_process_instance_segmentation(out, threshold=box_thr, mask_threshold=0.5, target_sizes=inp.get("original_sizes").tolist())[0]
                    for k in range(len(res["scores"])):
                        lst.append({"box": [float(x) for x in res["boxes"][k].tolist()], "score": float(res["scores"][k]), "phrase": w,
                                    "mask": res["masks"][k].cpu().numpy().astype(bool)})
                dets[(ci, fi)] = lst
            ctx.progress(10 + int(40 * (ci + 1) / len(clips)), "teacher: clip %d of %d" % (ci + 1, len(clips)))
        free(model, proc)

    def run_yolo():
        from ultralytics import YOLO
        model = YOLO(TEACHERS["YOLO26x (COCO)"])
        coco_to = {}
        for c in classes:
            for nm in (c.get("teacher") or {}).get("coco") or []:
                coco_to.setdefault(nm, phrases(c["teacher"].get("detect"))[0])
        for ci, c in enumerate(clips):
            if c["drop"]:
                continue
            res = model.predict(c["frames"], conf=box_thr, verbose=False, device=0 if dev == "cuda" else "cpu")
            for fi, r in enumerate(res):
                lst = []
                for b, s, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                    nm = COCO[int(k)] if int(k) < len(COCO) else ""
                    if nm in coco_to:
                        lst.append({"box": b, "score": float(s), "phrase": coco_to[nm]})
                dets[(ci, fi)] = lst
        free(model)

    try:
        if teacher == "SAM 3":
            run_sam3()
        elif teacher.startswith("YOLO26x"):
            run_yolo()
        else:
            run_gdino(TEACHERS.get(teacher, TEACHERS["Grounding DINO base"]))
    except Exception as e:
        if teacher.startswith("YOLO26x"):
            raise
        ctx.log("%s could not run (%s: %s); falling back to YOLO26x on the COCO classes the catalog names." % (teacher, type(e).__name__, str(e)[:200]))
        used = "YOLO26x (COCO) [fallback]"
        dets.clear()
        run_yolo()

    # 3 · masks for segmentation classes (SAM 2.1 from the boxes, unless SAM 3 made them)
    seg_words = {ph for c in classes if c["id"] in seg_classes for ph in phrases((c.get("teacher") or {}).get("detect"))}
    if seg_words and not used.startswith("SAM 3"):
        try:
            from transformers import Sam2Processor, Sam2Model
            from PIL import Image
            sp = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-tiny")
            sm = Sam2Model.from_pretrained("facebook/sam2.1-hiera-tiny").to(dev).eval()
            for (ci, fi), lst in dets.items():
                want = [d for d in lst if d["phrase"] in seg_words]
                if not want:
                    continue
                im = Image.fromarray(cv2.cvtColor(clips[ci]["frames"][fi], cv2.COLOR_BGR2RGB))
                inp = sp(images=im, input_boxes=[[d["box"] for d in want]], return_tensors="pt").to(dev)
                with torch.no_grad():
                    out = sm(**inp, multimask_output=False)
                masks = sp.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"])[0]
                for d, mk in zip(want, masks):
                    d["mask"] = mk[0].numpy().astype(bool)
            free(sm, sp)
        except Exception as e:
            ctx.log("SAM 2.1 masks not available (%s): segmentation labels are the teacher's boxes." % str(e)[:160])

    # 4 · the vision-language checks: per crop (class questions) and per clip (matches its prompt, people not malformed)
    answers = {}
    vlm = proc_v = None
    if VLMS.get(vlm_name):
        try:
            from transformers import AutoProcessor, AutoModelForImageTextToText
            proc_v = AutoProcessor.from_pretrained(VLMS[vlm_name])
            kw = {"torch_dtype": torch.bfloat16 if dev == "cuda" and torch.cuda.is_bf16_supported() else dtype}
            if str(p.get("vlm_quant") or "none") == "4-bit" and dev == "cuda":
                from transformers import BitsAndBytesConfig
                kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
            vlm = AutoModelForImageTextToText.from_pretrained(VLMS[vlm_name], **kw)
            if "quantization_config" not in kw:
                vlm = vlm.to(dev)
            vlm.eval()
        except Exception as e:
            ctx.log("The vision-language model could not load (%s): classes with a check are not assigned, clips are not checked against their prompts." % str(e)[:200])
            vlm = None

    def ask(img_bgr, question):
        if vlm is None:
            return None
        from PIL import Image
        im = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": question + " Answer yes or no."}]}]
        inp = proc_v.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(vlm.device)
        with torch.no_grad():
            out = vlm.generate(**inp, max_new_tokens=4, do_sample=False)
        txt = proc_v.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip().lower()
        return txt.startswith("y")

    # 5 · classes per frame, the quality filter, writing
    rows, meta, kept_frames, previews, gallery = [], [], 0, 0, []
    reasons = {}
    ev_cls = {}
    for c in classes:
        ev_cls.setdefault(c["event"], set()).add(c["id"])
    shape_code = {c["id"]: (compile(str(c["teacher"]["shape"]), "<shape>", "eval") if (c.get("teacher") or {}).get("shape") else None) for c in classes}
    face = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
    for ci, c in enumerate(clips):
        m_ = c.get("meta") or {}
        event, sample = m_.get("event", ""), m_.get("sample", "positive")
        labels_per_frame, scores = [], []
        if not c["drop"]:
            for fi, fr in enumerate(c["frames"]):
                h, w = fr.shape[:2]
                lab = []
                for cl in classes:
                    tch = cl.get("teacher") or {}
                    words = phrases(tch.get("detect"))
                    cand = [d for d in dets.get((ci, fi), []) if d["phrase"] in words]
                    for d in nms(cand):
                        x0, y0, x1, y1 = d["box"]
                        bw, bh = x1 - x0, y1 - y0
                        if bw < 4 or bh < 4:
                            continue
                        if shape_code[cl["id"]] is not None and not eval(shape_code[cl["id"]], {"__builtins__": {}}, {"w": bw, "h": bh}):
                            continue
                        if tch.get("check"):
                            key = (ci, fi, tuple(round(v) for v in d["box"]), tch["check"])
                            if key not in answers:
                                pad = 0.15
                                crop = fr[max(0, int(y0 - pad * bh)):min(h, int(y1 + pad * bh)), max(0, int(x0 - pad * bw)):min(w, int(x1 + pad * bw))]
                                answers[key] = ask(crop, tch["check"]) if crop.size else None
                            a = answers[key]
                            if a is None or a != (str(tch.get("expect")).lower() in ("yes", "true")):
                                continue
                        lab.append((cl["id"], d))
                        scores.append(d["score"])
                labels_per_frame.append(lab)
            pos_ids = ev_cls.get(event, set())
            share = sum(1 for lab in labels_per_frame if any(cid in pos_ids for cid, _ in lab)) / max(1, len(labels_per_frame))
            if sample == "positive" and pos_ids and share < 0.3:
                c["drop"] = "action not seen (the event's classes in %.0f%% of frames)" % (100 * share)
            elif sample == "hard_negative" and share > 0.3:
                c["drop"] = "the look-alike reads as a positive (%.0f%% of frames)" % (100 * share)
            elif scores and float(np.mean(scores)) < min_conf:
                c["drop"] = "teacher not confident (mean score %.2f)" % float(np.mean(scores))
            if not c["drop"] and vlm is not None:
                k = len(c["frames"])
                trio = [c["frames"][i] for i in sorted({0, k // 2, k - 1})]
                hh = 360
                strip = np.hstack([cv2.resize(x, (int(x.shape[1] * hh / x.shape[0]), hh)) for x in trio])
                scen = re.sub(r",\s*realistic surveillance.*$", "", m_.get("prompt", ""))
                if ask(strip, "These are frames from one CCTV clip, left to right in time. Does the clip show this: %s?" % scen) is False:
                    c["drop"] = "does not match its prompt"
                elif ask(strip, "Do the people in these frames look malformed, with extra, missing or melted limbs or bodies?") is True:
                    c["drop"] = "malformed people"
        kept = not c["drop"]
        reasons[c["drop"].split(" (")[0] if c["drop"] else "kept"] = reasons.get(c["drop"].split(" (")[0] if c["drop"] else "kept", 0) + 1
        rows.append({"clip": c["name"], "event": event, "sample": sample, "kept": "yes" if kept else "no", "reason": c["drop"] or "",
                     "frames": len(c["frames"]) if kept else 0, "flicker": round(c.get("flicker", 0), 1),
                     "mean_score": round(float(np.mean(scores)), 3) if scores else "", "prompt": m_.get("prompt", "")})
        if not kept:
            continue
        stem = re.sub(r"[^A-Za-z0-9_-]+", "-", os.path.splitext(c["name"])[0])
        for fi, (fr, lab) in enumerate(zip(c["frames"], labels_per_frame)):
            h, w = fr.shape[:2]
            img = fr.copy()
            # no faces: the top of upright people, head boxes, and faces OpenCV finds
            for cid, d in lab:
                x0, y0, x1, y1 = [int(v) for v in d["box"]]
                cname = classes[cid]["name"]
                if (y1 - y0) > 1.3 * (x1 - x0) or "head" in cname:
                    hy = y0 + int((y1 - y0) * (1.0 if "head" in cname else 0.2))
                    roi = img[max(0, y0):max(0, hy), max(0, x0):max(0, x1)]
                    if roi.size:
                        img[max(0, y0):max(0, hy), max(0, x0):max(0, x1)] = cv2.GaussianBlur(roi, (0, 0), max(3, (x1 - x0) / 6))
            for (fx, fy, fw, fh) in face.detectMultiScale(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 1.1, 4, minSize=(12, 12)):
                img[fy:fy + fh, fx:fx + fw] = cv2.GaussianBlur(img[fy:fy + fh, fx:fx + fw], (0, 0), max(3, fw / 4))
            name = "%s__f%02d" % (stem, fi)
            ev_dir = event or "unknown"
            rel = "images/t2v/%s/%s.jpg" % (ev_dir, name)
            cv2.imwrite(ctx.output("frames", rel), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            lines, counts = [], {}
            for cid, d in lab:
                mk = d.get("mask")
                if mk is not None and cid in seg_classes:
                    cnts, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if cnts:
                        pts = cv2.approxPolyDP(max(cnts, key=cv2.contourArea), 1.5, True).reshape(-1, 2)
                        if len(pts) >= 3:
                            lines.append("%d " % cid + " ".join("%.5f %.5f" % (x / w, y / h) for x, y in pts))
                            counts[classes[cid]["name"]] = counts.get(classes[cid]["name"], 0) + 1
                            continue
                x0, y0, x1, y1 = d["box"]
                x0, y0, x1, y1 = max(0, x0) / w, max(0, y0) / h, min(w, x1) / w, min(h, y1) / h
                lines.append("%d %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f" % (cid, x0, y0, x1, y0, x1, y1, x0, y1))
                counts[classes[cid]["name"]] = counts.get(classes[cid]["name"], 0) + 1
            with open(ctx.output("frames", "labels/t2v/%s/%s.txt" % (ev_dir, name)), "w") as fh:
                fh.write("".join(x + "\n" for x in lines))
            conds = str(m_.get("conditions") or "").split()
            meta.append(json.dumps({"file": rel, "source": "text_to_video", "event": event, "sample": sample, "scenario": m_.get("template", ""),
                                    "clip": stem, "environment": m_.get("environment", ""), "camera": "t2v", "t": round(c["times"][fi], 2),
                                    "time": m_.get("time", ""), "night_ir": str(m_.get("night_ir")) == "True", "glare": "glare" in conds,
                                    "motion_blur": "motion_blur" in conds, "weather": next((x for x in conds if x in ("haze", "rain_on_lens")), "clear"),
                                    "crowd": "crowd" in conds, "labels": "automatic", "teacher": used, "vlm": vlm_name if vlm is not None else "none",
                                    "classes": counts, "catalog": cat.get("version"), "shows_subject": True}))
            kept_frames += 1
            if previews < 80 and lab and (fi % 3 == 0):
                im2 = img.copy()
                for cid, d in lab:
                    x0, y0, x1, y1 = [int(v) for v in d["box"]]
                    cv2.rectangle(im2, (x0, y0), (x1, y1), (60, 200, 255), 2)
                    cv2.putText(im2, "%s %.2f" % (classes[cid]["name"], d["score"]), (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 200, 255), 1, cv2.LINE_AA)
                cv2.imwrite(ctx.output("previews", "t2v_%s.jpg" % name), im2)
                previews += 1
                gallery.append(json.dumps({"file": "t2v_%s.jpg" % name, "event": event, "sample": sample, "source": "text_to_video", "classes": counts,
                                           "conditions": [x for x in [m_.get("time", ""), "night_ir" if str(m_.get("night_ir")) == "True" else ""] + conds + [m_.get("environment", "")] if x],
                                           "labels": "automatic", "scenario": m_.get("template", "")}))
        ctx.progress(60 + int(39 * (ci + 1) / len(clips)), "checked %d of %d clips" % (ci + 1, len(clips)))
    free(vlm, proc_v)
    ctx.write_text("frames", "meta/t2v.jsonl", "\n".join(meta) + ("\n" if meta else ""))
    ctx.write_text("previews", "gallery.jsonl", "\n".join(gallery) + ("\n" if gallery else ""))
    ctx.write_text("frames", "classes.txt", "".join(c["name"] + "\n" for c in classes))
    with open(ctx.output("table", "clips.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["clip", "event", "sample", "kept", "reason", "frames", "flicker", "mean_score", "prompt"])
        wr.writeheader()
        wr.writerows(rows)
    with open(ctx.output("table", "kept_dropped.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["outcome", "clips"])
        for k_, v_ in sorted(reasons.items(), key=lambda kv: -kv[1]):
            wr.writerow([k_, v_])
    label_s = time.time() - t0
    mets = {"source": "text_to_video", "clips": len(clips), "kept": reasons.get("kept", 0), "dropped": len(clips) - reasons.get("kept", 0),
            "reasons": reasons, "frames": kept_frames, "teacher": used, "vlm": vlm_name if vlm is not None else "none",
            "generation_gpu_minutes": round(gen_s / 60, 1), "labelling_minutes": round(label_s / 60, 1),
            "compute_minutes_per_1000_frames": round((gen_s + label_s) / 60 / max(1, kept_frames) * 1000, 1), "labels": "automatic", "catalog": cat.get("version")}
    ctx.write_json("metrics", "t2v_metrics.json", mets)
    ctx.log("%d of %d clips kept (%s); %d frames labelled by %s; %.1f GPU-minutes per 1,000 frames (generation and labelling)." % (
        mets["kept"], len(clips), ", ".join("%s %d" % kv for kv in reasons.items()), kept_frames, used, mets["compute_minutes_per_1000_frames"]))
    return mets
