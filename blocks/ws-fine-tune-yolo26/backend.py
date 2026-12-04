# ── EsaSim block ──────────────────────────────────────────────────────
# Fine-tune YOLO26 (ws-fine-tune-yolo26) · version 1 · worker block, Python: def run(ctx)
# Fine-tunes YOLO26 (n, s or m) on one data variant (real / +render / +t2v / +both / synthetic only), one model per task, saved with a model card
# Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
# Saved: 2026-12-04
#
# Inputs   ctx.inputs["id"] is a list of files: .path .name .size .read_text() .read_json()
#   dataset     Files                     Dataset · several
# Outputs  ctx.output("id", "name.ext") is the path to write; ctx.write_json / ctx.write_text
#   model       Files (pt, json)          Model and card
#   curve       Table (csv)               Summary
#   telemetry   Live telemetry            ctx.telemetry("channel", data) while it runs
# Settings ctx.params["key"]
#   variant     select    Variant = "D \u00b7 real + both" of A · real only | B · real + rendered | C · real + text-to-video | D · real…
#   sources     text      Sources (Custom) = ""
#   size        select    Model size = "n" of n | s | m
#   epochs      number    Epochs = 60
#   imgsz       number    Image size = 640
#   batch       number    Batch = 16
#   patience    number    Early stop patience (0 = off) = 0
#   workers     number    Data loader workers = 4
#   seed        number    Seed = 0
# Runs on  Any worker, NVIDIA GPU. Return a dict to fill the "result" output.
# Packages torch, ultralytics>=8.4.0 (installed by the worker with pip when missing)
# EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
# ── end of EsaSim block header ────────────────────────────────────────

"""Fine-tune YOLO26 on a training variant of the dataset, and save each model with its catalog version and data recipe.

Variants (same seed and settings across them, so they compare): real only, real + rendered, real + text-to-video,
real + both, synthetic only (rendered and text-to-video, the sim-to-real check), or Custom (the sources you list).
The variant chooses which sources' train frames are read; validation is the real val split when the variant has real
data (the same for every such variant), else the synthetic val split. The test splits are never read here.

One model per task the chosen classes need: box classes train YOLO26 detect, segment classes YOLO26-seg, pose classes
YOLO26-pose (n by default, s or m), from the COCO checkpoint, on the worker's NVIDIA GPU. Class ids are renumbered per
task; the model card keeps the mapping. Live values on the channel train (epoch, losses, mAP50, mAP50-95, precision,
recall) for the charts. Output: <variant>_<task>.pt and <variant>_<task>.json (the card: catalog version, classes,
sources and their frame counts, settings, seed, a hash of the training file list, final metrics), and the curve.
"""
import csv
import hashlib
import json
import os
import shutil
import time

VARIANTS = {"A · real only": ["real"], "B · real + rendered": ["real", "render"], "C · real + text-to-video": ["real", "t2v"],
            "D · real + both": ["real", "render", "t2v"], "E · synthetic only": ["render", "t2v"]}
TASK_SUFFIX = {"box": "", "segment": "-seg", "pose": "-pose"}


def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        return
    try:
        os.link(src, dst)
    except Exception:
        shutil.copyfile(src, dst)


def run(ctx):
    p = ctx.params
    variant = str(p.get("variant") or "D · real + both")
    if variant.startswith("Custom"):
        sources = [s.strip() for s in str(p.get("sources") or "").split(",") if s.strip()]
    else:
        sources = VARIANTS.get(variant)
        if sources is None:
            raise ValueError("Variant: one of %s, or Custom." % ", ".join(VARIANTS))
    size = str(p.get("size") or "n")
    epochs, imgsz, seed = int(p.get("epochs") or 60), int(p.get("imgsz") or 640), int(p.get("seed") or 0)
    batch = int(p.get("batch") or 16)
    tag = variant.split(" ")[0] if not variant.startswith("Custom") else "custom"
    files = ctx.inputs.get("dataset", []) or []
    man = cat = None
    by_rel = {}
    for f in files:
        rel = (getattr(f, "rel", None) or f.name).replace("\\", "/")
        for root in ("images/", "labels/", "kpts/"):
            if root in rel:
                by_rel[rel[rel.index(root):]] = f
                break
        if f.name == "manifest.csv":
            man = list(csv.DictReader(open(f.path, newline="", encoding="utf-8")))
        if f.name == "catalog.json":
            cat = f.read_json()
    if man is None or cat is None:
        raise ValueError("Wire the dataset of the Merge and split block (with manifest.csv and catalog.json).")
    classes = cat["classes"]
    tasks = sorted({c["task"] for c in classes})
    has_real = any(r["source"] == "real" and r["split"] == "train" for r in man)
    use_real_val = "real" in sources and any(r["source"] == "real" and r["split"] == "val" for r in man)
    src_of = {"render": "render", "t2v": "text_to_video", "real": "real"}
    want_src = {src_of[s] for s in sources}
    if "real" in sources and not has_real:
        ctx.log("This variant asks for real data, but the dataset has no real training frames: it trains on its other sources only.")
    import torch
    from ultralytics import YOLO
    dev = 0 if torch.cuda.is_available() else "cpu"
    work = os.path.join(getattr(ctx, "folder", None) or ".", "yolo_%s" % tag)
    shutil.rmtree(work, ignore_errors=True)
    outs = {}
    for task in tasks:
        tcls = [c for c in classes if c["task"] == task]
        remap = {c["id"]: i for i, c in enumerate(tcls)}
        counts = {"train": {}, "val": {}}
        listing = []
        for r in man:
            sp = r["split"]
            if sp == "train" and r["source"] in want_src:
                pass
            elif sp == "val" and ((use_real_val and r["source"] == "real") or (not use_real_val and r["source"] != "real" and r["source"] in want_src)):
                pass
            else:
                continue
            img = by_rel.get(r["file"])
            if img is None:
                continue
            lab_rel = "labels/" + r["file"][len("images/"):].rsplit(".", 1)[0] + ".txt"
            kp_rel = "kpts/" + r["file"][len("images/"):].rsplit(".", 1)[0] + ".txt"
            src_lab = by_rel.get(kp_rel if task == "pose" else lab_rel)
            lines = []
            if src_lab is not None:
                for ln in open(src_lab.path).read().splitlines():
                    parts = ln.split()
                    if parts and int(parts[0]) in remap:
                        vals = parts[1:]
                        if task == "box" and len(vals) > 4:               # polygon -> box
                            xs, ys = [float(x) for x in vals[0::2]], [float(y) for y in vals[1::2]]
                            vals = ["%.5f" % ((min(xs) + max(xs)) / 2), "%.5f" % ((min(ys) + max(ys)) / 2), "%.5f" % (max(xs) - min(xs)), "%.5f" % (max(ys) - min(ys))]
                        lines.append(" ".join([str(remap[int(parts[0])])] + vals))
            stem = r["file"][len("images/"):].replace("/", "__")
            dst_img = os.path.join(work, task, "images", sp, stem)
            link(img.path, dst_img)
            os.makedirs(os.path.join(work, task, "labels", sp), exist_ok=True)
            with open(os.path.join(work, task, "labels", sp, stem.rsplit(".", 1)[0] + ".txt"), "w") as fh:
                fh.write("".join(x + "\n" for x in lines))
            counts[sp][r["source"]] = counts[sp].get(r["source"], 0) + 1
            listing.append(stem)
        if not counts["train"]:
            ctx.log("Task %s: no training frames from %s: skipped." % (task, ", ".join(sources)))
            continue
        yaml_path = os.path.join(work, task, "data.yaml")
        with open(yaml_path, "w") as fh:
            fh.write("path: %s\ntrain: images/train\nval: images/val\nnames:\n" % os.path.join(work, task).replace("\\", "/"))
            for i, c in enumerate(tcls):
                fh.write("  %d: %s\n" % (i, c["name"]))
            if task == "pose":
                fh.write("kpt_shape: [17, 3]\nflip_idx: [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]\n")
        if not counts["val"]:
            ctx.log("Task %s: no validation frames; the train frames validate (look at the test results, not at val)." % task)
            with open(yaml_path) as fh:
                y = fh.read().replace("val: images/val", "val: images/train")
            open(yaml_path, "w").write(y)
        base = "yolo26%s%s.pt" % (size, TASK_SUFFIX[task])
        model = YOLO(base)
        curve = []
        t0 = time.time()

        def on_epoch(trainer, task=task):
            m = trainer.metrics or {}
            li = trainer.label_loss_items(trainer.tloss, prefix="train") if hasattr(trainer, "label_loss_items") else {}
            row = {"variant": tag, "task": task, "epoch": int(trainer.epoch) + 1}
            for k, v in dict(li).items():
                row[k.replace("train/", "")] = round(float(v), 4)
            for k_out, k_in in (("precision", "metrics/precision(B)"), ("recall", "metrics/recall(B)"), ("mAP50", "metrics/mAP50(B)"),
                                ("mAP50_95", "metrics/mAP50-95(B)"), ("mask_mAP50", "metrics/mAP50(M)"), ("pose_mAP50", "metrics/mAP50(P)")):
                if k_in in m:
                    row[k_out] = round(float(m[k_in]), 4)
            curve.append(row)
            ctx.telemetry("train", row)
            ctx.progress(int(100 * (tasks.index(task) + (trainer.epoch + 1) / epochs) / len(tasks)), "%s %s: epoch %d/%d" % (tag, task, trainer.epoch + 1, epochs))
        model.add_callback("on_fit_epoch_end", on_epoch)
        res = model.train(data=yaml_path, epochs=epochs, imgsz=imgsz, batch=batch, seed=seed, deterministic=True, device=dev,
                          project=os.path.join(work, "runs"), name=task, exist_ok=True, verbose=False, plots=False,
                          workers=int(p.get("workers") or 4), patience=int(p.get("patience") or 0) or epochs)
        best = os.path.join(work, "runs", task, "weights", "best.pt")
        if not os.path.exists(best):
            best = os.path.join(work, "runs", task, "weights", "last.pt")
        name = "%s_%s" % (tag, task)
        shutil.copyfile(best, ctx.output("model", name + ".pt"))
        final = curve[-1] if curve else {}
        card = {"format": "esasim.vision-factory.model/1", "model": name + ".pt", "variant": variant, "variant_tag": tag, "task": task,
                "base": base, "sources": sources, "catalog": cat.get("version"), "classes": [{"id": i, "name": c["name"], "event": c["event"],
                                                                                              "catalog_id": c["id"]} for i, c in enumerate(tcls)],
                "frames": counts, "validation": "real val" if use_real_val else "synthetic val",
                "settings": {"epochs": epochs, "imgsz": imgsz, "batch": batch, "seed": seed, "size": size},
                "train_files_sha1": hashlib.sha1("\n".join(sorted(listing)).encode()).hexdigest(), "final": final,
                "train_minutes": round((time.time() - t0) / 60, 1), "device": torch.cuda.get_device_name(0) if dev == 0 else "cpu"}
        ctx.write_json("model", name + ".json", card)
        outs[task] = card
    if not outs:
        raise ValueError("Nothing trained: variant %s has no training frames in this dataset." % variant)
    rows = []
    for c in outs.values():
        rows.append({"variant": tag, "task": c["task"], "train_frames": sum(c["frames"]["train"].values()), "val": c["validation"],
                     "mAP50": c["final"].get("mAP50", ""), "mAP50_95": c["final"].get("mAP50_95", ""), "minutes": c["train_minutes"]})
    with open(ctx.output("curve", "%s_summary.csv" % tag), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return {t: {"mAP50": c["final"].get("mAP50"), "frames": c["frames"]["train"]} for t, c in outs.items()}
