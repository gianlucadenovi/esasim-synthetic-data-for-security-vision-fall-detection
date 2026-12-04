# ── EsaSim block ──────────────────────────────────────────────────────
# Real data (ws-real-data) · version 1 · worker block, Python: def run(ctx)
# A public dataset turned into the catalog's classes (by the event's real_data), split without leakage, heads and faces blurred
# Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
# Saved: 2026-12-04
#
# Inputs   ctx.inputs["id"] is a list of files: .path .name .size .read_text() .read_json()
#   files       Files                     Dataset files · several
#   catalog     Files (json, yaml)        Catalog
# Outputs  ctx.output("id", "name.ext") is the path to write; ctx.write_json / ctx.write_text
#   frames      Files (jpg, txt, jsonl)   Frames and labels
#   report      Table (csv, json)         Report
#   telemetry   Live telemetry            ctx.telemetry("channel", data) while it runs
# Settings ctx.params["key"]
#   event       text      Event = "person_fallen"
#   max_images  number    At most (images, 0 = all) = 0
#   blur_faces  bool      Blur faces OpenCV finds = true
#   seed        number    Seed = 1
# Runs on  Any worker. Return a dict to fill the "result" output.
# Packages opencv-python-headless, pyyaml (installed by the worker with pip when missing)
# EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
# ── end of EsaSim block header ────────────────────────────────────────

"""Real data: a public dataset turned into the catalog's classes, split without leakage, faces blurred.

Which dataset and how to read it is the event's `real_data` in the catalog: format (yolo: images with .txt labels and
class names from `names`, a data.yaml or a classes.txt; voc: Pascal VOC .xml files), class_map (dataset class ->
catalog class; classes not mapped are dropped), how to split (`groups`: a regex whose first group names the group a
frame belongs to, such as the subject, with `test_groups` and `val_groups`; or `own`: the train / val / test folders
the dataset has; or `random` for independent photos), and `scenario` (a regex on the path naming what is happening,
for the hard-negative confusion). Test frames are marked split = test: the Merge block puts them in test_real, which
no model trains on.

Before trusting a mapping, read class_ids_by_scenario.csv: how many labels of each dataset class id fall in each
scenario folder (in a fall dataset, the fall folders should hold the fall class). Heads are blurred (the top of each
upright person box and every head box) and faces OpenCV finds. Output: images/real/<event>/*, labels/real/<event>/*
(YOLO polygons), meta/real.jsonl, and the report.
"""
import csv
import hashlib
import json
import os
import random
import re
import xml.etree.ElementTree as ET

IMG = (".jpg", ".jpeg", ".png", ".bmp")


def run(ctx):
    p = ctx.params
    import cv2
    cat = None
    for f in ctx.inputs.get("catalog", []) or []:
        if f.name.endswith("catalog.json"):
            cat = f.read_json()
    if not cat:
        raise ValueError("Wire the Event catalog block's catalog output into Catalog.")
    ev_name = str(p.get("event") or "").strip()
    ev = next((e for e in cat["events"] if e["name"] == ev_name), None)
    if ev is None or not ev.get("real_data"):
        raise ValueError("Event: the name of a chosen event that has real_data in the catalog (%s)." % ", ".join(
            e["name"] for e in cat["events"] if e.get("real_data")))
    rd = ev["real_data"]
    fmt = str(rd.get("format") or "yolo").lower()
    cmap = rd.get("class_map") or {}
    cid = {c["name"]: c["id"] for c in cat["classes"]}
    files = ctx.inputs.get("files", []) or []
    rel = {f: (getattr(f, "rel", None) or f.name).replace("\\", "/") for f in files}
    imgs = [f for f in files if f.name.lower().endswith(IMG)]
    by_stem = {}
    for f in files:
        by_stem.setdefault(os.path.splitext(rel[f])[0].lower(), []).append(f)
    names = list(rd.get("names") or [])
    if fmt == "yolo" and not names:
        for f in files:
            if f.name in ("classes.txt", "obj.names"):
                names = [x.strip() for x in f.read_text().splitlines() if x.strip()]
            elif f.name.endswith((".yaml", ".yml")) and "names" in f.read_text():
                import yaml
                y = yaml.safe_load(f.read_text())
                nm = y.get("names")
                names = [nm[k] for k in sorted(nm)] if isinstance(nm, dict) else list(nm or [])
    if fmt == "yolo" and not names:
        raise ValueError("%s: the YOLO class names are not in the download; give them as real_data.names in the catalog." % rd.get("name"))
    rng = random.Random(int(p.get("seed") or 1))
    gre = re.compile(rd["groups"]["regex"]) if isinstance(rd.get("groups"), dict) and rd["groups"].get("regex") else None
    sre = re.compile(rd["scenario"]) if rd.get("scenario") else None
    test_g = {str(x) for x in ((rd.get("groups") or {}).get("test") or [])} if isinstance(rd.get("groups"), dict) else set()
    val_g = {str(x) for x in ((rd.get("groups") or {}).get("val") or [])} if isinstance(rd.get("groups"), dict) else set()
    split_mode = "groups" if gre else str(rd.get("split") or "random")
    maxn = int(p.get("max_images") or 0)
    if maxn and len(imgs) > maxn:
        imgs = sorted(imgs, key=lambda f: hashlib.sha1(rel[f].encode()).hexdigest())[:maxn]
    face = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
    meta, ids_by_scen, kept, skipped = [], {}, 0, {"no labels file": 0, "unreadable": 0}
    for f in imgs:
        r_ = rel[f]
        stem = os.path.splitext(r_)[0].lower()
        im = cv2.imread(f.path)
        if im is None:
            skipped["unreadable"] += 1
            continue
        h, w = im.shape[:2]
        boxes = []                                       # (dataset class name, x0, y0, x1, y1) in pixels
        if fmt == "yolo":
            lab = next((x for x in by_stem.get(stem, []) if x.name.endswith(".txt")), None)
            if lab is None:
                alt = stem.replace("/images/", "/labels/")
                lab = next((x for x in by_stem.get(alt, []) if x.name.endswith(".txt")), None)
            if lab is None:
                skipped["no labels file"] += 1
                continue
            for ln in lab.read_text().splitlines():
                q = ln.split()
                if len(q) < 5:
                    continue
                k = int(float(q[0]))
                cx, cy, bw, bh = [float(v) for v in q[1:5]]
                nm = names[k] if k < len(names) else str(k)
                boxes.append((nm, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
        else:
            lab = next((x for x in by_stem.get(stem, []) if x.name.endswith(".xml")), None)
            if lab is None:
                base = os.path.basename(stem)
                lab = next((x for k_, lst in by_stem.items() if k_.endswith("/" + base) for x in lst if x.name.endswith(".xml")), None)
            if lab is None:
                skipped["no labels file"] += 1
                continue
            root = ET.fromstring(lab.read_text())
            for o in root.iter("object"):
                bb = o.find("bndbox")
                boxes.append((o.findtext("name", "").strip(), float(bb.findtext("xmin")), float(bb.findtext("ymin")), float(bb.findtext("xmax")), float(bb.findtext("ymax"))))
        scen = ""
        if sre:
            m_ = sre.search(r_)
            scen = m_.group(1) if m_ else ""
        else:
            scen = os.path.basename(os.path.dirname(r_))
        for b in boxes:
            k_ = (scen, b[0])
            ids_by_scen[k_] = ids_by_scen.get(k_, 0) + 1
        # split
        if split_mode == "groups":
            m_ = gre.search(r_)
            g = m_.group(1).lstrip("0") if m_ else ""
            sp = "test" if g in test_g else "val" if g in val_g else "train"
            clip = "%s:%s" % (g, scen)
        elif split_mode == "own":
            low = r_.lower()
            sp = "test" if "/test" in low else "val" if "/val" in low or "/valid" in low else "train"
            clip = stem
        else:
            u = int(hashlib.sha1(r_.encode()).hexdigest()[:6], 16) / 0xFFFFFF
            sp = "test" if u < float(rd.get("test_share", 0.2)) else "val" if u < float(rd.get("test_share", 0.2)) + float(rd.get("val_share", 0.1)) else "train"
            clip = stem
        lines, counts = [], {}
        for (nm, x0, y0, x1, y1) in boxes:
            tgt = cmap.get(nm)
            if tgt is None or tgt not in cid:
                continue
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            lines.append("%d %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f" % (cid[tgt], x0 / w, y0 / h, x1 / w, y0 / h, x1 / w, y1 / h, x0 / w, y1 / h))
            counts[tgt] = counts.get(tgt, 0) + 1
            if (y1 - y0) > 1.3 * (x1 - x0) or "head" in tgt or "hat" in nm.lower():
                hy = int(y0 + (y1 - y0) * (1.0 if ("head" in tgt or "hat" in nm.lower() or nm.lower() == "person" and "head" in tgt) else 0.2))
                roi = im[int(y0):hy, int(x0):int(x1)]
                if roi.size:
                    im[int(y0):hy, int(x0):int(x1)] = cv2.GaussianBlur(roi, (0, 0), max(3, (x1 - x0) / 6))
        if p.get("blur_faces", True):
            for (fx, fy, fw, fh) in face.detectMultiScale(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), 1.1, 4, minSize=(12, 12)):
                im[fy:fy + fh, fx:fx + fw] = cv2.GaussianBlur(im[fy:fy + fh, fx:fx + fw], (0, 0), max(3, fw / 4))
        name = re.sub(r"[^A-Za-z0-9_-]+", "_", os.path.splitext(r_)[0])[-120:]
        out_rel = "images/real/%s/%s.jpg" % (ev_name, name)
        cv2.imwrite(ctx.output("frames", out_rel), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
        with open(ctx.output("frames", "labels/real/%s/%s.txt" % (ev_name, name)), "w") as fh:
            fh.write("".join(x + "\n" for x in lines))
        neg_scen = any(s_.lower() in scen.lower() for s_ in (rd.get("hard_negative_scenarios") or []))
        meta.append(json.dumps({"file": out_rel, "source": "real", "event": ev_name, "sample": "hard_negative" if neg_scen else ("positive" if any(
            cmap.get(b[0]) in {c["name"] for c in ev.get("classes") or []} for b in boxes) else "other"), "scenario": scen, "clip": clip,
            "split": sp, "camera": "real", "environment": rd.get("environment", "real"), "time": "", "night_ir": False, "glare": False,
            "weather": "clear", "crowd": len(boxes) >= 5, "labels": "real (%s)" % rd.get("name"), "classes": counts, "catalog": cat.get("version"),
            "license": rd.get("license", "")}))
        kept += 1
    ctx.write_text("frames", "meta/real.jsonl", "\n".join(meta) + ("\n" if meta else ""))
    with open(ctx.output("report", "class_ids_by_scenario.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["scenario", "dataset_class", "labels", "maps_to"])
        for (s_, nm), n in sorted(ids_by_scen.items()):
            wr.writerow([s_, nm, n, cmap.get(nm, "(dropped)")])
    sp_counts = {}
    for line in meta:
        r = json.loads(line)
        sp_counts[r["split"]] = sp_counts.get(r["split"], 0) + 1
    rep = {"dataset": rd.get("name"), "license": rd.get("license"), "event": ev_name, "images": kept, "skipped": skipped, "splits": sp_counts}
    ctx.write_json("report", "real_data.json", rep)
    ctx.log("%s (%s): %d images for %s, %s; skipped %s." % (rd.get("name"), rd.get("license"), kept, ev_name, sp_counts, skipped))
    return rep
