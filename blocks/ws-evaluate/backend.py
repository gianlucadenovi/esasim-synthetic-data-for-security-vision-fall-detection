# ── EsaSim block ──────────────────────────────────────────────────────
# Evaluate (ws-evaluate) · version 1 · worker block, Python: def run(ctx)
# Scores every event × variant (recall, precision, mAP, false alarms per camera per day, hard negatives, conditions, cost), the rules, and recommends the cheapest source mix
# Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
# Saved: 2026-12-04
#
# Inputs   ctx.inputs["id"] is a list of files: .path .name .size .read_text() .read_json()
#   dataset     Files                     Dataset · several
#   models      Files (pt, json)          Models and cards · several
# Outputs  ctx.output("id", "name.ext") is the path to write; ctx.write_json / ctx.write_text
#   tables      Table (csv)               Tables · summary, false_alarms, by_condition, hard_negatives, errors, rules, cost
#   report      Text (md, json)           Recommendation
#   errors_fixed Files (jpg)               Errors fixed (vs A)
#   errors_left Files (jpg)               Errors left
#   telemetry   Live telemetry            ctx.telemetry("channel", data) while it runs
# Settings ctx.params["key"]
#   persistence number    Persistence (frames before an alarm) = 2
#   fps         number    Frames per second = 2
#   iou         number    IoU for a match = 0.5
#   imgsz       number    Image size = 640
#   max_frames  number    At most (test frames) = 4000
#   gallery_max number    Error images per variant and kind = 12
# Runs on  Any worker, NVIDIA GPU. Return a dict to fill the "result" output.
# Packages torch, ultralytics>=8.4.0, opencv-python-headless, numpy (installed by the worker with pip when missing)
# EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
# ── end of EsaSim block header ────────────────────────────────────────

"""Evaluate: every event and every training variant, on real footage where the event has it, and what each data
source costs; the rules on their long synthetic clips; and the cheapest source mix that meets each event's target.

Test set: an event with real test frames (test_real) is scored on them; one without is scored on the synthetic test
split, and every row says which (column test_set). For each detector event and variant, on the event's alarm classes:
recall, precision, mAP50 and mAP50-95; the operating point (the confidence at which recall reaches the event's target
with the fewest false alarms, or the best recall if no confidence reaches it); false alarms per camera per day (an
alarm with no labelled instance under it; consecutive alarm frames of one camera count once, after Persistence
frames; per 86,400 s at 2 frames a second); the share of each hard negative's frames that raise the alarm; recall by
condition (day, night/IR, glare, haze, rain on the lens, crowd; a condition the real test set lacks is scored on the
synthetic test split, marked); the cost of the synthetic data (GPU-minutes per 1,000 frames per source, times the
frames the variant used); galleries of the errors each variant fixed against A (real only) and those still left.
Rules: the best box model on the rule clips, through the same rules engine as the Live test, against the truth the
simulator recorded. Output: tables for the views, recommendation.md and results.json (for the README).
"""
import csv
import json
import math
import os
import re
import time

# ───────────────────────────────────────── rules: computed from the detector's output, never trained ──────────────
# (the same code in the Evaluate block and the Live test block)
def project_zone(poly, cam, W, H, fovy=46.0):
    """A floor polygon (x, y in metres) seen by a catalog camera ({pos, look}), in pixels; None if behind it."""
    import math
    import numpy as np
    pos, look = np.array(cam["pos"], float), np.array(cam["look"], float)
    f = look - pos
    f /= np.linalg.norm(f)
    right = np.cross(f, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, f)
    foc = 0.5 * H / math.tan(math.radians(fovy) / 2)
    out = []
    for (x, y) in poly:
        v = np.array([x, y, 0.0]) - pos
        z = v @ f
        if z <= 0.1:
            z = 0.1
        out.append((W / 2 + foc * (v @ right) / z, H / 2 - foc * (v @ up) / z))
    return out


def inside(pt, poly):
    x, y = pt
    c = False
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1:
            c = not c
    return c


class Tracks:
    """A small IoU tracker per class: ids, how long each has been seen, where it was."""

    def __init__(self):
        self.t = {}
        self.next = 1

    def update(self, dets, now):
        out = []
        used = set()
        for (cls, box, score) in dets:
            best, bi = 0.3, None
            for tid, tr in self.t.items():
                if tr["cls"] != cls or tid in used:
                    continue
                a, b = tr["box"], box
                ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
                iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
                u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
                o = ix * iy / u if u > 0 else 0
                if o > best:
                    best, bi = o, tid
            if bi is None:
                bi = self.next
                self.next += 1
                self.t[bi] = {"cls": cls, "first": now, "hist": []}
            tr = self.t[bi]
            tr.update({"box": box, "last": now, "score": score})
            tr["hist"].append((now, (box[0] + box[2]) / 2, (box[1] + box[3]) / 2))
            tr["hist"] = [h for h in tr["hist"] if now - h[0] <= 120]
            used.add(bi)
            out.append(bi)
        for tid in [k for k, v in self.t.items() if now - v["last"] > 3.0]:
            del self.t[tid]
        return out


class Rules:
    """The catalog's rule events on a stream of detections from one camera."""

    def __init__(self, rule_events, zones_px=None):
        self.rules = rule_events
        self.zones = zones_px or {}
        self.tracks = Tracks()
        self.state = {}

    def step(self, dets, now, W, H):
        import math
        ids = self.tracks.update(dets, now)
        T = self.tracks.t
        people = [T[i] for i in ids if T[i]["cls"] == "person"]
        alarms = {}
        for ev in self.rules:
            r = ev.get("rule") or {}
            ty, name = r.get("type"), ev["name"]
            fire = False
            objs = set(r.get("objects") or [])
            if ty in ("zone", "dwell"):
                poly = self.zones.get(r.get("zone")) or r.get("image_zone_px")
                if poly:
                    for i in ids:
                        tr = T[i]
                        if objs and tr["cls"] not in objs:
                            continue
                        foot = ((tr["box"][0] + tr["box"][2]) / 2, tr["box"][3])
                        key = (name, i)
                        if inside(foot, poly):
                            self.state.setdefault(key, now)
                            if now - self.state[key] >= float(r.get("seconds", 0)):
                                fire = True
                        else:
                            self.state.pop(key, None)
            elif ty == "unattended":
                for i in ids:
                    tr = T[i]
                    if tr["cls"] not in objs:
                        continue
                    h = tr["hist"]
                    still = [x for x in h if now - x[0] <= float(r.get("seconds", 20))]
                    moved = max((math.hypot(x[1] - still[-1][1], x[2] - still[-1][2]) for x in still), default=0)
                    if moved > float(r.get("still_px", 6)) * max(1.0, (tr["box"][3] - tr["box"][1]) / 40.0):
                        self.state.pop((name, i), None)
                        continue
                    cx, by = (tr["box"][0] + tr["box"][2]) / 2, tr["box"][3]
                    near = False
                    for pp in people:
                        ph = max(1.0, pp["box"][3] - pp["box"][1])
                        m_per_px = float(r.get("person_height_m", 1.7)) / ph
                        d = math.hypot((pp["box"][0] + pp["box"][2]) / 2 - cx, pp["box"][3] - by) * m_per_px
                        if d < float(r.get("owner_radius_m", 3.0)):
                            near = True
                    key = (name, i)
                    if near:
                        self.state.pop(key, None)
                    else:
                        self.state.setdefault(key, now)
                        if now - self.state[key] >= float(r.get("seconds", 20)) and now - tr["first"] >= float(r.get("seconds", 20)):
                            fire = True
            elif ty == "proximity":
                bs = [T[i] for i in ids if T[i]["cls"] == r.get("b")]
                for b in bs:
                    h = b["hist"]
                    moving = True
                    if r.get("b_moving") and len(h) >= 2:
                        dt = max(1e-3, h[-1][0] - h[max(0, len(h) - 3)][0])
                        sp = math.hypot(h[-1][1] - h[max(0, len(h) - 3)][1], h[-1][2] - h[max(0, len(h) - 3)][2]) / dt
                        moving = sp > 0.08 * (b["box"][2] - b["box"][0])
                    elif r.get("b_moving"):
                        moving = False
                    if not moving:
                        continue
                    for pp in people:
                        ph = max(1.0, pp["box"][3] - pp["box"][1])
                        m_per_px = float(r.get("person_height_m", 1.7)) / ph
                        gap_x = max(0.0, max(b["box"][0], pp["box"][0]) - min(b["box"][2], pp["box"][2]))
                        gap_y = abs(pp["box"][3] - b["box"][3])
                        if math.hypot(gap_x, gap_y) * m_per_px < float(r.get("distance_m", 2.0)):
                            fire = True
            elif ty == "count":
                fire = sum(1 for i in ids if not objs or T[i]["cls"] in objs) >= int(r.get("at_least", 5))
            alarms[name] = fire
        return alarms


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def read_gt(path, W, H, wanted):
    out = []
    if not path or not os.path.exists(path):
        return out
    for ln in open(path).read().splitlines():
        q = ln.split()
        if not q or int(q[0]) not in wanted:
            continue
        v = [float(x) for x in q[1:]]
        if len(v) == 4:
            cx, cy, w, h = v
            out.append((int(q[0]), [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]))
        else:
            xs, ys = v[0::2], v[1::2]
            out.append((int(q[0]), [min(xs) * W, min(ys) * H, max(xs) * W, max(ys) * H]))
    return out


def match(preds, gts, th, iou_thr=0.5):
    """(true positives, false positives, missed) for one frame at confidence th, class by class."""
    tp = fp = 0
    used = set()
    for (c, b, s) in sorted([p for p in preds if p[2] >= th], key=lambda x: -x[2]):
        best, bi = iou_thr, None
        for i, (gc, gb) in enumerate(gts):
            if gc == c and i not in used:
                o = box_iou(b, gb)
                if o >= best:
                    best, bi = o, i
        if bi is None:
            fp += 1
        else:
            tp += 1
            used.add(bi)
    return tp, fp, len(gts) - len(used)


def average_precision(frames, cls, iou_thr):
    scores, n_gt = [], 0
    for (preds, gts) in frames:
        g = [x for x in gts if x[0] == cls]
        n_gt += len(g)
        used = set()
        for (c, b, s) in sorted([p for p in preds if p[0] == cls], key=lambda x: -x[2]):
            best, bi = iou_thr, None
            for i, (gc, gb) in enumerate(g):
                if i not in used:
                    o = box_iou(b, gb)
                    if o >= best:
                        best, bi = o, i
            scores.append((s, bi is not None))
            if bi is not None:
                used.add(bi)
    if n_gt == 0:
        return None
    scores.sort(key=lambda x: -x[0])
    tp = fp = 0
    prec, rec = [], []
    for s, ok in scores:
        tp += ok
        fp += not ok
        prec.append(tp / (tp + fp))
        rec.append(tp / n_gt)
    ap = 0.0
    for r0 in [i / 100 for i in range(101)]:
        ap += max([p for p, r in zip(prec, rec) if r >= r0], default=0.0)
    return ap / 101


def episodes(seq, k):
    """Runs of at least k consecutive alarm frames: one false alarm each."""
    n = run = 0
    for a in seq:
        run = run + 1 if a else 0
        if run == k:
            n += 1
    return n


def run(ctx):
    t0 = time.time()
    p = ctx.params
    import numpy as np
    import cv2
    k_persist = max(1, int(p.get("persistence") or 2))
    fps = float(p.get("fps") or 2.0)
    iou_thr = float(p.get("iou") or 0.5)
    files = ctx.inputs.get("dataset", []) or []
    by_rel, man, cat, costs = {}, None, None, {}
    for f in files:
        rel = (getattr(f, "rel", None) or f.name).replace("\\", "/")
        for root in ("images/", "labels/", "kpts/"):
            if root in rel:
                by_rel[rel[rel.index(root):]] = f
                break
        if f.name == "manifest.csv":
            man = list(csv.DictReader(open(f.path, newline="", encoding="utf-8")))
        elif f.name == "catalog.json":
            cat = f.read_json()
        elif f.name == "costs.json":
            costs = f.read_json()
    if man is None or cat is None:
        raise ValueError("Wire the dataset of the Merge and split block.")
    cards = []
    pts = {}
    for f in ctx.inputs.get("models", []) or []:
        if f.name.endswith(".json"):
            try:
                c = f.read_json()
                if c.get("format", "").startswith("esasim.vision-factory.model"):
                    cards.append(c)
            except Exception:
                pass
        elif f.name.endswith(".pt"):
            pts[f.name] = f.path
    cards = [c for c in cards if c["model"] in pts]
    if not cards:
        raise ValueError("No models: wire the Fine-tune blocks' models (or a Project assets block with assets/models/*).")
    if any(c.get("catalog") != cat.get("version") for c in cards):
        ctx.log("Note: some models were trained on another catalog version (%s) than the dataset's (%s)." % (
            ", ".join(sorted({c.get("catalog") for c in cards})), cat.get("version")))
    from ultralytics import YOLO
    import torch
    dev = 0 if torch.cuda.is_available() else "cpu"
    cls_by_id = {c["id"]: c for c in cat["classes"]}
    variants = sorted({c["variant_tag"] for c in cards})
    tag_name = {c["variant_tag"]: c["variant"] for c in cards}
    # the test frames each event is scored on
    test_rows = {}
    for ev in cat["events"]:
        if ev["kind"] != "detector":
            continue
        real = [r for r in man if r["split"] == "test_real" and r["event"] == ev["name"]]
        syn = [r for r in man if r["split"] == "test_synthetic" and r["event"] == ev["name"]]
        test_rows[ev["name"]] = ("real", real, syn) if real else ("synthetic (no real test data)", syn, syn)
    need = {}
    for ev_name, (kind, rows, syn) in test_rows.items():
        for r in rows + syn:
            need[r["file"]] = r
    max_frames = int(p.get("max_frames") or 4000)
    # predictions: every model on every frame it may be scored on
    preds = {}
    for c in cards:
        model = YOLO(pts[c["model"]])
        to_cat = {cl["id"]: cl["catalog_id"] for cl in c["classes"]}
        files_ = [r["file"] for r in need.values() if r["file"] in by_rel][:max_frames]
        for i in range(0, len(files_), 32):
            chunk = files_[i:i + 32]
            res = model.predict([by_rel[x].path for x in chunk], conf=0.01, iou=0.6, verbose=False, device=dev, imgsz=int(p.get("imgsz") or 640))
            for x, r in zip(chunk, res):
                lst = preds.setdefault((c["variant_tag"], x), [])
                for b, s, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                    lst.append((to_cat[int(k)], b, float(s)))
            ctx.progress(int(40 * (cards.index(c) + i / max(1, len(files_))) / len(cards)), "%s: %d frames" % (c["model"], i + len(chunk)))
        del model
    sizes = {}

    def frame(x):
        if x not in sizes:
            im = cv2.imread(by_rel[x].path)
            sizes[x] = (im.shape[1], im.shape[0]) if im is not None else (1, 1)
        return sizes[x]

    def gt_of(x, wanted):
        W, H = frame(x)
        lab = "labels/" + x[len("images/"):].rsplit(".", 1)[0] + ".txt"
        return read_gt(by_rel[lab].path if lab in by_rel else None, W, H, wanted)

    def cond_of(r):
        out = []
        if r["time"] == "day" and r["night_ir"] != "True":
            out.append("day")
        if r["night_ir"] == "True":
            out.append("night_ir")
        if r["glare"] == "True":
            out.append("glare")
        if r["weather"] in ("haze", "rain_on_lens"):
            out.append(r["weather"])
        if r["crowd"] == "True":
            out.append("crowd")
        return out

    summary, fa_chart, cond_rows, hn_rows, err_rows = [], [], [], [], []
    results = {}
    for ev in cat["events"]:
        if ev["kind"] != "detector":
            continue
        kind, rows, syn = test_rows[ev["name"]]
        rows = [r for r in rows if r["file"] in by_rel]
        if not rows:
            ctx.log("%s: no test frames: not scored." % ev["name"])
            continue
        alarm = {c["id"] for c in cat["classes"] if c["event"] == ev["name"] and c.get("alarm", True)}
        all_ev = {c["id"] for c in cat["classes"] if c["event"] == ev["name"]}
        target = float((ev.get("target") or {}).get("at_least", 0.9))
        seqs = {}
        for r in rows:
            seqs.setdefault((r["clip"], r["camera"]), []).append(r)
        for v in seqs.values():
            v.sort(key=lambda r: float(r["t"] or 0))
        secs = len(rows) / fps
        results[ev["name"]] = {"test_set": kind, "frames": len(rows), "variants": {}}
        for vt in variants:
            frames = [([x for x in preds.get((vt, r["file"]), []) if x[0] in all_ev], gt_of(r["file"], all_ev)) for r in rows]
            if not any(preds.get((vt, r["file"])) is not None for r in rows):
                continue
            aps50 = [average_precision(frames, c, 0.5) for c in alarm]
            aps = [np.mean([average_precision(frames, c, t) or 0 for t in np.arange(0.5, 0.96, 0.05)]) for c in alarm if average_precision(frames, c, 0.5) is not None]
            best = None
            sweep = []
            for th in np.arange(0.05, 0.96, 0.025):
                tp = fp_n = miss = 0
                fa_frames = 0
                alarms_by_frame = {}
                for r, (pr, g) in zip(rows, frames):
                    pa = [x for x in pr if x[0] in alarm]
                    ga = [x for x in g if x[0] in alarm]
                    a, b, c_ = match(pa, ga, th, iou_thr)
                    tp, fp_n, miss = tp + a, fp_n + b, miss + c_
                    alarms_by_frame[r["file"]] = b > 0
                    fa_frames += b > 0
                n_gt = tp + miss
                rec = tp / n_gt if n_gt else float("nan")
                prec = tp / (tp + fp_n) if tp + fp_n else float("nan")
                eps = sum(episodes([alarms_by_frame[r["file"]] for r in s], k_persist) for s in seqs.values())
                fa_day = eps / secs * 86400 if secs else float("nan")
                sweep.append({"th": round(float(th), 3), "recall": rec, "precision": prec, "fa_day": fa_day, "fa_frame_rate": fa_frames / len(rows),
                              "alarms": alarms_by_frame})
            ok = [s for s in sweep if s["recall"] == s["recall"] and s["recall"] >= target]
            if ok:
                best = min(ok, key=lambda s: (s["fa_day"], -s["recall"]))
                met = True
            else:
                best = max(sweep, key=lambda s: (s["recall"] if s["recall"] == s["recall"] else -1, -s["fa_day"]))
                met = False
            th = best["th"]
            # recall by condition (and from the synthetic split when the real set lacks the condition)
            conds = {}
            for src_kind, rr in ((kind, rows), ("synthetic", [r for r in syn if r["file"] in by_rel])):
                for r in rr:
                    pr = [x for x in preds.get((vt, r["file"]), []) if x[0] in alarm]
                    g = [x for x in gt_of(r["file"], alarm)]
                    if not g:
                        continue
                    a, b, c_ = match(pr, g, th, iou_thr)
                    for cn in cond_of(r):
                        d = conds.setdefault((cn, src_kind), [0, 0])
                        d[0] += a
                        d[1] += a + c_
            for cn in ("day", "night_ir", "glare", "haze", "rain_on_lens", "crowd"):
                tk = (cn, kind) if conds.get((cn, kind), [0, 0])[1] >= 10 else (cn, "synthetic")
                tp_, n_ = conds.get(tk, [0, 0])
                cond_rows.append({"event": ev["name"], "variant": vt, "condition": cn, "recall": round(tp_ / n_, 3) if n_ else "",
                                  "instances": n_, "scored_on": tk[1] if n_ else "none"})
            # hard negatives: the share of each look-alike's frames that raise the alarm
            for r_set_kind, rr in ((kind, rows),):
                groups = {}
                for r in rr:
                    if r["sample"] != "hard_negative":
                        continue
                    groups.setdefault(r["scenario"] or "(look-alike)", []).append(r)
                for sc, rs in groups.items():
                    n_al = sum(1 for r in rs if best["alarms"].get(r["file"]))
                    hn_rows.append({"event": ev["name"], "variant": vt, "hard_negative": sc, "frames": len(rs), "alarm_share": round(n_al / len(rs), 3), "test_set": r_set_kind})
            cost = 0.0
            card = next((c for c in cards if c["variant_tag"] == vt and c["task"] == ev.get("task", "box")), None)
            used = (card or {}).get("frames", {}).get("train", {})
            per_k = {"render": (costs.get("render") or {}).get("compute_minutes_per_1000_frames"),
                     "text_to_video": (costs.get("t2v") or {}).get("compute_minutes_per_1000_frames")}
            for src, n in used.items():
                if per_k.get(src):
                    cost += float(per_k[src]) * n / 1000
            row = {"event": ev["name"], "variant": vt, "test_set": kind, "frames": len(rows), "recall": round(best["recall"], 3),
                   "precision": round(best["precision"], 3) if best["precision"] == best["precision"] else "", "mAP50": round(float(np.mean([a for a in aps50 if a is not None])), 3) if any(a is not None for a in aps50) else "",
                   "mAP50_95": round(float(np.mean(aps)), 3) if aps else "", "threshold": th, "false_alarms_per_camera_day": round(best["fa_day"], 1),
                   "false_alarm_frame_rate": round(best["fa_frame_rate"], 4), "target_recall": target, "target_met": "yes" if met else "no",
                   "synthetic_gpu_minutes": round(cost, 1)}
            summary.append(row)
            fa_chart.append({"event": ev["name"], "variant": vt, "false_alarms_per_camera_day": row["false_alarms_per_camera_day"]})
            results[ev["name"]]["variants"][vt] = row
            results[ev["name"]]["variants"][vt]["_alarms"] = best["alarms"]
            results[ev["name"]]["variants"][vt]["_th"] = th
        # errors fixed and errors left, against A
        V_ = results[ev["name"]]["variants"]
        base = next((k for k in V_ if k.startswith("A")), None)
        if base:
            for vt, row in V_.items():
                if vt == base:
                    continue
                n_fixed = n_left = 0
                for r in rows:
                    g = gt_of(r["file"], alarm)

                    def wrong(v):
                        pr = [x for x in preds.get((v, r["file"]), []) if x[0] in alarm]
                        a, b, c_ = match(pr, g, V_[v]["_th"], iou_thr)
                        return b > 0 or c_ > 0
                    wa, wv = wrong(base), wrong(vt)
                    kind_e = "fixed" if wa and not wv else "left" if wv else None
                    if not kind_e:
                        continue
                    if kind_e == "fixed":
                        n_fixed += 1
                    else:
                        n_left += 1
                    if (n_fixed if kind_e == "fixed" else n_left) <= int(p.get("gallery_max") or 12):
                        im = cv2.imread(by_rel[r["file"]].path)
                        for (c, b) in g:
                            cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (80, 200, 80), 2)
                        for (c, b, s) in [x for x in preds.get((vt, r["file"]), []) if x[0] in alarm and x[2] >= V_[vt]["_th"]]:
                            cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (60, 60, 240), 2)
                            cv2.putText(im, "%s %.2f" % (cls_by_id[c]["name"], s), (int(b[0]), max(12, int(b[1]) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 240), 1)
                        cv2.putText(im, "%s vs %s: %s  (green: truth, red: %s)" % (vt, base, kind_e, vt), (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                        cv2.imwrite(ctx.output("errors_%s" % kind_e, "%s__%s__%s" % (ev["name"], vt, os.path.basename(r["file"]))), im)
                err_rows.append({"event": ev["name"], "variant": vt, "against": base, "errors_fixed": n_fixed, "errors_left": n_left})
        for v in V_.values():
            v.pop("_alarms", None)
            v.pop("_th", None)
    # the rules, on their clips
    rule_rows = []
    rule_events = [e for e in cat["events"] if e["kind"] == "rule"]
    if rule_events:
        box_cards = [c for c in cards if c["task"] == "box"]
        pick = None
        for pref in ("D", "B", "C", "A", "E"):
            pick = next((c for c in box_cards if c["variant_tag"].startswith(pref)), None)
            if pick:
                break
        rows = [r for r in man if r["split"] == "rules" and r["file"] in by_rel]
        if pick and rows:
            model = YOLO(pts[pick["model"]])
            to_name = {cl["id"]: cl["name"] for cl in pick["classes"]}
            seqs = {}
            for r in rows:
                seqs.setdefault((r["clip"], r["camera"]), []).append(r)
            stats = {e["name"]: {"pos_clips": 0, "pos_hit": 0, "neg_seconds": 0.0, "fa": 0} for e in rule_events}
            for (clip, cam), rs in seqs.items():
                rs.sort(key=lambda r: float(r["t"] or 0))
                env = rs[0]["environment"]
                E = cat["environments"].get(env, {})
                camd = next((c for c in E.get("cameras") or [] if c["name"] == cam), None)
                W, H = frame(rs[0]["file"])
                zpx = {zn: project_zone(poly, camd, W, H) for zn, poly in (E.get("zones") or {}).items()} if camd else {}
                eng = Rules(rule_events, zpx)
                fired = {e["name"]: [] for e in rule_events}
                truth = {e["name"]: [] for e in rule_events}
                for r in rs:
                    res = model.predict(by_rel[r["file"]].path, conf=0.35, verbose=False, device=dev)[0]
                    dets = [(to_name[int(k)], b, float(s)) for b, s, k in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist())]
                    al = eng.step(dets, float(r["t"] or 0), W, H)
                    tr = json.loads(r.get("rule_truth") or "{}")
                    for e in rule_events:
                        fired[e["name"]].append(bool(al.get(e["name"])))
                        truth[e["name"]].append(bool(tr.get(e["name"])))
                for e in rule_events:
                    st = stats[e["name"]]
                    if any(truth[e["name"]]):
                        st["pos_clips"] += 1
                        if any(f and (t or any(truth[e["name"]][max(0, i - 4):i + 5])) for i, (f, t) in enumerate(zip(fired[e["name"]], truth[e["name"]]))):
                            st["pos_hit"] += 1
                    neg = [f for f, t in zip(fired[e["name"]], truth[e["name"]]) if not t]
                    st["neg_seconds"] += len(neg) / fps
                    st["fa"] += episodes(neg, k_persist)
            for e in rule_events:
                st = stats[e["name"]]
                rule_rows.append({"rule": e["name"], "type": e["rule"]["type"], "model": pick["model"], "positive_clips": st["pos_clips"],
                                  "recall": round(st["pos_hit"] / st["pos_clips"], 3) if st["pos_clips"] else "",
                                  "false_alarms_per_camera_day": round(st["fa"] / st["neg_seconds"] * 86400, 1) if st["neg_seconds"] else "",
                                  "test_set": "synthetic rule clips", "target_recall": (e.get("target") or {}).get("at_least", "")})
    # recommendation: the cheapest variant that meets the target, and whether synthetic data helped
    rec_lines = ["# Recommendation", "", "Catalog %s. False alarms per camera per day at the operating point (recall ≥ target, fewest alarms), persistence %d frames." % (
        cat.get("version"), k_persist), ""]
    for ev_name, R in results.items():
        V_ = R["variants"]
        if not V_:
            continue
        ok = [v for v in V_.values() if v["target_met"] == "yes"]
        A = next((v for k, v in V_.items() if k.startswith("A")), None)
        line = "**%s** (test set: %s, %d frames): " % (ev_name, R["test_set"], R["frames"])
        if ok:
            ch = min(ok, key=lambda v: (v["synthetic_gpu_minutes"], v["false_alarms_per_camera_day"]))
            line += "use **%s** — recall %.2f, %.1f false alarms per camera per day, %.0f GPU-minutes of synthetic data." % (
                tag_name.get(ch["variant"], ch["variant"]), ch["recall"], ch["false_alarms_per_camera_day"], ch["synthetic_gpu_minutes"])
        else:
            bb = max(V_.values(), key=lambda v: v["recall"])
            line += "no variant reaches recall %.2f; the best is %s with %.2f." % (bb["target_recall"], tag_name.get(bb["variant"], bb["variant"]), bb["recall"])
        if A:
            better = [v for k, v in V_.items() if k[0] in "BCD" and (v["recall"] > A["recall"] + 0.02 or v["false_alarms_per_camera_day"] < 0.8 * A["false_alarms_per_camera_day"])]
            line += " Synthetic data %s against real only (A: recall %.2f, %.1f false alarms/day)." % (
                "helps" if better else "does **not** help", A["recall"], A["false_alarms_per_camera_day"])
        if not R["test_set"].startswith("real"):
            line += " *Scored on synthetic test frames only: this says the pipeline works, not how it does on real cameras.*"
        rec_lines += [line, ""]
    for rr in rule_rows:
        rec_lines.append("Rule **%s** (%s) on synthetic rule clips with %s: recall %s, %s false alarms per camera per day." % (
            rr["rule"], rr["type"], rr["model"], rr["recall"], rr["false_alarms_per_camera_day"]))
    cost_rows = []
    for src, k_ in (("render", "render"), ("text_to_video", "t2v"), ("real", "real")):
        c = costs.get(k_) or {}
        if c:
            cost_rows.append({"source": src, "frames": c.get("frames", ""), "gpu_minutes_per_1000_frames": c.get("compute_minutes_per_1000_frames", ""),
                              "labels": c.get("labels", ""), "device": c.get("compute_device", c.get("teacher", ""))})
    for name, rows_, cols in (("summary.csv", summary, None), ("false_alarms.csv", fa_chart, None), ("by_condition.csv", cond_rows, None),
                              ("hard_negatives.csv", hn_rows, None), ("errors.csv", err_rows, None), ("rules.csv", rule_rows, None), ("cost.csv", cost_rows, None)):
        with open(ctx.output("tables", name), "w", newline="") as fh:
            if rows_:
                w = csv.DictWriter(fh, fieldnames=list(rows_[0].keys()))
                w.writeheader()
                w.writerows(rows_)
            else:
                fh.write("note\nnothing to report\n")
    ctx.write_text("report", "recommendation.md", "\n".join(rec_lines) + "\n")
    ctx.write_json("report", "results.json", {"catalog": cat.get("version"), "results": results, "rules": rule_rows, "costs": cost_rows,
                                              "persistence": k_persist, "minutes": round((time.time() - t0) / 60, 1)})
    ctx.log("Scored %d events × %d variants and %d rules in %.0f s." % (len(results), len(variants), len(rule_rows), time.time() - t0))
    return {"events": len(results), "variants": len(variants), "rules": len(rule_rows)}
