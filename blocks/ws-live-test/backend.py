# ── EsaSim block ──────────────────────────────────────────────────────
# Live test (ws-live-test) · version 1 · worker block, Python: def run(ctx)
# The best box model plus the catalog's rules on a webcam, a video file or a stream: annotated live picture, alerts and an event log
# Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
# Saved: 2026-12-04
#
# Inputs   ctx.inputs["id"] is a list of files: .path .name .size .read_text() .read_json()
#   models      Files (pt, json)          Models and cards · several
#   catalog     Files (json, yaml)        Catalog
#   video       Files (mp4, mov, avi, mkv, webm) Video file · optional
# Outputs  ctx.output("id", "name.ext") is the path to write; ctx.write_json / ctx.write_text
#   log         Table (csv)               Event log
#   alerts      Files (jpg)               Alert frames
#   telemetry   Live telemetry            ctx.telemetry("channel", data) while it runs
# Settings ctx.params["key"]
#   feed        select    Feed = "Browser camera" of Browser camera | Video file | Stream URL
#   url         text      Stream URL or camera index = "0"
#   channel     text      Browser camera channel = "camera"
#   model       text      Model file = "D_box.pt"
#   confidence  number    Confidence (operating point) = 0.35
#   rules       text      Rules (empty = all) = ""
#   zones       textarea  Zones (image fractions) = "restricted: 0.55 0.55; 0.95 0.55; 0.95 0.98; 0.55 0.98\nloiter: 0.05 0.5; 0.45 0.5…
#   fps         number    Frames per second = 2
#   minutes     number    Stop after (minutes) = 10
# Runs on  Any worker, NVIDIA GPU. Return a dict to fill the "result" output.
# Packages torch, ultralytics>=8.4.0, opencv-python-headless, numpy (installed by the worker with pip when missing)
# EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
# ── end of EsaSim block header ────────────────────────────────────────

"""Live test: the best model and the catalog's rules on a live feed, with detections, rule alerts and an event log.

Feed: Browser camera (your webcam, through a Camera view wired to this flow: it sends frames on its channel, camera
by default), a Video file (wired in, e.g. from a dataset of your uploads), or a Stream URL (RTSP, HLS, MJPEG, or a
camera index on the worker). Frames are read at Frames per second (2 by default, as in the evaluation), the box model
runs at the operating point (Confidence), and the rules of the chosen rule events run on its detections, the same
engine the Evaluate block scored. Zones: a rule's image_zone (x, y between 0 and 1) from Zones, one line per zone
as name: x y; x y; ... (the whole picture when a rule's zone is not given). Live channels: live (the annotated
picture), alerts (each alert as it starts). Output: events.csv (time, kind, event, class or rule, score, box) and the
last frames with alerts.
"""
import base64
import csv
import json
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


def parse_zones(text, W, H):
    z = {}
    for line in str(text or "").splitlines():
        if ":" not in line:
            continue
        name, pts = line.split(":", 1)
        xy = [tuple(float(v) for v in p.split()) for p in pts.split(";") if len(p.split()) == 2]
        if len(xy) >= 3:
            z[name.strip()] = [(x * W, y * H) for x, y in xy]
    return z


def run(ctx):
    p = ctx.params
    import numpy as np
    import cv2
    import torch
    from ultralytics import YOLO
    cat = None
    for f in ctx.inputs.get("catalog", []) or []:
        if f.name.endswith("catalog.json"):
            cat = f.read_json()
    pts, cards = {}, {}
    for f in ctx.inputs.get("models", []) or []:
        if f.name.endswith(".pt"):
            pts[f.name] = f.path
        elif f.name.endswith(".json"):
            try:
                c = f.read_json()
                cards[c.get("model")] = c
            except Exception:
                pass
    want = str(p.get("model") or "D_box.pt")
    name = want if want in pts else next((n for n in pts if n.endswith("_box.pt")), None)
    if not name:
        raise ValueError("No box model: wire the models (Project assets: assets/models/*.pt and *.json).")
    card = cards.get(name) or {}
    model = YOLO(pts[name])
    names = {i: n for i, n in (model.names.items() if isinstance(model.names, dict) else enumerate(model.names))}
    alarm_names = {c["name"] for c in (cat or {}).get("classes", []) if c.get("alarm", True)}
    rule_events = [e for e in (cat or {}).get("events", []) if e.get("kind") == "rule"]
    only = [x.strip() for x in str(p.get("rules") or "").split(",") if x.strip()]
    if only:
        rule_events = [e for e in rule_events if e["name"] in only]
    conf = float(p.get("confidence") or 0.35)
    fps = float(p.get("fps") or 2.0)
    minutes = float(p.get("minutes") or 10)
    feed = str(p.get("feed") or "Browser camera")
    dev = 0 if torch.cuda.is_available() else "cpu"
    vids = [f.path for f in ctx.inputs.get("video", []) or [] if f.name.lower().endswith((".mp4", ".mov", ".avi", ".mkv", ".webm"))]
    cap = None
    if feed.startswith("Video"):
        if not vids:
            raise ValueError("Feed is Video file: wire a video (a Dataset block with your upload).")
        cap = cv2.VideoCapture(vids[0])
    elif feed.startswith("Stream"):
        url = str(p.get("url") or "0")
        cap = cv2.VideoCapture(int(url) if url.isdigit() else url)
    channel = str(p.get("channel") or "camera")
    ctx.log("Model %s (%s, catalog %s); rules: %s; feed: %s; %g fps for up to %g minutes." % (
        name, card.get("variant", "?"), card.get("catalog", "?"), ", ".join(e["name"] for e in rule_events) or "none", feed, fps, minutes))
    t_start = time.time()
    log, engine, zones_done = [], None, False
    open_alerts = {}
    last_t = -1e9
    n = 0
    vid_fps = cap.get(cv2.CAP_PROP_FPS) if cap is not None and feed.startswith("Video") else 0
    vt = 0.0
    while time.time() - t_start < minutes * 60:
        frame = None
        if cap is not None:
            if feed.startswith("Video") and vid_fps:
                cap.set(cv2.CAP_PROP_POS_MSEC, vt * 1000)
                vt += 1.0 / fps
            ok, frame = cap.read()
            if not ok:
                break
            now = vt if feed.startswith("Video") else time.time() - t_start
        else:
            msgs = ctx.messages(channel) or []
            if not msgs:
                time.sleep(0.05)
                continue
            m = msgs[-1]
            m = m.get("data", m) if isinstance(m, dict) else m
            img = (m or {}).get("image", "")
            if "," not in img:
                continue
            frame = cv2.imdecode(np.frombuffer(base64.b64decode(img.split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
            now = time.time() - t_start
            if now - last_t < 1.0 / fps:
                continue
        if frame is None:
            continue
        last_t = now
        H, W = frame.shape[:2]
        if engine is None:
            engine = Rules(rule_events, parse_zones(p.get("zones"), W, H))
            for e in rule_events:
                if (e.get("rule") or {}).get("zone") and e["rule"]["zone"] not in engine.zones:
                    e["rule"]["image_zone_px"] = [(0, 0), (W, 0), (W, H), (0, H)]
        r = model.predict(frame, conf=conf, verbose=False, device=dev)[0]
        dets = [(names[int(k)], b, float(s)) for b, s, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]
        alarms = engine.step(dets, now, W, H) if rule_events else {}
        im = frame.copy()
        for (cn, b, s) in dets:
            col = (60, 60, 240) if cn in alarm_names else (80, 200, 80)
            cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 2)
            cv2.putText(im, "%s %.2f" % (cn, s), (int(b[0]), max(12, int(b[1]) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
            if cn in alarm_names:
                key = ("detector", cn)
                if key not in open_alerts:
                    open_alerts[key] = now
                    log.append({"t": round(now, 1), "kind": "detector", "event": next((c["event"] for c in cat["classes"] if c["name"] == cn), ""), "what": cn,
                                "score": round(s, 3), "box": [round(v) for v in b]})
                    ctx.telemetry("alerts", log[-1])
        seen = {cn for cn, _, _ in dets}
        for key in [k for k in open_alerts if k[0] == "detector" and k[1] not in seen]:
            del open_alerts[key]
        for zn, poly in (engine.zones if engine else {}).items():
            cv2.polylines(im, [np.array(poly, np.int32)], True, (0, 160, 255), 2)
        y = 24
        for rn, on in alarms.items():
            key = ("rule", rn)
            if on and key not in open_alerts:
                open_alerts[key] = now
                log.append({"t": round(now, 1), "kind": "rule", "event": rn, "what": rn, "score": "", "box": ""})
                ctx.telemetry("alerts", log[-1])
            elif not on and key in open_alerts:
                del open_alerts[key]
            if on:
                cv2.putText(im, "ALERT: " + rn.replace("_", " "), (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
                y += 26
        ok, buf = cv2.imencode(".jpg", cv2.resize(im, (min(960, W), int(min(960, W) * H / W))), [cv2.IMWRITE_JPEG_QUALITY, 75])
        ctx.telemetry("live", {"image": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii"), "t": round(now, 1),
                               "detections": len(dets), "alerts": sum(1 for v in alarms.values() if v)})
        if any(alarms.values()) or any(cn in alarm_names for cn, _, _ in dets):
            cv2.imwrite(ctx.output("alerts", "alert_%05d.jpg" % (len(log))), im)
        n += 1
        if n % 20 == 0:
            ctx.progress(min(99, int(100 * (time.time() - t_start) / (minutes * 60))), "%d frames, %d alerts" % (n, len(log)))
    with open(ctx.output("log", "events.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["t", "kind", "event", "what", "score", "box"])
        w.writeheader()
        w.writerows(log)
    return {"frames": n, "alerts": len(log)}
