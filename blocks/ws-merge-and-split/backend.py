# ── EsaSim block ──────────────────────────────────────────────────────
# Merge and split (ws-merge-and-split) · version 1 · worker block, Python: def run(ctx)
# One dataset from rendered, text-to-video and real frames: curation flags applied, split by clip (never by frame), before/after report
# Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
# Saved: 2026-12-04
#
# Inputs   ctx.inputs["id"] is a list of files: .path .name .size .read_text() .read_json()
#   render      Files                     Render · several · optional
#   t2v         Files                     Text to video · several · optional
#   real        Files                     Real · several · optional
#   flags       Table (csv)               Flags · several · optional
#   catalog     Files (json, yaml)        Catalog
# Outputs  ctx.output("id", "name.ext") is the path to write; ctx.write_json / ctx.write_text
#   dataset     Files (jpg, txt, csv, json) Dataset
#   report      Table (csv, md)           Report
#   telemetry   Live telemetry            ctx.telemetry("channel", data) while it runs
# Settings ctx.params["key"]
#   val_pct     number    Val % (synthetic) = 15
#   test_pct    number    Test % (synthetic) = 15
#   seed        number    Seed = 1
# Runs on  Any worker. Return a dict to fill the "result" output.
# EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
# ── end of EsaSim block header ────────────────────────────────────────

"""Merge and split: one dataset from every source, one class list, the curation's flags applied, split by clip.

Reads the frames of the Scene simulator (render), the Auto-labeller (t2v) and the Real data block (real), each with
its meta/*.jsonl, and the tables of the curation checks (Image quality, Find duplicates: any table with a path and
its flags). Removes the frames flagged (broken, blurred, too dark, duplicates and near-duplicates: one of each group
is kept), then splits by clip, never by frame: every frame of a clip goes to the same split, so no near-copy of a test
frame is ever trained on. Synthetic clips go to train, val and test_synthetic (Val % and Test %); real data keeps the
split its block gave it (by subject or by the dataset's own split), and its test frames go to test_real, which no
training variant reads. Rule clips (long, one camera) go to rules, for the rules' evaluation only.

Output: images/<split>/<source>/<event>/*.jpg with labels (and kpts), manifest.csv (one row per frame: split,
source, event, sample, scenario, clip, camera, conditions, label kind, classes), the costs of each source, and the
before/after report: frames per source, event and split, removed by reason, class balance per event and source.
"""
import csv
import hashlib
import json
import os
import shutil


def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        return
    try:
        os.link(src, dst)
    except Exception:
        shutil.copyfile(src, dst)


def truthy(v):
    return str(v).strip().lower() in ("1", "true", "yes", "y", "keep", "kept")


def run(ctx):
    p = ctx.params
    val_pct, test_pct = float(p.get("val_pct") or 15), float(p.get("test_pct") or 15)
    seed = str(p.get("seed") or 1)
    cat = None
    for f in ctx.inputs.get("catalog", []) or []:
        if f.name.endswith("catalog.json"):
            cat = f.read_json()
    if not cat:
        raise ValueError("Wire the Event catalog block's catalog output into Catalog.")
    names = [c["name"] for c in cat["classes"]]
    # the frames of every source, by their file name inside the source
    recs, files, costs = [], {}, {}
    for port in ("render", "t2v", "real"):
        lst = ctx.inputs.get(port, []) or []
        idx = {}
        for f in lst:
            rel = (getattr(f, "rel", None) or f.name).replace("\\", "/")
            key = None
            for root in ("images/", "labels/", "kpts/"):
                if root in rel:
                    key = rel[rel.index(root):]
                    break
            if key:
                idx[key] = f
            elif f.name.endswith("_metrics.json"):
                try:
                    costs[port] = f.read_json()
                except Exception:
                    pass
        for f in lst:
            if f.name.endswith(".jsonl") and "meta" in (getattr(f, "rel", None) or f.name).replace("\\", "/"):
                for line in f.read_text().splitlines():
                    if line.strip():
                        r = json.loads(line)
                        r["_port"] = port
                        recs.append(r)
        files[port] = idx
    if not recs:
        raise ValueError("No frames: wire the frames of the Scene simulator, the Auto-labeller and/or the Real data block.")
    # the curation's flags
    removed = {}
    for t in ctx.inputs.get("flags", []) or []:
        if not t.name.endswith(".csv"):
            continue
        rows = list(csv.DictReader(open(t.path, newline="", encoding="utf-8")))
        for r in rows:
            path = (r.get("path") or r.get("file") or "").replace("\\", "/")
            if not path:
                continue
            base = os.path.basename(path)
            why = None
            if "keep" in r and r.get("group") not in (None, "", "-1") and not truthy(r["keep"]):
                why = "duplicate" if float(r.get("similarity") or 1) >= 0.999 or "dup" in t.name else "near-duplicate"
                if r.get("kind"):
                    why = r["kind"]
            for col in ("flag", "flags", "reason", "reasons", "problem", "problems"):
                if col in r and str(r[col]).strip() not in ("", "ok", "OK", "none", "[]", "0", "False", "false"):
                    if "keep" not in r:
                        why = "quality: " + str(r[col]).strip()[:40]
            if why:
                removed[base] = why
    # split by clip
    def split_of(r):
        if r.get("sample", "").startswith("rule_eval"):
            return "rules"
        if r["_port"] == "real":
            s = r.get("split", "train")
            return "test_real" if s == "test" else s
        h = int(hashlib.sha1((seed + "|" + r["source"] + "|" + r.get("clip", "")).encode()).hexdigest()[:8], 16) % 10000 / 100.0
        return "test_synthetic" if h < test_pct else "val" if h < test_pct + val_pct else "train"
    before = {}
    after = {}
    cls_bal = {}
    man = []
    reasons = {}
    src_dir = {"render": "render", "t2v": "t2v", "real": "real"}
    for r in recs:
        port = r["_port"]
        rel = r["file"].replace("\\", "/")
        key = rel[rel.index("images/"):] if "images/" in rel else rel
        before[(r["source"], r.get("event", ""))] = before.get((r["source"], r.get("event", "")), 0) + 1
        f = files[port].get(key)
        if f is None:
            reasons["image file missing"] = reasons.get("image file missing", 0) + 1
            continue
        why = removed.get(os.path.basename(key))
        if why and not r.get("sample", "").startswith("rule_eval"):
            reasons[why.split(":")[0]] = reasons.get(why.split(":")[0], 0) + 1
            continue
        sp = split_of(r)
        sub = key[len("images/"):]
        if sub.startswith(src_dir[port] + "/"):
            sub = sub[len(src_dir[port]) + 1:]
        out_img = "images/%s/%s/%s" % (sp, src_dir[port], sub)
        link(f.path, ctx.output("dataset", out_img))
        lab_key = "labels/" + key[len("images/"):].rsplit(".", 1)[0] + ".txt"
        lf = files[port].get(lab_key)
        out_lab = "labels/%s/%s/%s.txt" % (sp, src_dir[port], sub.rsplit(".", 1)[0])
        if lf is not None:
            link(lf.path, ctx.output("dataset", out_lab))
        else:
            open(ctx.output("dataset", out_lab), "w").close()
        kf = files[port].get("kpts/" + key[len("images/"):].rsplit(".", 1)[0] + ".txt")
        if kf is not None:
            link(kf.path, ctx.output("dataset", "kpts/%s/%s/%s.txt" % (sp, src_dir[port], sub.rsplit(".", 1)[0])))
        after[(r["source"], r.get("event", ""), sp)] = after.get((r["source"], r.get("event", ""), sp), 0) + 1
        for cname, n in (r.get("classes") or {}).items():
            k_ = (r.get("event", ""), r["source"], cname)
            cls_bal[k_] = cls_bal.get(k_, 0) + n
        row = {"file": out_img, "split": sp, "source": r["source"], "event": r.get("event", ""), "sample": r.get("sample", ""),
               "scenario": r.get("scenario", ""), "clip": "%s:%s" % (r["source"], r.get("clip", "")), "camera": r.get("camera", ""),
               "environment": r.get("environment", ""), "t": r.get("t", ""), "time": r.get("time", ""), "night_ir": bool(r.get("night_ir")),
               "glare": bool(r.get("glare")), "weather": r.get("weather", "clear"), "motion_blur": bool(r.get("motion_blur")),
               "crowd": bool(r.get("crowd")), "labels": r.get("labels", ""), "shows_subject": r.get("shows_subject", True),
               "classes": json.dumps(r.get("classes") or {}), "rule_truth": json.dumps(r.get("rule_truth") or {}), "catalog": r.get("catalog", "")}
        man.append(row)
    cols = list(man[0].keys()) if man else ["file"]
    with open(ctx.output("dataset", "manifest.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(man)
    with open(ctx.output("dataset", "classes.txt"), "w") as fh:
        fh.write("".join(n + "\n" for n in names))
    ctx.write_json("dataset", "catalog.json", cat)
    ctx.write_json("dataset", "costs.json", costs)
    # leakage check: no clip in two splits
    seen = {}
    leaks = 0
    for r in man:
        s = seen.setdefault(r["clip"], r["split"])
        if s != r["split"]:
            leaks += 1
    # the report
    with open(ctx.output("report", "frames_by_source_event_split.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "event", "before", "train", "val", "test_synthetic", "test_real", "rules", "after"])
        for (src, ev), n in sorted(before.items()):
            row = [after.get((src, ev, sp), 0) for sp in ("train", "val", "test_synthetic", "test_real", "rules")]
            w.writerow([src, ev, n] + row + [sum(row)])
    with open(ctx.output("report", "removed_by_reason.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["reason", "frames"])
        for k_, v_ in sorted(reasons.items(), key=lambda kv: -kv[1]):
            w.writerow([k_, v_])
    with open(ctx.output("report", "class_balance.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["event", "source", "class", "labels"])
        for (ev, src, cn), n in sorted(cls_bal.items()):
            w.writerow([ev, src, cn, n])
    nb, na = sum(before.values()), len(man)
    lines = ["# Dataset: before and after", "", "Catalog %s; classes: %s." % (cat.get("version"), ", ".join(names)), "",
             "**%d frames in, %d kept** (%d removed). Split by clip: %s. Clips in more than one split: %d." % (
                 nb, na, nb - na, ", ".join("%s %d" % (sp, sum(v for (s_, e_, x), v in after.items() if x == sp))
                                             for sp in ("train", "val", "test_synthetic", "test_real", "rules")), leaks), "",
             "| removed because | frames |", "|---|---|"] + ["| %s | %d |" % kv for kv in sorted(reasons.items(), key=lambda kv: -kv[1])]
    thin = []
    for ev in cat["events"]:
        if ev["kind"] != "detector":
            continue
        for c in ev["classes"]:
            for src in ("render", "text_to_video", "real"):
                n = cls_bal.get((ev["name"], src, c["name"]), 0)
                tot = sum(v for (e_, s_, c_), v in cls_bal.items() if e_ == ev["name"] and s_ == src)
                if tot and n < 0.05 * tot:
                    thin.append("%s from %s: %s has %d labels (%.0f%% of the event's)" % (ev["name"], src, c["name"], n, 100.0 * n / tot))
    if thin:
        lines += ["", "**Thin classes** (under 5 % of an event's labels from a source):", ""] + ["- " + x for x in thin]
    if not any(r["split"] == "test_real" for r in man):
        lines += ["", "No real test data: events are evaluated on the synthetic test split, and the results say so."]
    ctx.write_text("report", "dataset_report.md", "\n".join(lines) + "\n")
    ctx.log("%d frames in, %d kept; %d clips in two splits (should be 0)." % (nb, na, leaks))
    if leaks:
        raise RuntimeError("A clip ended up in two splits: the split is broken.")
    return {"frames_in": nb, "frames_kept": na, "removed": nb - na}
