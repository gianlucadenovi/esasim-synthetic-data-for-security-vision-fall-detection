# ── EsaSim block ──────────────────────────────────────────────────────
# Prompt builder (ws-prompt-builder) · version 1 · worker block, Python: def run(ctx)
# Text-to-video prompts for the catalog's events (positives and hard negatives) from its templates and vocabulary
# Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
# Saved: 2026-12-04
#
# Inputs   ctx.inputs["id"] is a list of files: .path .name .size .read_text() .read_json()
#   catalog     Files (json, yaml)        Catalog
#   plan        Files (json)              Plan · optional
# Outputs  ctx.output("id", "name.ext") is the path to write; ctx.write_json / ctx.write_text
#   prompts     Table (csv)               Prompts
#   metrics     Metrics (json)            Estimate
#   telemetry   Live telemetry            ctx.telemetry("channel", data) while it runs
# Settings ctx.params["key"]
#   frames_per_event number    Frames per event (without a plan) = 50
#   seconds     number    Clip seconds (without a plan) = 5
#   expected_kept number    Expected share of clips kept = 0.65
#   seed        number    Seed (without a plan) = 1
# Runs on  Any worker. Return a dict to fill the "result" output.
# EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
# ── end of EsaSim block header ────────────────────────────────────────

"""Prompt builder: text-to-video prompts for the chosen events, from the catalog's templates and vocabulary.

For each detector event: prompts for its positives and for its hard negatives in equal numbers, enough clips to make
the plan's text-to-video frames per event at 2 frames a second once the auto-labeller's quality filter has dropped
its share (Expected kept). Each prompt fills the event's templates with the same words the renderer uses: the view
(a ceiling or a wall camera), the environment, the time of day (night infrared included), the people, and conditions
drawn from the randomization ranges (glare, motion blur, haze, rain on the lens, a crowd), plus the catalog's style.
Output: prompts.csv (prompt, event, sample, template, environment, time, night_ir, conditions, people, seed), the
table the Text to video block reads; with the plan's source = render it is empty, and no video is made.
"""
import csv
import math
import random
import re


def pick(rng, weights):
    keys = list(weights)
    w = [float(weights[k]) for k in keys]
    r = rng.random() * (sum(w) or 1)
    for k, x in zip(keys, w):
        r -= x
        if r <= 0:
            return k
    return keys[-1]


PEOPLE = ["one person", "two people", "a few people", "a group of people"]


def run(ctx):
    p = ctx.params
    cat = None
    for f in ctx.inputs.get("catalog", []) or []:
        if f.name.endswith("catalog.json"):
            cat = f.read_json()
    if not cat:
        raise ValueError("Wire the Event catalog block's catalog output into Catalog.")
    plan = {}
    for f in ctx.inputs.get("plan", []) or []:
        plan.update(f.read_json())
    source = str(plan.get("source") or "both")
    cols = ["prompt", "event", "sample", "template", "environment", "time", "night_ir", "conditions", "people", "seed", "catalog"]
    out = ctx.output("prompts", "prompts.csv")
    if source not in ("text_to_video", "both"):
        with open(out, "w", newline="") as fh:
            csv.writer(fh).writerow(cols)
        ctx.log("Source is %s: no prompts, so no videos." % source)
        ctx.write_json("metrics", "prompts.json", {"prompts": 0, "skipped": True})
        return {"prompts": 0}
    frames = float(plan.get("frames_per_event_t2v") or p.get("frames_per_event") or 150) * float(plan.get("scale") or 1.0)
    secs = float(plan.get("clip_seconds_t2v") or p.get("seconds") or 5)
    kept = max(0.1, min(1.0, float(p.get("expected_kept") or 0.65)))
    per_sample = max(1, int(math.ceil(frames / (secs * 2.0) / kept)))
    rng = random.Random(int(plan.get("seed") or p.get("seed") or 1))
    V = cat.get("vocabulary") or {}
    views = list((V.get("views") or {"wall": "CCTV footage from a wall-mounted security camera"}).values())
    envs_v = V.get("environments") or {}
    tod_v = V.get("time_of_day") or {}
    cond_v = V.get("conditions") or {}
    style = V.get("style") or ""
    rows = []
    for ev in cat["events"]:
        if ev["kind"] != "detector":
            continue
        tpl = ev.get("prompts") or {}
        R = (ev.get("recipe") or {}).get("randomization") or {}
        envs = (ev.get("recipe") or {}).get("environments") or list(envs_v)
        for sample in ("positives", "hard_negatives"):
            T = tpl.get(sample) or []
            if not T:
                ctx.log("%s has no %s prompt templates: none made." % (ev["name"], sample))
                continue
            for i in range(per_sample):
                t = T[i % len(T)]
                env = envs[rng.randrange(len(envs))]
                tod = pick(rng, R.get("time_of_day") or {"day": 0.5, "night": 0.5})
                ir = tod == "night" and rng.random() < float(R.get("night_ir", 0.75))
                conds = []
                if rng.random() < float(R.get("glare", 0.25)):
                    conds.append("glare")
                if rng.random() < float(R.get("motion_blur", 0.3)):
                    conds.append("motion_blur")
                wx = pick(rng, R.get("weather") or {"clear": 1})
                if wx != "clear" and wx in cond_v and not (wx == "rain_on_lens" and env != "parking_lot"):
                    conds.append(wx)
                if rng.random() < float(R.get("crowd_share", 0.2)):
                    conds.append("crowd")
                words = {"view": views[rng.randrange(len(views))], "environment": envs_v.get(env, env.replace("_", " ")),
                         "time": tod_v.get("night_ir" if ir else tod, tod), "people": PEOPLE[rng.randrange(len(PEOPLE))],
                         "where": "", "conditions": ", ".join(cond_v.get(c, c) for c in conds) or "clear picture", "action": ""}
                text = re.sub(r"\{([a-z_]+)\}", lambda m_: words.get(m_.group(1), ""), t)
                text = re.sub(r"\s+,", ",", re.sub(r"\s{2,}", " ", text)).strip(" ,")
                if style:
                    text += ", " + style
                rows.append({"prompt": text, "event": ev["name"], "sample": "positive" if sample == "positives" else "hard_negative",
                             "template": t, "environment": env, "time": tod, "night_ir": ir, "conditions": " ".join(conds),
                             "people": words["people"], "seed": rng.randrange(1, 2 ** 31 - 1), "catalog": cat.get("version")})
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    mins = float(plan.get("t2v_minutes_per_clip") or 8.0)
    est = {"prompts": len(rows), "clips_per_event_and_sample": per_sample, "seconds_per_clip": secs,
           "expected_gpu_hours": round(len(rows) * mins / 60, 1), "assumed_minutes_per_clip": mins}
    ctx.write_json("metrics", "prompts.json", est)
    ctx.log("%d prompts (%d per event and sample). At about %g GPU-minutes a clip, about %.1f GPU-hours of text-to-video." % (
        len(rows), per_sample, mins, est["expected_gpu_hours"]))
    return est
