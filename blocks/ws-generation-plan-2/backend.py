# ── EsaSim block ──────────────────────────────────────────────────────
# Generation plan (ws-generation-plan-2) · version 1 · worker block, Python: def run(ctx)
# Which sources make data (render, text-to-video or both), how many frames per event, scale and seed
# Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
# Saved: 2026-12-04
#
# Inputs   ctx.inputs["id"] is a list of files: .path .name .size .read_text() .read_json()
#   (none)
# Outputs  ctx.output("id", "name.ext") is the path to write; ctx.write_json / ctx.write_text
#   plan        Files (json)              Plan
#   telemetry   Live telemetry            ctx.telemetry("channel", data) while it runs
# Settings ctx.params["key"]
#   source      select    Source = "render" of render | text_to_video | both
#   frames_render number    Rendered frames per event = 1500
#   frames_t2v  number    Text-to-video frames per event = 50
#   scale       number    Scale = 0.1
#   seed        number    Seed = 1
#   seconds_t2v number    Text-to-video clip seconds = 5
#   t2v_minutes_per_clip number    Expected GPU-minutes per video clip = 8
# Runs on  Any worker. Return a dict to fill the "result" output.
# EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
# ── end of EsaSim block header ────────────────────────────────────────

"""Generation plan: the one place where a run says which sources make data and how much.

Source: render, text_to_video or both. Frames per event: for each chosen event, positives (hard negatives are made
in the same amount), for the renderer and for text-to-video separately (text-to-video costs far more GPU time per
frame). Scale multiplies both, to go from a first small run to the full one without touching anything else. The plan
is wired into the Scene simulator and the Prompt builder; a source that is not chosen makes nothing.
"""


def run(ctx):
    p = ctx.params
    src = str(p.get("source") or "both")
    if src not in ("render", "text_to_video", "both"):
        raise ValueError("Source is render, text_to_video or both.")
    scale = float(p.get("scale") or 1.0)
    plan = {"source": src, "frames_per_event": int(p.get("frames_render") or 1500), "frames_per_event_t2v": int(p.get("frames_t2v") or 150),
            "scale": scale, "seed": int(p.get("seed") or 1), "clip_seconds_t2v": float(p.get("seconds_t2v") or 5),
            "t2v_minutes_per_clip": float(p.get("t2v_minutes_per_clip") or 8.0)}
    ctx.write_json("plan", "plan.json", plan)
    ctx.log("Plan: source %s; %d rendered frames per event and %d from text-to-video, scaled by %g; seed %d." % (
        src, plan["frames_per_event"], plan["frames_per_event_t2v"], scale, plan["seed"]))
    return plan
