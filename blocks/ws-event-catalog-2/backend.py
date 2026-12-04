# ── EsaSim block ──────────────────────────────────────────────────────
# Event catalog (ws-event-catalog-2) · version 1 · worker block, Python: def run(ctx)
# Reads and checks the event catalog (YAML) and gives the other blocks the chosen events, resolved and versioned
# Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
# Saved: 2026-12-04
#
# Inputs   ctx.inputs["id"] is a list of files: .path .name .size .read_text() .read_json()
#   catalog     Files (yaml, yml)         Catalog file · optional
# Outputs  ctx.output("id", "name.ext") is the path to write; ctx.write_json / ctx.write_text
#   catalog     Files (yaml, json)        Catalog · catalog.yaml as read and catalog.json resolved
#   table       Table (csv)               Events
#   report      Text (md)                 Check report
#   telemetry   Live telemetry            ctx.telemetry("channel", data) while it runs
# Settings ctx.params["key"]
#   events      text      Events = "all"
#   catalog_text textarea  Catalog text = ""
# Runs on  Any worker. Return a dict to fill the "result" output.
# Packages pyyaml (installed by the worker with pip when missing)
# EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
# ── end of EsaSim block header ────────────────────────────────────────

"""Event catalog: reads the catalog (YAML), checks it, and gives the other blocks the chosen events, resolved.

The catalog is the project's asset catalog/catalog.yaml (wired in through a Project assets block), or the text in
the setting Catalog text (what the Catalog view sends when you press Check and save). It is checked in full: the
kinds, tasks, classes and how each is drawn (`from`, `box`, `when`, whose condition must be a plain expression over
the names the simulator gives), the actions, poses, attire, props, environments and cameras a recipe names, the
rules and the classes they use, and the placeholders of the prompt templates. Problems stop the run with the list
of them, so a broken catalog is never kept.

Events: all, or a list of names. A rule event brings the detector events that make the classes it uses. Output:
catalog.yaml (as read) and catalog.json: the chosen events with the defaults filled in, the environments, poses,
attire and props they use, one class list (id, name, task, event) and the catalog's version (its number and a hash
of the text), which every model and result is saved with.
"""
import ast
import hashlib
import json
import re

KINDS = {"detector", "rule"}
TASKS = {"box", "segment", "pose"}
ACTIONS = {"walk", "stand", "carry_box", "leave_object", "stay_with_object", "enter_zone", "loiter", "drive", "none"}
FALLS = {"forward", "backward", "sideways", "trip", "collapse"}
SUBJECTS_BOX = {"person", "head", "torso", "prop"}
PERSON_NAMES = {"head_z", "head_vz", "torso_tilt", "pelvis_z", "speed", "action", "wears"}
PROP_NAMES = {"speed", "moving", "age_s", "owner_dist", "unattended_s", "kind"}
RULE_TYPES = {"unattended", "proximity", "zone", "dwell", "count"}
PLACEHOLDERS = {"view", "environment", "time", "people", "where", "conditions", "action"}
G1_JOINTS = {'left_hip_pitch', 'left_hip_roll', 'left_hip_yaw', 'left_knee', 'left_ankle_pitch', 'left_ankle_roll',
             'right_hip_pitch', 'right_hip_roll', 'right_hip_yaw', 'right_knee', 'right_ankle_pitch', 'right_ankle_roll',
             'waist_yaw', 'waist_roll', 'waist_pitch', 'left_shoulder_pitch', 'left_shoulder_roll', 'left_shoulder_yaw', 'left_elbow',
             'left_wrist_roll', 'left_wrist_pitch', 'left_wrist_yaw', 'right_shoulder_pitch', 'right_shoulder_roll', 'right_shoulder_yaw',
             'right_elbow', 'right_wrist_roll', 'right_wrist_pitch', 'right_wrist_yaw'}
SAFE_NODES = (ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.USub, ast.Compare, ast.Lt, ast.LtE, ast.Gt,
              ast.GtE, ast.Eq, ast.NotEq, ast.In, ast.NotIn, ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Name, ast.Load,
              ast.Constant, ast.Call, ast.Tuple, ast.List)


def check_when(expr, allowed, where, problems):
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        problems.append("%s: `when` is not a valid expression (%s)" % (where, e.msg))
        return
    for node in ast.walk(tree):
        if not isinstance(node, SAFE_NODES):
            problems.append("%s: `when` may only compare numbers and call wears(); %s is not allowed" % (where, type(node).__name__))
            return
        if isinstance(node, ast.Name) and node.id not in allowed and node.id not in ("True", "False"):
            problems.append("%s: `when` uses %s; it can use %s" % (where, node.id, ", ".join(sorted(allowed))))
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id == "wears"):
            problems.append("%s: the only call allowed in `when` is wears('<attire>')" % where)


def load(text):
    import yaml
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        raise ValueError("The catalog is not valid YAML%s: %s" % (" (line %d, column %d)" % (mark.line + 1, mark.column + 1) if mark else "",
                                                                  getattr(e, "problem", None) or e))
    if not isinstance(data, dict):
        raise ValueError("The catalog should be a mapping with version, defaults, environments, poses, attire, props and events.")
    return data


def validate(C):
    P = []
    for key in ("version", "events", "environments"):
        if key not in C:
            P.append("missing top-level `%s`" % key)
    envs = C.get("environments") or {}
    poses = C.get("poses") or {}
    attire = C.get("attire") or {}
    props = C.get("props") or {}
    for en, e in envs.items():
        if not isinstance(e, dict):
            P.append("environment %s: should be a mapping" % en)
            continue
        cams = e.get("cameras") or []
        if not cams:
            P.append("environment %s: needs at least one camera" % en)
        for c in cams:
            for k in ("name", "pos", "look"):
                if k not in c:
                    P.append("environment %s: a camera has no `%s`" % (en, k))
            if "pos" in c and (len(c["pos"]) != 3 or not (2.0 <= float(c["pos"][2]) <= 12.0)):
                P.append("environment %s, camera %s: pos is x, y, z with z (height) between 2 and 12 m" % (en, c.get("name")))
        if not e.get("builtin") and not e.get("size"):
            P.append("environment %s: needs `builtin` or `size` and `boxes`" % en)
    for pn, pv in poses.items():
        for j in (pv or {}):
            if j not in G1_JOINTS:
                P.append("pose %s: %s is not a G1 joint" % (pn, j))
    for an, av in attire.items():
        if (av or {}).get("part") not in ("head", "torso"):
            P.append("attire %s: `part` is head or torso" % an)
    names, classes = set(), set()
    events = C.get("events") or []
    if not isinstance(events, list):
        P.append("`events` should be a list")
        events = []
    all_classes = {c.get("name") for ev in events for c in (ev.get("classes") or []) if isinstance(c, dict)}
    for i, ev in enumerate(events):
        nm = ev.get("name") or "event #%d" % (i + 1)
        w = "event %s" % nm
        if not re.match(r"^[a-z][a-z0-9_]*$", str(ev.get("name") or "")):
            P.append("%s: name is lower-case letters, digits and _" % w)
        if nm in names:
            P.append("%s: two events have this name" % w)
        names.add(nm)
        kind = ev.get("kind")
        if kind not in KINDS:
            P.append("%s: kind is detector or rule" % w)
        if not ev.get("description"):
            P.append("%s: add a description" % w)
        if kind == "detector":
            if ev.get("task", "box") not in TASKS:
                P.append("%s: task is box, segment or pose" % w)
            if not ev.get("classes"):
                P.append("%s: a detector needs classes" % w)
            for c in ev.get("classes") or []:
                cn = c.get("name")
                if not cn or not re.match(r"^[a-z][a-z0-9_]*$", cn):
                    P.append("%s: class names are lower-case letters, digits and _" % w)
                if cn in classes:
                    P.append("%s: class %s is already in another event (class names are unique)" % (w, cn))
                classes.add(cn)
                fr = str(c.get("from") or "")
                if fr == "person":
                    allowed = PERSON_NAMES
                elif fr.startswith("prop:") and fr[5:] in props:
                    allowed = PROP_NAMES
                elif fr.startswith("attire:") and fr[7:] in attire:
                    allowed = PERSON_NAMES
                else:
                    P.append("%s, class %s: `from` is person, prop:<a prop> or attire:<an attire> (got %r)" % (w, cn, fr))
                    allowed = PERSON_NAMES
                if c.get("box", "person" if fr == "person" else "prop") not in SUBJECTS_BOX:
                    P.append("%s, class %s: `box` is person, head, torso or prop" % (w, cn))
                tch = c.get("teacher")
                if not tch or not tch.get("detect"):
                    P.append("%s, class %s: add teacher.detect (the words the open-vocabulary labeller looks for)" % (w, cn))
                elif tch.get("check") and str(tch.get("expect")).lower() not in ("yes", "no", "true", "false"):
                    P.append("%s, class %s: teacher.expect is yes or no" % (w, cn))
                if tch and tch.get("shape"):
                    check_when(str(tch["shape"]), {"w", "h"}, "%s, class %s (teacher.shape)" % (w, cn), P)
                if c.get("when"):
                    check_when(str(c["when"]), allowed, "%s, class %s" % (w, cn), P)
                    for a in re.findall(r"wears\(\s*['\"]([a-z_]+)['\"]\s*\)", str(c["when"])):
                        if a not in attire:
                            P.append("%s, class %s: wears('%s'): no such attire" % (w, cn, a))
        else:
            r = ev.get("rule") or {}
            if r.get("type") not in RULE_TYPES:
                P.append("%s: rule.type is one of %s" % (w, ", ".join(sorted(RULE_TYPES))))
            for u in ev.get("uses") or []:
                if u not in all_classes:
                    P.append("%s: uses %s, which no detector event has as a class" % (w, u))
            z = r.get("zone")
            if z and not any(z in (e.get("zones") or {}) for e in envs.values()):
                P.append("%s: zone %s is in no environment's zones" % (w, z))
        rec = ev.get("recipe") or {}
        for e_ in rec.get("environments") or []:
            if e_ not in envs:
                P.append("%s: environment %s is not in `environments`" % (w, e_))
        for part in ("positives", "hard_negatives"):
            items = rec.get(part) or []
            if kind == "detector" and not items:
                P.append("%s: recipe.%s is empty" % (w, part))
            for it in items:
                a = str(it.get("action") or "none")
                if a.startswith("pose:"):
                    if a[5:] not in poses:
                        P.append("%s: %s: no pose %s in `poses`" % (w, part, a[5:]))
                elif a.startswith("fall:"):
                    if a[5:] not in FALLS:
                        P.append("%s: %s: fall:%s (falls: %s)" % (w, part, a[5:], ", ".join(sorted(FALLS))))
                elif a not in ACTIONS:
                    P.append("%s: %s: unknown action %s" % (w, part, a))
                for s in it.get("spawn") or []:
                    if s not in props:
                        P.append("%s: %s: spawn %s is not in `props`" % (w, part, s))
                for at in (it.get("attire") or {}):
                    if at not in attire:
                        P.append("%s: %s: attire %s is not in `attire`" % (w, part, at))
        for part in ("positives", "hard_negatives"):
            for t in (ev.get("prompts") or {}).get(part) or []:
                for ph in re.findall(r"\{([a-z_]+)\}", t):
                    if ph not in PLACEHOLDERS:
                        P.append("%s: prompt placeholder {%s} is not one of %s" % (w, ph, ", ".join(sorted(PLACEHOLDERS))))
        rd = ev.get("real_data")
        if rd and rd.get("format") and rd["format"] not in ("yolo", "voc"):
            P.append("%s: real_data.format is yolo or voc" % w)
        if rd and isinstance(rd.get("groups"), dict):
            try:
                re.compile(rd["groups"].get("regex", ""))
            except re.error as e:
                P.append("%s: real_data.groups.regex: %s" % (w, e))
        if rd:
            for k_, v_ in (rd.get("class_map") or {}).items():
                if v_ not in all_classes:
                    P.append("%s: real_data.class_map maps %s to %s, which is not a class" % (w, k_, v_))
    return P


def resolve(C, wanted, text):
    events = C.get("events") or []
    by = {e["name"]: e for e in events}
    if not wanted or wanted == ["all"]:
        chosen = [e["name"] for e in events]
    else:
        bad = [w for w in wanted if w not in by]
        if bad:
            raise ValueError("Not in the catalog: %s. Events: %s" % (", ".join(bad), ", ".join(by)))
        chosen = list(wanted)
    owner = {c["name"]: e["name"] for e in events if e.get("kind") == "detector" for c in e.get("classes") or []}
    k = 0
    while k < len(chosen):              # rules bring the detectors of the classes they use
        ev = by[chosen[k]]
        for u in ev.get("uses") or []:
            if owner.get(u) and owner[u] not in chosen:
                chosen.append(owner[u])
        k += 1
    chosen = [e["name"] for e in events if e["name"] in chosen]           # catalog order
    D = C.get("defaults") or {}
    out_events, class_list = [], []
    for name in chosen:
        ev = json.loads(json.dumps(by[name]))
        ev.setdefault("task", "box")
        ev.setdefault("target", D.get("operating_point"))
        rec = ev.setdefault("recipe", {})
        rec.setdefault("environments", list((C.get("environments") or {}).keys())[:1])
        rec.setdefault("clip_seconds", D.get("clip_seconds", 6))
        rnd = dict(D.get("randomization") or {})
        rnd.update(rec.get("randomization") or {})
        rec["randomization"] = rnd
        out_events.append(ev)
        if ev["kind"] == "detector":
            for c in ev["classes"]:
                class_list.append({"id": len(class_list), "name": c["name"], "task": ev["task"], "event": name, "from": c.get("from"),
                                   "box": c.get("box", "person" if c.get("from") == "person" else "prop"), "when": c.get("when", ""),
                                   "teacher": c.get("teacher") or {}, "alarm": bool(c.get("alarm", True))})
    used_env = sorted({e_ for ev in out_events for e_ in (ev["recipe"].get("environments") or [])} |
                      ({e_ for e_ in (C.get("environments") or {})} if any(ev["kind"] == "rule" for ev in out_events) else set()))
    version = "%s-%s" % (C.get("version", 1), hashlib.sha1(text.encode("utf-8")).hexdigest()[:10])
    return {"format": "esasim.vision-factory.catalog/1", "version": version, "defaults": D, "vocabulary": C.get("vocabulary") or {},
            "events": out_events, "classes": class_list, "environments": {k_: C["environments"][k_] for k_ in used_env},
            "poses": C.get("poses") or {}, "attire": C.get("attire") or {}, "props": C.get("props") or {},
            "selected": chosen}


def run(ctx):
    p = ctx.params
    text = str(p.get("catalog_text") or "").strip()
    src = "the Catalog text setting"
    if not text:
        files = [f for f in ctx.inputs.get("catalog", []) if f.name.lower().endswith((".yaml", ".yml"))]
        if not files:
            raise ValueError("No catalog: wire a Project assets block with catalog/catalog.yaml, or paste it in Catalog text.")
        f = sorted(files, key=lambda x: (0 if x.name == "catalog.yaml" else 1, x.name))[0]
        text, src = f.read_text(), f.name
    C = load(text)
    problems = validate(C)
    wanted = [w.strip() for w in re.split(r"[,\n]+", str(p.get("events") or "all")) if w.strip()]
    rep = ["# Catalog check", "", "Read from %s." % src, ""]
    if problems:
        rep += ["**%d problem(s)** — nothing was saved:" % len(problems), ""] + ["- " + x for x in problems]
        ctx.write_text("report", "catalog_check.md", "\n".join(rep) + "\n")
        raise ValueError("The catalog has %d problem(s):\n- %s" % (len(problems), "\n- ".join(problems[:40])))
    R = resolve(C, wanted, text)
    rep += ["**The catalog is valid** (version %s): %d events, %d environments, %d props, %d attire, %d poses." % (
        R["version"], len(C["events"]), len(C["environments"]), len(C.get("props") or {}), len(C.get("attire") or {}), len(C.get("poses") or {})), "",
        "Chosen: %s." % ", ".join(R["selected"]), "", "| id | class | task | event | alarm |", "|---|---|---|---|---|"]
    rep += ["| %d | %s | %s | %s | %s |" % (c["id"], c["name"], c["task"], c["event"], "yes" if c["alarm"] else "no") for c in R["classes"]]
    ctx.write_text("catalog", "catalog.yaml", text if text.endswith("\n") else text + "\n")
    ctx.write_json("catalog", "catalog.json", R)
    import csv
    with open(ctx.output("table", "events.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["event", "kind", "task", "classes", "positives", "hard_negatives", "environments", "real_data", "target", "chosen"])
        for ev in C["events"]:
            rec = ev.get("recipe") or {}
            tg = ev.get("target") or {}
            w.writerow([ev["name"], ev["kind"], ev.get("task", "") if ev["kind"] == "detector" else "rule: " + str((ev.get("rule") or {}).get("type")),
                        " ".join(c["name"] for c in ev.get("classes") or []) or " ".join(ev.get("uses") or []),
                        len(rec.get("positives") or []), len(rec.get("hard_negatives") or []), " ".join(rec.get("environments") or []),
                        (ev.get("real_data") or {}).get("name", ""), "%s >= %s" % (tg.get("metric", ""), tg.get("at_least", "")) if tg else "",
                        "yes" if ev["name"] in R["selected"] else ""])
    ctx.write_text("report", "catalog_check.md", "\n".join(rep) + "\n")
    ctx.log("Catalog %s valid: chosen %s; %d classes." % (R["version"], ", ".join(R["selected"]), len(R["classes"])))
    return {"version": R["version"], "events": len(R["selected"]), "classes": len(R["classes"])}
