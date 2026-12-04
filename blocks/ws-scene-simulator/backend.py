# ── EsaSim block ──────────────────────────────────────────────────────
# Scene simulator (ws-scene-simulator) · version 1 · worker block, Python: def run(ctx)
# Synthetic CCTV clips of the catalog's events in MuJoCo (G1 actors, props, fixed cameras, randomized conditions) with exact labels
# Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
# Saved: 2026-12-04
#
# Inputs   ctx.inputs["id"] is a list of files: .path .name .size .read_text() .read_json()
#   catalog     Files (json, yaml)        Catalog
#   plan        Files (json)              Plan · optional
# Outputs  ctx.output("id", "name.ext") is the path to write; ctx.write_json / ctx.write_text
#   frames      Files (jpg, txt, jsonl, json) Frames and labels
#   previews    Files (jpg, jsonl)        Previews
#   table       Table (csv)               Labels per class
#   metrics     Metrics (json)            Metrics
#   scene       3D scene (json)           Top-down scene
#   telemetry   Live telemetry            ctx.telemetry("channel", data) while it runs
# Settings ctx.params["key"]
#   mode        select    Mode = "Generate" of Preview | Generate
#   environment text      Environment (preview) = "warehouse"
#   frames_per_event number    Frames per event (without a plan) = 150
#   width       number    Width = 960
#   height      number    Height = 540
#   seed        number    Seed (without a plan) = 1
#   min_pixels  number    Smallest label (pixels) = 120
#   keep_unrelated number    Keep unrelated frames = 0.25
#   previews    number    Preview images = 150
# Runs on  Any worker. Return a dict to fill the "result" output.
# Packages mujoco>=3.1, opencv-python-headless, numpy (installed by the worker with pip when missing)
# EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
# ── end of EsaSim block header ────────────────────────────────────────

"""Scene simulator: synthetic CCTV clips of the events of the catalog, rendered in MuJoCo, with exact labels.

Generic: nothing in this block knows an event. It reads catalog.json (from the Event catalog block) and makes, for
each chosen event, clips of its positives and of its hard negatives in equal amounts, from the event's scene recipe:
the environment (the Spot warehouse, or any environment the catalog describes with boxes), its fixed CCTV cameras,
the actors (the Unitree G1 of the Humanoid block, dressed, faceless) with their action, the attire they wear, the
props spawned (boxes, bags, a forklift, flames, smoke and steam plumes, lamps, puddles), and the randomization ranges
(time of day, night infrared, weather, glare, blur, noise, JPEG, camera height, tilt and lens, people, clutter).
Falls are simulated with MuJoCo's physics (weakened joints, a push or a trip); the other actions are key poses of the
catalog blended in time, every pose set on the floor by its lowest point.

Every class of every chosen event is labelled in every frame, from the simulator: the class's `from` names the
subjects (each person, or each prop of a kind), its `when` is evaluated on the subject's state (head_z, head_vz,
torso_tilt, pelvis_z, speed, action, wears(...); for props speed, moving, age_s, owner_dist, unattended_s), and its
`box` says which pixels make the label (the person, its head, its torso, or the prop) in a segmentation render: what
the camera sees, occlusions included. Labels are written as YOLO segmentation polygons (a box is their extent) and,
for pose tasks, COCO-17 keypoints. Rule events get a few longer clips seen by one camera, with the rule's truth per
frame (zone, dwell, unattended, proximity, count), for the rules' evaluation only.

Output (frames): images/render/<event>/*.jpg, labels/render/<event>/*.txt (polygons), kpts/render/<event>/*.txt,
meta/render.jsonl (one record per frame: source, event, sample, scenario, class counts, conditions, camera,
labels "exact"), classes.txt, cameras.json. Mode Preview: one demo clip in an environment, its cameras streamed live
(channels cam1 to cam4) and a top-down scene (esasim.scene/1) of the hall with the cameras marked.
"""
import base64
import json
import math
import os
import re
import time

import numpy as np

FPS_LABEL = 2.0
COCO_KPTS = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
             "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]
KPT_BODY = {"left_shoulder": "left_shoulder_roll_link", "right_shoulder": "right_shoulder_roll_link", "left_elbow": "left_elbow_link",
            "right_elbow": "right_elbow_link", "left_wrist": "left_wrist_yaw_link", "right_wrist": "right_wrist_yaw_link",
            "left_hip": "left_hip_roll_link", "right_hip": "right_hip_roll_link", "left_knee": "left_knee_link", "right_knee": "right_knee_link",
            "left_ankle": "left_ankle_roll_link", "right_ankle": "right_ankle_roll_link"}
HEAD_PTS = {"nose": (0.10, 0.0, 0.45), "left_eye": (0.085, 0.035, 0.47), "right_eye": (0.085, -0.035, 0.47),
            "left_ear": (0.01, 0.085, 0.45), "right_ear": (0.01, -0.085, 0.45)}          # in the torso link's frame
PALETTE = [(80, 200, 90), (255, 190, 40), (240, 60, 60), (70, 140, 255), (200, 90, 255), (0, 200, 200), (255, 120, 180), (160, 160, 60),
           (255, 255, 255), (120, 220, 255), (255, 150, 60), (150, 255, 150)]

HALL = {"x0": -6.0, "x1": 36.0, "y0": -5.0, "y1": 23.0, "height": 9.0}


def warehouse_boxes():
    """Boxes (x0, x1, y0, y1, z0, z1, kind) of the hall, at their real heights (the Spot block's layout)."""
    B = []

    def box(x0, x1, y0, y1, z1, kind, z0=0.0):
        B.append((x0, x1, y0, y1, z0, z1, kind))
    t = 0.3
    H = HALL["height"]
    box(HALL["x0"] - t, HALL["x1"] + t, HALL["y0"] - t, HALL["y0"], H, "wall")
    box(HALL["x0"] - t, HALL["x1"] + t, HALL["y1"], HALL["y1"] + t, H, "wall")
    box(HALL["x0"] - t, HALL["x0"], HALL["y0"], HALL["y1"], H, "wall")
    box(HALL["x1"], HALL["x1"] + t, HALL["y0"], HALL["y1"], H, "wall")
    racks = []
    for (y0, y1) in ((0.8, 3.0), (7.0, 9.2), (13.2, 15.4)):
        for x0, x1 in ((1.6, 11.0), (14.8, 24.0)):
            racks.append((x0, x1, y0, y1, "x"))
    racks.append((-5.95, -4.85, 0.6, 19.0, "y"))
    for (x0, x1, y0, y1, ax) in racks:            # racking: uprights, beams at 4 levels, pallet loads on them
        L0, L1 = (x0, x1) if ax == "x" else (y0, y1)
        n = max(1, int(round((L1 - L0) / 2.7)))
        for k in range(n + 1):
            u = L0 + (L1 - L0) * k / n
            for w in ((y0, y1) if ax == "x" else (x0, x1)):
                if ax == "x":
                    box(u - 0.05, u + 0.05, w - 0.05 if w == y0 else w - 0.1, w + 0.1 if w == y0 else w + 0.05, 8.0, "upright")
                else:
                    box(w - 0.05 if w == x0 else w - 0.1, w + 0.1 if w == x0 else w + 0.05, u - 0.05, u + 0.05, 8.0, "upright")
        for lv, z in enumerate((0.0, 1.9, 3.8, 5.7)):
            if ax == "x":
                box(x0, x1, y0, y0 + 0.08, z + 0.12, "beam", z0=z) if z > 0 else None
                box(x0, x1, y1 - 0.08, y1, z + 0.12, "beam", z0=z) if z > 0 else None
            else:
                box(x0, x0 + 0.08, y0, y1, z + 0.12, "beam", z0=z) if z > 0 else None
                box(x1 - 0.08, x1, y0, y1, z + 0.12, "beam", z0=z) if z > 0 else None
            for k in range(n):                        # a load in most bays (deterministic pattern)
                if (k * 7 + lv * 3) % 5 == 0:
                    continue
                a = L0 + (L1 - L0) * k / n + 0.15
                b = L0 + (L1 - L0) * (k + 1) / n - 0.15
                hz = 1.1 + 0.4 * (((k + lv) * 13) % 3) / 2.0
                zz = z + (0.12 if z > 0 else 0.0)
                if ax == "x":
                    box(a, b, y0 + 0.1, y1 - 0.1, zz + min(hz, 1.65), "load", z0=zz)
                else:
                    box(x0 + 0.1, x1 - 0.1, a, b, zz + min(hz, 1.65), "load", z0=zz)
        if ax == "x":                                  # yellow guards at the end uprights
            for e in (x0 - 0.09, x1 + 0.09):
                for w in (y0, y1):
                    box(e - 0.07, e + 0.07, w - 0.15, w + 0.15, 0.6, "guard")
    for i, x in enumerate([2.2 + 1.6 * k for k in range(12)]):      # staging along the north wall
        h = [1.2, 0.9, 1.5, 0.6, 1.3, 1.1, 0.8, 1.4, 1.0, 1.2, 0.7, 1.5][i % 12]
        box(x - 0.6, x + 0.6, 21.1, 22.1, h, "stack")
    for p in ((33.0, 0.0, 1.5), (33.0, 1.8, 0.45), (33.0, 3.6, 0.15)):  # pallets on the east floor
        box(p[0] - 0.65, p[0] + 0.65, p[1] - 0.55, p[1] + 0.55, max(0.15, p[2]), "pallet")
    box(32.72, 33.48, 7.27, 7.93, 1.1, "bin")
    for c in ((4.6, 5.8, 9.35, 10.35, 0.14), (6.2, 7.4, 9.35, 10.35, 0.14), (17.6, 18.8, 15.5, 16.5, 0.14)):
        box(c[0], c[1], c[2], c[3], c[4], "pallet")
    for c in ((8.0, 8.4, 9.4, 9.75, 0.2), (8.7, 9.15, 9.85, 10.2, 0.18), (3.6, 4.0, 12.7, 13.05, 0.2), (19.3, 19.7, 15.55, 15.9, 0.2)):
        box(c[0], c[1], c[2], c[3], c[4], "carton")
    box(35.0, 35.7, -3.15, 15.0, 0.75, "conveyor")
    box(23.2, 34.15, -4.7, -4.0, 0.75, "conveyor")
    box(27.0, 36.0, 15.0, 23.0, 0.84, "mezzanine")
    box(29.0, 29.15, 18.0, 23.0, 3.2, "office")
    box(29.0, 31.0, 18.0, 18.15, 3.2, "office")
    box(32.6, 36.0, 18.0, 18.15, 3.2, "office")
    for f in ((26.6, 4.5, 1.3, 3.9), (33.4, 11.8, 1.3, 3.9)):        # forklifts (as blocks, with a mast)
        box(f[0] - f[2] / 2, f[0] + f[2] / 2, f[1] - f[3] / 2 + 1.0, f[1] + f[3] / 2, 1.3, "forklift")
        box(f[0] - f[2] / 2 + 0.2, f[0] + f[2] / 2 - 0.2, f[1] - f[3] / 2 + 1.0, f[1] - f[3] / 2 + 1.15, 2.4, "mast")
    for x in (3.0, 9.0, 15.0, 21.0):                                  # dock doors (in the south wall)
        box(x - 1.5, x + 1.5, HALL["y0"] + 0.01, HALL["y0"] + 0.06, 3.2, "door")
    box(30.2, 31.8, HALL["y0"] + 0.01, HALL["y0"] + 0.06, 2.2, "door")     # the personnel entrance
    return B


COLORS = {"wall": (0.72, 0.73, 0.70), "upright": (0.12, 0.30, 0.62), "beam": (0.92, 0.45, 0.10), "load": (0.70, 0.55, 0.35),
          "guard": (0.95, 0.80, 0.10), "stack": (0.62, 0.50, 0.33), "pallet": (0.55, 0.42, 0.27), "bin": (0.15, 0.45, 0.25),
          "carton": (0.70, 0.55, 0.35), "conveyor": (0.35, 0.36, 0.38), "mezzanine": (0.45, 0.46, 0.48), "office": (0.85, 0.85, 0.82),
          "forklift": (0.95, 0.70, 0.05), "mast": (0.15, 0.15, 0.15), "door": (0.55, 0.58, 0.62)}


JOINTS = ['left_hip_pitch', 'left_hip_roll', 'left_hip_yaw', 'left_knee', 'left_ankle_pitch', 'left_ankle_roll',
          'right_hip_pitch', 'right_hip_roll', 'right_hip_yaw', 'right_knee', 'right_ankle_pitch', 'right_ankle_roll',
          'waist_yaw', 'waist_roll', 'waist_pitch',
          'left_shoulder_pitch', 'left_shoulder_roll', 'left_shoulder_yaw', 'left_elbow', 'left_wrist_roll', 'left_wrist_pitch', 'left_wrist_yaw',
          'right_shoulder_pitch', 'right_shoulder_roll', 'right_shoulder_yaw', 'right_elbow', 'right_wrist_roll', 'right_wrist_pitch', 'right_wrist_yaw']
JI = {n: i for i, n in enumerate(JOINTS)}


# built-in motion primitives (generic; the event-specific key poses are in the catalog)
BASE = {"left_hip_pitch": -0.1, "left_knee": 0.3, "left_ankle_pitch": -0.2, "right_hip_pitch": -0.1, "right_knee": 0.3,
        "right_ankle_pitch": -0.2, "left_shoulder_pitch": 0.2, "left_shoulder_roll": 0.2, "left_elbow": 1.1,
        "right_shoulder_pitch": 0.2, "right_shoulder_roll": -0.2, "right_elbow": 1.1}
BUILTIN_POSES = {"stand": {}, "brace": {"left_shoulder_pitch": -1.3, "right_shoulder_pitch": -1.3, "left_elbow": 0.3, "right_elbow": 0.3, "waist_pitch": 0.2},
                 "carry": {"left_shoulder_pitch": -0.85, "right_shoulder_pitch": -0.85, "left_shoulder_roll": 0.05, "right_shoulder_roll": -0.05,
                           "left_elbow": 1.25, "right_elbow": 1.25}}
POSES = dict(BUILTIN_POSES)


def pose_vec(name, np):
    v = np.zeros(len(JOINTS))
    for k, a in BASE.items():
        v[JI[k]] = a
    for k, a in (POSES.get(name) or {}).items():
        if k in JI:
            v[JI[k]] = float(a)
    return v


def walk_vec(phase, np, carry=False):
    v = pose_vec("carry" if carry else "stand", np)
    s = math.sin(phase)
    for side, sg in (("left", 1.0), ("right", -1.0)):
        ph = s * sg
        v[JI[side + "_hip_pitch"]] = -0.15 - 0.42 * ph
        lift = max(0.0, math.sin(phase + (0 if sg > 0 else math.pi) + math.pi / 2))
        v[JI[side + "_knee"]] = 0.25 + 0.75 * lift
        v[JI[side + "_ankle_pitch"]] = -0.15 - 0.25 * lift + 0.1 * ph
        if not carry:
            v[JI[side + "_shoulder_pitch"]] = 0.15 + 0.45 * ph
            v[JI[side + "_elbow"]] = 0.9
    return v


def smooth(a):
    a = min(1.0, max(0.0, a))
    return a * a * (3 - 2 * a)


def yaw_quat(yaw):
    return (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))


def pick(rng, weights):
    keys = list(weights)
    w = [max(0.0, float(weights[k])) for k in keys]
    r = rng.random() * (sum(w) or 1.0)
    for k, x in zip(keys, w):
        r -= x
        if r <= 0:
            return k
    return keys[-1]


def rgb(c):
    return " ".join("%.3f" % float(v) for v in list(c)[:3])


def person_xml(g1_xml, k, shirt, pants, skin, hair):
    """The G1's body tree, its names prefixed with p<k>_, dressed (colours) and with arms and a neck to see."""
    start = g1_xml.index('<body name="pelvis"')
    end = g1_xml.rindex("</worldbody>")
    body = g1_xml[start:end]
    body = body.replace('<camera name="track" pos="1.734 -1.135 .35" xyaxes="0.552 0.834 -0.000 -0.170 0.112 0.979" mode="trackcom" />', "")
    body = re.sub(r'<site name="[^"]*"[^>]*/>', "", body)
    # arms and neck (visual only): upper arm on the shoulder yaw link, forearm on the elbow link
    def add_after(tag_name, geom):
        nonlocal body
        i = body.index('<body name="%s"' % tag_name)
        j = body.index(">", i) + 1
        body = body[:j] + geom + body[j:]
    for side in ("left", "right"):
        add_after(side + "_shoulder_yaw_link", '<geom type="capsule" size="0.045" fromto="0 0 0.0 0.01 0 -0.085" contype="0" conaffinity="0" group="1" name="%s_upperarm_vis" />' % side)
        add_after(side + "_elbow_link", '<geom type="capsule" size="0.04" fromto="0 0 0 0.1 0 -0.01" contype="0" conaffinity="0" group="1" name="%s_forearm_vis" />' % side)
    add_after("torso_link", '<geom type="capsule" size="0.05" fromto="0.005 0 0.33 0.008 0 0.40" contype="0" conaffinity="0" group="1" name="neck_vis" />'
              '<geom type="capsule" size="0.13" fromto="0 -0.08 0.27 0 0.08 0.27" contype="0" conaffinity="0" group="1" name="chest_vis" />')
    body = re.sub(r'name="([^"]+)"', lambda m_: 'name="p%d_%s"' % (k, m_.group(1)), body)
    body = body.replace('<freejoint name="p%d_floating_base_joint" />' % k, '<freejoint name="p%d_root" />' % k)
    return body


def colour_person(m, k, shirt, pants, skin, hair, mujoco):
    """Set the person's geom colours by part, and make them visible (group 1)."""
    pre = "p%d_" % k
    gid = []
    for i in range(m.ngeom):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[i])) or ""
        if not (n.startswith(pre) or b.startswith(pre)):
            continue
        gid.append(i)
        nb = (n or b)[len(pre):]
        c = shirt
        if any(s in nb for s in ("thigh", "shin", "pelvis", "hip")):
            c = pants
        if "foot" in nb or "ankle" in nb:
            c = (0.08, 0.08, 0.09)
        if "head" in nb:
            c = hair
        if "hand" in nb or "neck" in nb:
            c = skin
        if "forearm" in nb:
            c = skin if shirt[3] < 0.5 else shirt[:3] + (1.0,)
        m.geom_rgba[i] = (c[0], c[1], c[2], 1.0)
        m.geom_group[i] = 1
    return gid


def attire_xml(k, worn):
    """Geoms of what person k wears: head items on the torso link at the head, torso items around the chest."""
    head, torso = [], []
    for name, spec, col in worn:
        sh = spec.get("shape", "ellipsoid")
        if spec.get("part") == "head":
            sx, sy, sz = (list(spec.get("size") or [0.11, 0.11, 0.07]) + [0.07])[:3]
            ox, oy, oz = (list(spec.get("offset") or [0, 0, 0.05]) + [0, 0, 0])[:3]
            head.append('<geom name="p%d_att_head_%s" type="ellipsoid" size="%g %g %g" pos="%g %g %g" rgba="%s 1" contype="0" conaffinity="0" group="1" />' % (
                k, name, sx, sy, sz, 0.01 + ox, oy, 0.45 + oz, rgb(col)))
            if spec.get("brim"):
                b = float(spec["brim"])
                fwd = 0.04 if name == "cap" else 0.0
                head.append('<geom name="p%d_att_head_%s_brim" type="cylinder" size="%g 0.006" pos="%g %g %g" rgba="%s 1" contype="0" conaffinity="0" group="1" />' % (
                    k, name, max(sx, sy) + b * (0.5 if fwd else 1.0), 0.01 + ox + fwd, oy, 0.45 + oz - sz * 0.25, rgb(col)))
        else:
            torso.append('<geom name="p%d_att_torso_%s" type="capsule" size="0.138" fromto="0 0 0.13 0 0 0.31" rgba="%s 1" contype="0" conaffinity="0" group="1" />' % (
                k, name, rgb(col)))
            if spec.get("stripes"):
                for j, z in enumerate((0.19, 0.27)):
                    torso.append('<geom name="p%d_att_torso_%s_stripe%d" type="cylinder" size="0.141 0.012" pos="0 0 %g" rgba="%s 1" contype="0" conaffinity="0" group="1" />' % (
                        k, name, j, z, rgb(spec["stripes"])))
    return "".join(head + torso)


def place_on_floor(m, d, qadr, mujoco, np, gids):
    """Shift the root up or down so the person's lowest point touches the floor."""
    mujoco.mj_kinematics(m, d)
    low = 1e9
    for g in gids:
        t = m.geom_type[g]
        pos = d.geom_xpos[g]
        R = d.geom_xmat[g].reshape(3, 3)
        sz = m.geom_size[g]
        if t == mujoco.mjtGeom.mjGEOM_SPHERE:
            z = pos[2] - sz[0]
        elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
            z = pos[2] - abs(R[2, 2]) * sz[1] - sz[0]
        elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
            z = pos[2] - abs(R[2, 2]) * sz[1] - sz[0] * math.sqrt(max(0.0, 1 - R[2, 2] ** 2))
        elif t == mujoco.mjtGeom.mjGEOM_BOX:
            z = pos[2] - (abs(R[2, 0]) * sz[0] + abs(R[2, 1]) * sz[1] + abs(R[2, 2]) * sz[2])
        else:
            continue
        low = min(low, z)
    d.qpos[qadr + 2] -= low


def simulate_fall(g1_xml, start_q, start_vel, yaw, kind, rng, mujoco, np, seconds=3.2):
    """A fall in MuJoCo: one G1 on a floor, joints weakened, a push or a trip. Returns times and (root xyz, quat, joints)."""
    xml = g1_xml.replace('<geom name="terrain" type="hfield" hfield="terrain" pos="15 7.5 -0.05" />', "")
    xml = re.sub(r'<hfield name="terrain"[^>]*/>', "", xml)
    xml = re.sub(r'<pair[^>]*geom1="terrain"[^>]*/>', "", xml)
    xml = re.sub(r'<pair[^>]*geom2="terrain"[^>]*/>', "", xml)
    xml = re.sub(r'<contact name="[a-z_]*terrain_found"[^>]*/>', "", xml)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    d.qpos[0:3] = (0, 0, start_q[0])
    d.qpos[3:7] = yaw_quat(yaw)
    d.qpos[7:] = start_q[1]
    d.qvel[0:2] = start_vel
    mujoco.mj_forward(m, d)
    # settle on the floor
    low = min(d.geom_xpos[m.geom("left_foot").id][2], d.geom_xpos[m.geom("right_foot").id][2]) - 0.008
    d.qpos[2] -= low
    kp0 = m.actuator_gainprm[:, 0].copy()
    weak = {"fall_collapse": 0.0, "fall_trip": 0.18, "fall_forward": 0.15, "fall_backward": 0.15, "fall_sideways": 0.15}[kind]
    weak *= rng.uniform(0.7, 1.3)
    m.actuator_gainprm[:, 0] = kp0 * weak
    m.actuator_biasprm[:, 1] = -kp0 * weak
    m.dof_damping[6:] = np.maximum(m.dof_damping[6:], 1.5)
    ctrl = np.array(start_q[1])
    torso = m.body("torso_link").id
    pelvis = m.body("pelvis").id
    fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    side = np.array([-math.sin(yaw), math.cos(yaw), 0.0]) * (1 if rng.random() < 0.5 else -1)
    push = {"fall_forward": fwd, "fall_backward": -fwd, "fall_sideways": side, "fall_trip": fwd, "fall_collapse": fwd * 0.3}[kind]
    force = rng.uniform(110, 170) * (0.6 if kind == "fall_collapse" else 1.0)
    brace = pose_vec("brace", np)
    out_t, out_q = [], []
    dt = m.opt.timestep
    n = int(seconds / dt)
    lf = m.body("left_ankle_roll_link").id
    for i in range(n):
        t = i * dt
        d.xfrc_applied[:] = 0
        if t < 0.18:
            d.xfrc_applied[torso, 0:3] = push * force
        if kind == "fall_trip" and t < 0.25:
            d.xfrc_applied[lf, 0:3] = -fwd * 160.0          # the foot caught: held back while the body goes on
        if kind == "fall_collapse":
            d.xfrc_applied[pelvis, 2] = -40.0 if t < 0.6 else 0.0
        b = smooth(t / 0.5)
        d.ctrl[:] = (1 - b) * ctrl + b * (0.6 * ctrl + 0.4 * brace)
        mujoco.mj_step(m, d)
        if i % 10 == 0:                                    # 50 Hz
            out_t.append(t)
            out_q.append(d.qpos.copy())
    return np.array(out_t), np.array(out_q)


def effects(img, cond, rng, np, cv2, light_px=None):
    """CCTV look on a rendered RGB frame (uint8): night/IR, glare and flare, motion blur, noise, JPEG."""
    f = img.astype(np.float32) / 255.0
    h, w = f.shape[:2]
    if cond.get("ir"):
        g = 0.30 * f[..., 0] + 0.59 * f[..., 1] + 0.11 * f[..., 2]
        yy, xx = np.mgrid[0:h, 0:w]
        r2 = ((xx - w / 2) / (w * 0.62)) ** 2 + ((yy - h * 0.6) / (h * 0.75)) ** 2
        g = np.clip(g * 1.9 * np.exp(-0.9 * r2) + 0.03, 0, 1)            # the illuminator's hot centre, dark corners
        f = np.repeat(g[..., None], 3, axis=2)
    elif cond.get("time") == "night":
        f = f * np.array([1.0, 0.92, 0.75], np.float32)                  # sodium-ish lamps
    if cond.get("glare"):
        if light_px is None:
            light_px = (rng.uniform(0.1, 0.9) * w, rng.uniform(0.02, 0.35) * h)
        lx, ly = light_px
        yy, xx = np.mgrid[0:h, 0:w]
        d2 = ((xx - lx) ** 2 + (yy - ly) ** 2) / (0.045 * w) ** 2
        bloom = np.exp(-d2) * 0.95 + np.exp(-d2 / 12.0) * 0.22
        streak = np.exp(-((yy - ly) / (0.005 * h)) ** 2) * np.exp(-np.abs(xx - lx) / (0.2 * w)) * 0.3
        glow = (bloom + streak)[..., None] * np.array([1.0, 0.97, 0.9], np.float32)
        for k, s in ((0.45, 0.035), (0.8, 0.05), (1.25, 0.025)):          # ghosts along the line through the centre
            gx, gy = lx + (w / 2 - lx) * 2 * k, ly + (h / 2 - ly) * 2 * k
            gd = ((xx - gx) ** 2 + (yy - gy) ** 2) / (s * w) ** 2
            glow += (np.exp(-gd ** 2) * 0.12)[..., None] * np.array([0.6, 0.9, 1.0], np.float32)
        f = 1 - (1 - f) * (1 - np.clip(glow, 0, 1))                      # screen blend
        f = f * 0.88 + 0.08                                              # veiling glare: lower contrast
    if cond.get("motion_blur"):
        L = int(cond.get("blur_px", 9))
        ang = cond.get("blur_angle", 0.0)
        k = np.zeros((L, L), np.float32)
        c = (L - 1) / 2
        for i in range(L):
            x = int(round(c + (i - c) * math.cos(ang)))
            y = int(round(c + (i - c) * math.sin(ang)))
            k[y, x] = 1
        f = cv2.filter2D(f, -1, k / k.sum())
    s = cond.get("noise", 0.0)
    if s > 0:
        lum = f.mean(axis=2, keepdims=True)
        f = f + rng.normal(0, 1, f.shape[:2] + (1 if cond.get("ir") else 3,)).astype(np.float32) * s * (0.5 + np.sqrt(lum + 1e-3))
    out = (np.clip(f, 0, 1) * 255).astype(np.uint8)
    q = int(cond.get("jpeg_quality", 85))
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return buf.tobytes()


def weather(f8, cond, rng, np, cv2, depth=None):
    """Haze (from depth) and raindrops on the lens, on the rendered RGB frame (before the CCTV look)."""
    f = f8.astype(np.float32) / 255.0
    h, w = f.shape[:2]
    if cond.get("weather") == "haze":
        vis = cond.get("visibility_m", 25.0)
        dz = depth if depth is not None else np.full((h, w), 15.0, np.float32)
        t = np.exp(-np.clip(dz, 0, 200) / vis)[..., None]
        f = f * t + (1 - t) * np.array([0.72, 0.73, 0.75], np.float32) * (0.35 if cond.get("time") == "night" else 1.0)
    if cond.get("weather") == "rain_on_lens":
        blur = cv2.GaussianBlur(f, (0, 0), 6)
        for _ in range(int(rng.integers(15, 45))):
            x, y, r = int(rng.integers(0, w)), int(rng.integers(0, h)), int(rng.integers(4, 18))
            mask = np.zeros((h, w), np.float32)
            cv2.circle(mask, (x, y), r, 1.0, -1)
            mask = cv2.GaussianBlur(mask, (0, 0), r * 0.35)[..., None]
            f = f * (1 - mask) + blur * mask * 1.08
    return (np.clip(f, 0, 1) * 255).astype(np.uint8)


# ───────────────────────────────────────── environments ────────────────────────────────────────────────────────
def env_layout(name, E):
    """(boxes, hall, floor colour, extra geoms xml, kind) of an environment of the catalog."""
    if E.get("builtin") == "spot_warehouse":
        return warehouse_boxes(), dict(HALL), (0.46, 0.47, 0.47), "indoor"
    sx, sy = (E.get("size") or [30, 20])[:2]
    hall = {"x0": -sx / 2, "x1": sx / 2, "y0": -sy / 2, "y1": sy / 2, "height": 0.0 if "parking" in name else 4.0}
    boxes = [tuple(b[:6]) + (str(b[6]) if len(b) > 6 else "block",) for b in (E.get("boxes") or [])]
    for row in E.get("rows_of_cars") or []:
        x = float(row["x0"])
        k = 0
        while x + 2.4 < float(row["x1"]):
            if (k * 37 + int(row["y"] * 7)) % 10 > 2:          # some places empty
                boxes.append((x + 0.15, x + 2.15, row["y"] - 2.2, row["y"] + 2.2, 0.0, 1.1, "car%d" % (k % 6)))
                boxes.append((x + 0.35, x + 1.95, row["y"] - 1.2, row["y"] + 1.0, 1.1, 1.55, "carroof%d" % (k % 6)))
            x += 2.6
            k += 1
    fl = (E.get("floor") or {}).get("color") or [0.45, 0.45, 0.45]
    return boxes, hall, tuple(fl), "outdoor" if "parking" in name or E.get("outdoor") else "indoor"


KIND_COLORS = dict(COLORS)
KIND_COLORS.update({"curb": (0.6, 0.6, 0.58), "building": (0.62, 0.58, 0.52), "pole": (0.35, 0.36, 0.38), "glass": (0.55, 0.68, 0.75),
                    "desk": (0.42, 0.3, 0.2), "pillar": (0.82, 0.8, 0.76), "seating": (0.25, 0.27, 0.32), "gates": (0.5, 0.5, 0.55),
                    "block": (0.6, 0.6, 0.6)})
CAR_COLORS = [(0.75, 0.75, 0.78), (0.1, 0.1, 0.12), (0.55, 0.05, 0.06), (0.15, 0.25, 0.5), (0.92, 0.92, 0.92), (0.35, 0.36, 0.38)]


def kind_color(kind):
    if kind.startswith("car"):
        return CAR_COLORS[int(re.sub(r"\D", "", kind) or 0) % 6] if not kind.startswith("carroof") else (0.12, 0.14, 0.17)
    return KIND_COLORS.get(kind, (0.6, 0.6, 0.6))


def env_lights(kind, name, tod, hall, E):
    L = []
    if kind == "outdoor":
        if tod == "day":
            L.append('<light directional="true" pos="0 0 40" dir="-0.4 -0.3 -1" diffuse="0.9 0.88 0.82" specular="0.2 0.2 0.2" ambient="0.45 0.46 0.5" castshadow="true" />')
        elif tod == "dusk":
            L.append('<light directional="true" pos="0 0 40" dir="0.6 -0.5 -0.4" diffuse="0.5 0.36 0.25" specular="0 0 0" ambient="0.2 0.2 0.25" castshadow="true" />')
        else:
            L.append('<light directional="true" pos="0 0 40" dir="0 0 -1" diffuse="0.03 0.03 0.05" specular="0 0 0" ambient="0.03 0.03 0.05" castshadow="false" />')
        lamp = 0.0 if tod == "day" else 0.9
        poles = [((b[0] + b[1]) / 2, (b[2] + b[3]) / 2, b[5]) for b in (E.get("boxes") or []) if len(b) > 6 and b[6] == "pole"][:4]
        for (x, y, z) in poles:
            if lamp:
                L.append('<light pos="%g %g %g" dir="0 0 -1" cutoff="60" exponent="3" attenuation="1 0.03 0.004" diffuse="%g %g %g" specular="0 0 0" castshadow="true" />' % (
                    x, y, z, lamp, lamp * 0.85, lamp * 0.6))
        return L
    if tod == "day":          # (skylights: a sky light that the roof does not shadow)
        L.append('<light directional="true" pos="0 0 30" dir="-0.3 -0.2 -1" diffuse="0.55 0.55 0.52" specular="0.1 0.1 0.1" ambient="0.55 0.55 0.55" castshadow="false" />')
    elif tod == "dusk":
        L.append('<light directional="true" pos="0 0 30" dir="0.5 -0.4 -0.6" diffuse="0.4 0.33 0.27" specular="0 0 0" ambient="0.24 0.23 0.24" castshadow="true" />')
    else:
        L.append('<light directional="true" pos="0 0 30" dir="0 0 -1" diffuse="0.04 0.04 0.05" specular="0 0 0" ambient="0.05 0.05 0.06" castshadow="false" />')
    lamp = 0.8 if tod != "day" else 0.45
    H = hall.get("height") or 4.0
    xs = [hall["x0"] + (hall["x1"] - hall["x0"]) * f for f in (0.25, 0.75)]
    ys = [hall["y0"] + (hall["y1"] - hall["y0"]) * f for f in (0.3, 0.7)]
    for x in xs:
        for y in ys:
            L.append('<light pos="%g %g %g" dir="0 0 -1" cutoff="65" exponent="3" attenuation="1 0.015 0.0015" diffuse="%g %g %g" specular="0 0 0" castshadow="%s" />' % (
                x, y, H - 0.3, lamp, lamp * 0.96, lamp * 0.88, "true" if tod != "day" else "false"))
    return L


# ───────────────────────────────────────── props ───────────────────────────────────────────────────────────────
def prop_xml(i, kind, spec, col, rng):
    """A mocap body with the prop's geoms (named prop<i>_*). Flames and plumes are animated through their geoms."""
    sh = spec.get("shape", "box")
    sz = list(spec.get("size") or [0.4, 0.3, 0.3])
    g = []
    mat = ""
    if spec.get("emissive"):
        mat = ' material="emit"'
    elif spec.get("glossy"):
        mat = ' material="gloss"'
    a = float(np.mean(spec["alpha"])) if spec.get("alpha") else 1.0
    C = rgb(col)
    if sh == "box":
        sx, sy, sz_ = (sz + [0.3, 0.3])[:3]
        g.append('<geom name="prop%d_b" type="box" size="%g %g %g" pos="0 0 %g" rgba="%s 1" />' % (i, sx / 2, sy / 2, sz_ / 2, sz_ / 2, C))
        if spec.get("handle"):
            g.append('<geom name="prop%d_h" type="capsule" size="0.012" fromto="%g 0 %g %g 0 %g" rgba="0.05 0.05 0.05 1" />' % (i, -sx / 4, sz_ + 0.04, sx / 4, sz_ + 0.04))
        if spec.get("wheels"):
            for s_ in (-1, 1):
                g.append('<geom name="prop%d_w%d" type="cylinder" size="0.025 0.012" pos="%g %g 0.02" euler="1.5708 0 0" rgba="0.05 0.05 0.05 1" />' % (i, s_ + 1, s_ * sx / 3, -sy / 2))
    elif sh == "forklift":
        L, W, Hh = (sz + [2.4, 1.2, 2.2])[:3]
        g += ['<geom name="prop%d_body" type="box" size="%g %g 0.45" pos="%g 0 0.6" rgba="%s 1" />' % (i, L * 0.32, W / 2, -L * 0.05, C),
              '<geom name="prop%d_cw" type="box" size="0.25 %g 0.4" pos="%g 0 0.75" rgba="0.15 0.15 0.15 1" />' % (i, W / 2 - 0.02, -L * 0.37),
              '<geom name="prop%d_roof" type="box" size="%g %g 0.03" pos="%g 0 %g" rgba="0.12 0.12 0.12 1" />' % (i, L * 0.25, W / 2, -L * 0.05, Hh)]
        for sx_ in (-1, 1):
            for sy_ in (-1, 1):
                g.append('<geom name="prop%d_post%d%d" type="capsule" size="0.03" fromto="%g %g 1.05 %g %g %g" rgba="0.12 0.12 0.12 1" />' % (
                    i, sx_ + 1, sy_ + 1, -L * 0.05 + sx_ * L * 0.22, sy_ * (W / 2 - 0.05), -L * 0.05 + sx_ * L * 0.22, sy_ * (W / 2 - 0.05), Hh))
                g.append('<geom name="prop%d_wheel%d%d" type="cylinder" size="0.26 0.1" pos="%g %g 0.26" euler="1.5708 0 0" rgba="0.05 0.05 0.05 1" />' % (
                    i, sx_ + 1, sy_ + 1, sx_ * L * 0.25, sy_ * (W / 2 - 0.1)))
        for sy_ in (-1, 1):
            g.append('<geom name="prop%d_mast%d" type="box" size="0.05 0.06 %g" pos="%g %g %g" rgba="0.2 0.2 0.2 1" />' % (i, sy_ + 1, Hh * 0.55, L * 0.3, sy_ * 0.3, Hh * 0.55))
            g.append('<geom name="prop%d_fork%d" type="box" size="0.55 0.05 0.025" pos="%g %g 0.12" rgba="0.3 0.3 0.3 1" />' % (i, sy_ + 1, L * 0.3 + 0.6, sy_ * 0.3))
        if rng.random() < 0.6:
            g.append('<geom name="prop%d_load" type="box" size="0.55 0.5 0.45" pos="%g 0 0.62" rgba="0.7 0.55 0.35 1" />' % (i, L * 0.3 + 0.6))
    elif sh == "flames":
        r, hgt = (sz + [0.6, 1.4])[:2]
        for j in range(7):
            g.append('<geom name="prop%d_f%d" type="ellipsoid" size="%g %g %g" pos="0 0 %g" rgba="%s 0.85" contype="0" conaffinity="0"%s />' % (
                i, j, r * 0.4, r * 0.4, hgt * 0.3, hgt * 0.25, C, mat))
        g.append('<geom name="prop%d_base" type="cylinder" size="%g 0.08" pos="0 0 0.08" rgba="0.15 0.1 0.06 1" />' % (i, r * 0.6))
    elif sh == "plume":
        r, hgt = (sz + [1.0, 2.5])[:2]
        for j in range(9):
            g.append('<geom name="prop%d_s%d" type="sphere" size="%g" pos="0 0 %g" rgba="%s %.3f" contype="0" conaffinity="0" />' % (
                i, j, r * 0.3, hgt * j / 9, C, a))
    elif sh == "lamp":
        r = sz[0]
        g.append('<geom name="prop%d_lamp" type="sphere" size="%g" pos="0 0 2.6" rgba="%s 1"%s />' % (i, r, C, mat))
        g.append('<geom name="prop%d_pole" type="cylinder" size="0.03 1.3" pos="0 0 1.3" rgba="0.25 0.25 0.25 1" />' % i)
    elif sh == "puddle":
        rx, ry = (sz + [1.2, 0.8])[:2]
        for j in range(5):
            ox, oy = rng.uniform(-0.3, 0.3) * rx, rng.uniform(-0.3, 0.3) * ry
            g.append('<geom name="prop%d_p%d" type="ellipsoid" size="%g %g 0.004" pos="%g %g 0.004" euler="0 0 %g" rgba="%s %.3f" contype="0" conaffinity="0"%s />' % (
                i, j, rx * rng.uniform(0.25, 0.5), ry * rng.uniform(0.25, 0.5), ox, oy, rng.uniform(0, 3.14), C, a, mat))
    return '<body name="prop%d" mocap="true" pos="0 0 -20">%s</body>' % (i, "".join(g))




# ───────────────────────────────────────── the floor: where things can stand, what each camera sees ────────────
class Floor:
    def __init__(self, mujoco, m, d, cams, boxes, hall, fovy):
        res = 0.25
        xs = np.arange(hall["x0"] + 0.6, hall["x1"] - 0.6, res)
        ys = np.arange(hall["y0"] + 0.6, hall["y1"] - 0.6, res)
        X, Y = np.meshgrid(xs, ys)
        free = np.ones(X.shape, bool)
        for (x0, x1, y0, y1, z0, z1, kind) in boxes:
            if z0 > 0.5 or kind == "door":
                continue
            free &= ~((X > x0 - 0.45) & (X < x1 + 0.45) & (Y > y0 - 0.45) & (Y < y1 + 0.45))
        self.pts = np.stack([X[free], Y[free]], 1)
        self.visible = {}
        geomgroup = np.array([1, 0, 0, 0, 0, 0], np.uint8)
        gid = np.zeros(1, np.int32)
        for c in cams:
            P = np.array(c["p"])
            right, up = np.array(c["xyaxes"][:3]), np.array(c["xyaxes"][3:])
            fwd = np.cross(up, right)
            th = math.tan(math.radians(fovy / 2))
            ok = []
            for (x, y) in self.pts[:: max(1, len(self.pts) // 6000)]:
                good = True
                for z in (0.3, 1.0):
                    v = np.array([x, y, z]) - P
                    dist = np.linalg.norm(v)
                    zc = v @ fwd
                    if zc <= 0 or dist < 3.0 or dist > 16.0:
                        good = False
                        break
                    if abs((v @ right) / zc) > th * 16 / 9 * 0.85 or abs((v @ up) / zc) > th * 0.85:
                        good = False
                        break
                    hit = mujoco.mj_ray(m, d, P, v / dist, geomgroup, 1, -1, gid)
                    if 0 <= hit < dist - 0.4:
                        good = False
                        break
                if good:
                    ok.append((x, y))
            self.visible[c["name"]] = np.array(ok) if ok else np.zeros((0, 2))

    def free_at(self, x, y):
        return bool(np.min(np.abs(self.pts[:, 0] - x) + np.abs(self.pts[:, 1] - y)) < 0.2)

    def path_speed(self, x, y, yaw, speed, T):
        for s in (speed, speed * 0.6, speed * 0.3, 0.0):
            if all(self.free_at(x + math.cos(yaw) * s * T * k / 8, y + math.sin(yaw) * s * T * k / 8) for k in range(1, 9)):
                return s
        return 0.0


def in_poly(x, y, poly):
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1:
            inside = not inside
    return inside


def look_xyaxes(pos, look):
    f = np.array(look, float) - np.array(pos, float)
    f /= np.linalg.norm(f)
    right = np.cross(f, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, f)
    return list(right) + list(up)


# ───────────────────────────────────────── a person's motion over a clip ───────────────────────────────────────
class Actor:
    def __init__(self, plan):
        self.p = plan
        self.fall = None

    def kin(self, t):
        p = self.p
        act, at, spd = p["action"], p["at"], p["speed"]
        if act.startswith("pose:") or act.startswith("fall:"):
            moving_until = at
        elif act in ("leave_object",):
            moving_until = 1e9
        elif act in ("stay_with_object", "stand"):
            moving_until = at
        else:
            moving_until = 1e9
        path = p.get("path")
        if path:                                       # waypoints (enter_zone, loiter): walk them in turn
            x, y, yaw = self._along(path, spd, min(t, moving_until))
        else:
            tw = min(t, moving_until)
            yaw = p["yaw"]
            if act == "leave_object" and t > at:       # turns away after putting it down
                d1 = spd * at
                yaw2 = yaw + p.get("turn", math.pi * 0.6)
                x = p["x"] + math.cos(yaw) * d1 + math.cos(yaw2) * spd * (t - at - 0.8) * (t > at + 0.8)
                y = p["y"] + math.sin(yaw) * d1 + math.sin(yaw2) * spd * (t - at - 0.8) * (t > at + 0.8)
                yaw = yaw2 if t > at + 0.4 else yaw
            else:
                x = p["x"] + math.cos(yaw) * spd * tw
                y = p["y"] + math.sin(yaw) * spd * tw
        phase = 2 * math.pi * 1.7 * t * (max(spd, 0.3) / 1.2) + p["phase0"]
        carry = act == "carry_box"
        walking = spd > 0.05 and t < moving_until and not (act == "leave_object" and at < t < at + 0.8)
        q = walk_vec(phase, np, carry) if walking else pose_vec("carry" if carry else "stand", np)
        if act.startswith("pose:") and t >= at:
            k = smooth((t - at) / 0.9)
            back = p.get("back_at")
            if back is not None and t > back:
                k = 1.0 - smooth((t - back) / 0.9)
            q = (1 - k) * q + k * pose_vec(act[5:], np)
        if act == "leave_object" and at <= t < at + 0.8:
            k = math.sin(math.pi * (t - at) / 0.8)
            q = (1 - k) * q + k * pose_vec("bend" if "bend" in POSES else "stand", np)
        return q, x, y, yaw, phase

    @staticmethod
    def _along(path, spd, t):
        dist = spd * t
        for i in range(len(path) - 1):
            (x1, y1), (x2, y2) = path[i], path[i + 1]
            L = math.hypot(x2 - x1, y2 - y1)
            yaw = math.atan2(y2 - y1, x2 - x1)
            if dist <= L or i == len(path) - 2:
                f = min(1.0, dist / max(L, 1e-6))
                return x1 + (x2 - x1) * f, y1 + (y2 - y1) * f, yaw
            dist -= L
        return path[-1][0], path[-1][1], 0.0


# ───────────────────────────────────────── the `when` conditions of the classes ────────────────────────────────
def compile_when(expr):
    if not str(expr or "").strip():
        return None
    import ast
    tree = ast.parse(str(expr), mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Attribute, ast.Subscript, ast.Lambda, ast.ListComp, ast.DictComp, ast.GeneratorExp)):
            raise ValueError("`when` %r: only names, numbers, comparisons and wears() are allowed" % expr)
    return compile(tree, "<when>", "eval")


def holds(code, state):
    if code is None:
        return True
    try:
        return bool(eval(code, {"__builtins__": {}}, state))
    except Exception:
        return False


# ───────────────────────────────────────── planning the clips ──────────────────────────────────────────────────
def draw_conditions(rng, R, kind):
    tod = pick(rng, R.get("time_of_day") or {"day": 0.5, "night": 0.5})
    wx = pick(rng, R.get("weather") or {"clear": 1.0})
    if kind == "indoor" and wx == "rain_on_lens":
        wx = "clear"
    nz = R.get("noise") or [0.0, 0.04]
    jq = R.get("jpeg_quality") or [35, 92]
    fov = R.get("camera_fov_deg") or [40, 52]
    c = {"time": tod, "ir": tod == "night" and rng.random() < float(R.get("night_ir", 0.75)), "weather": wx,
         "glare": rng.random() < float(R.get("glare", 0.25)), "motion_blur": rng.random() < float(R.get("motion_blur", 0.3)),
         "noise": float(rng.uniform(float(nz[0]), float(nz[1]))), "jpeg_quality": int(rng.integers(int(jq[0]), int(jq[1]) + 1)),
         "fovy": float(rng.uniform(float(fov[0]), float(fov[1])))}
    if wx == "haze":
        c["visibility_m"] = float(rng.uniform(12, 40))
    if c["motion_blur"]:
        c["blur_px"] = int(rng.integers(5, 15))
        c["blur_angle"] = float(rng.uniform(0, math.pi))
    return c


def attire_for(rng, A, probs, overrides):
    """Which attire a person wears: each item by its probability (overrides win), one per body part."""
    pr = dict(probs)
    pr.update(overrides or {})
    worn, parts = [], set()
    order = sorted(pr, key=lambda k: -float(pr[k]))
    for name in order:
        spec = A.get(name)
        if not spec or rng.random() >= float(pr[name]):
            continue
        if spec.get("part") in parts:
            continue
        parts.add(spec.get("part"))
        cols = spec.get("colors") or [[0.5, 0.5, 0.5]]
        worn.append((name, spec, tuple(cols[int(rng.integers(0, len(cols)))])))
    return worn


def plan_clips(cat, rng, mode, frames_per_event, env_filter, shown):
    """Yields (event, sample, scenario, environment, seconds, cameras 'all' or 'one') until each detector event has
    `frames_per_event` frames that show its positives, and as many that show its hard negatives (`shown` is counted by
    the caller); a few long one-camera clips for each rule event. At most 4 times the clips first estimated."""
    jobs = []
    for ev in cat["events"]:
        rec = ev.get("recipe") or {}
        envs = [e for e in (rec.get("environments") or list(cat["environments"])) if e in cat["environments"]]
        if env_filter:
            envs = [e for e in envs if e == env_filter] or envs
        if not envs:
            continue
        secs = float(rec.get("clip_seconds") or cat["defaults"].get("clip_seconds", 6))
        if ev["kind"] == "rule":
            if mode == "generate":
                for sample in ("positives", "hard_negatives"):
                    for it in (rec.get(sample) or [])[:2]:
                        for k in range(2):
                            jobs.append(("rule", ev, "rule_eval_" + ("pos" if sample == "positives" else "neg"), [it], envs, secs, 1))
            continue
        for sample in ("positives", "hard_negatives"):
            items = rec.get(sample) or []
            if items:
                jobs.append(("det", ev, "positive" if sample == "positives" else "hard_negative", items, envs, secs, frames_per_event))
    if mode != "generate":
        j = jobs[0]
        yield (j[1], j[2], j[3][0], j[4][int(rng.integers(0, len(j[4])))], j[5], "all")
        return
    for kind, ev, sample, items, envs, secs, target in jobs:
        if kind == "rule":
            yield (ev, sample, items[0], envs[int(rng.integers(0, len(envs)))], secs, "one")
            continue
        n_cams = np.mean([len(cat["environments"][e].get("cameras") or []) for e in envs])
        cap = 4 * max(1, int(math.ceil(target / max(1.0, secs * FPS_LABEL * n_cams * 0.5))))
        made = 0
        while shown.get((ev["name"], sample), 0) < target and made < cap:
            it = items[pick(rng, {i: float(x.get("weight", 1)) for i, x in enumerate(items)})]
            made += 1
            yield (ev, sample, it, envs[int(rng.integers(0, len(envs)))], secs, "all")


# ───────────────────────────────────────── the block ─────────────────────────────────────────────────────────────
def run(ctx):
    t0 = time.time()
    p = ctx.params
    if os.name != "nt" and not os.environ.get("DISPLAY"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    import cv2

    cat = None
    for f in ctx.inputs.get("catalog", []) or []:
        if f.name.endswith("catalog.json"):
            cat = f.read_json()
    if not cat:
        raise ValueError("Wire the Event catalog block's catalog output (catalog.json) into Catalog.")
    plan = {}
    for f in ctx.inputs.get("plan", []) or []:
        try:
            plan.update(f.read_json())
        except Exception:
            pass
    mode = "preview" if str(p.get("mode") or "").lower().startswith("preview") else "generate"
    source = str(plan.get("source") or p.get("source") or "render")
    if mode == "generate" and source not in ("render", "both"):
        ctx.log("Source is %s: no rendered clips this run." % source)
        ctx.write_text("frames", "meta/render.jsonl", "")
        ctx.write_json("metrics", "render_metrics.json", {"source": "render", "frames": 0, "skipped": True})
        return {"frames": 0, "skipped": True}
    frames_per_event = int(float(plan.get("frames_per_event") or p.get("frames_per_event") or cat["defaults"].get("frames_per_event", 1500))
                           * float(plan.get("scale") or 1.0))
    seed = int(plan.get("seed") or p.get("seed") or 1)
    W, H = int(p.get("width") or 960), int(p.get("height") or 540)
    min_px = int(p.get("min_pixels") or 120)
    rng = np.random.default_rng(seed)
    POSES.update({k: v for k, v in (cat.get("poses") or {}).items()})
    A, PR = cat.get("attire") or {}, cat.get("props") or {}
    classes = cat["classes"]
    WHEN = {c["id"]: compile_when(c.get("when")) for c in classes}
    pose_classes = {c["id"] for c in classes if c["task"] == "pose"}
    base_attire = {}
    for ev in cat["events"]:
        for k_, v_ in (((ev.get("recipe") or {}).get("actors") or {}).get("attire") or {}).items():
            base_attire[k_] = max(base_attire.get(k_, 0.0), float(v_))
    labelled_props = {str(c["from"])[5:] for c in classes if str(c.get("from", "")).startswith("prop:")}
    clutter_kinds = [k for k, v in PR.items() if (v or {}).get("shape") == "box" and k not in labelled_props]
    env_filter = str(p.get("environment") or "").strip() if mode == "preview" else ""
    if mode == "preview" and env_filter and env_filter not in cat["environments"]:
        raise ValueError("Environment %s is not in the catalog (%s)." % (env_filter, ", ".join(cat["environments"])))
    shown = {}
    clips = plan_clips(cat, rng, mode, frames_per_event, env_filter, shown)
    n_jobs = sum(1 for ev in cat["events"] for s in ("positives", "hard_negatives") if (ev.get("recipe") or {}).get(s))
    ctx.log("Catalog %s: %s; %d classes; %d x %d; %d frames showing each event's positives and as many its hard negatives." % (
        cat.get("version"), ", ".join(cat["selected"]), len(classes), W, H, frames_per_event))
    n_clips = 0

    meta, previews, counts, gallery = [], 0, {c["name"]: 0 for c in classes}, []
    n_frames = 0
    floors = {}
    top = None
    rend = segr = depr = None
    for ci, (ev, sample, item, env_name, secs, cam_mode) in enumerate(clips):
        n_clips += 1
        E = cat["environments"][env_name]
        boxes, hall, floor_rgb, kind = env_layout(env_name, E)
        R = dict(cat["defaults"].get("randomization") or {})
        R.update((ev.get("recipe") or {}).get("randomization") or {})
        cond = draw_conditions(rng, R, kind)
        if cond["glare"]:
            cond["glare_px"] = (float(rng.uniform(0.1, 0.9)) * W, float(rng.uniform(0.02, 0.35)) * H)
        if mode == "preview":
            cond.update({"time": "day", "ir": False, "weather": "clear", "glare": False, "motion_blur": False, "noise": 0.01, "jpeg_quality": 85, "fovy": 46.0})
        fovy = cond["fovy"]
        hj, tj = float(R.get("camera_height", 0.1)), float(R.get("camera_tilt", 0.1))
        cams = []
        for c in E["cameras"]:
            pos = np.array(c["pos"], float)
            look = np.array(c["look"], float)
            if mode == "generate":
                pos[2] *= 1 + rng.uniform(-hj, hj)
            v = look - pos
            hd = np.linalg.norm(v[:2])
            tilt = math.atan2(-v[2], hd) * (1 + (rng.uniform(-tj, tj) if mode == "generate" else 0.0))
            look = pos + np.array([v[0] / hd, v[1] / hd, -math.tan(tilt)]) * hd
            cams.append({"name": c["name"], "label": c.get("label", c["name"]), "p": pos.tolist(), "xyaxes": look_xyaxes(pos, look),
                         "height_m": round(float(pos[2]), 2), "tilt_deg": round(math.degrees(tilt), 1)})
        # people
        lo, hi = (R.get("people") or [1, 4])[:2]
        crowd = rng.random() < float(R.get("crowd_share", 0.2))
        n_people = int(rng.integers(5, 9)) if crowd else int(rng.integers(int(lo), int(hi) + 1))
        act = str(item.get("action") or "none")
        if act == "none":
            n_people = max(0, n_people - 1) if rng.random() < 0.5 else 0
        people = []
        for k in range(max(n_people, 1 if act != "none" else 0)):
            worn = attire_for(rng, A, base_attire, item.get("attire") if k == 0 else None)
            shirt = tuple(float(v) for v in rng.uniform(0.05, 0.95, 3))
            people.append({"worn": worn, "shirt": shirt, "sleeves": float(rng.random()), "pants": tuple(float(v) for v in rng.uniform(0.05, 0.4, 3)),
                           "skin": tuple(float(v) for v in (np.array([0.93, 0.76, 0.62]) * rng.uniform(0.45, 1.05))),
                           "hair": tuple(float(v) for v in rng.uniform(0.02, 0.35, 3))})
        # props: the scenario's spawns, then clutter
        spawn = list(item.get("spawn") or [])
        n_clutter = int(rng.integers(int((R.get("clutter") or [0, 4])[0]), int((R.get("clutter") or [0, 4])[1]) + 1)) if clutter_kinds else 0
        props = [{"kind": s, "spec": PR[s], "owned": (act in ("leave_object", "stay_with_object") and s in ("bag", "suitcase") or
                                                       (act in ("leave_object", "stay_with_object") and PR[s].get("shape") == "box" and j == 0))}
                 for j, s in enumerate(spawn) if s in PR]
        props += [{"kind": clutter_kinds[int(rng.integers(0, len(clutter_kinds)))], "clutter": True, "owned": False} for _ in range(n_clutter)]
        for pr in props:
            pr["spec"] = PR[pr["kind"]]
            cols = pr["spec"].get("colors") or [[0.5, 0.5, 0.5]]
            pr["color"] = tuple(cols[int(rng.integers(0, len(cols)))])
        # the model of the clip
        lights = env_lights(kind, env_name, cond["time"], hall, E)
        for j, pr in enumerate(props):
            if pr["spec"].get("light"):
                lights.append('<light name="plight%d" pos="0 0 -20" dir="0 0 -1" cutoff="80" exponent="1" attenuation="1 0.1 0.05" diffuse="%s" specular="0 0 0" castshadow="false" />' % (
                    j, rgb(pr["spec"]["light"])))
        if cond["ir"]:
            for c in cams:
                fwd = np.cross(np.array(c["xyaxes"][3:]), np.array(c["xyaxes"][:3]))
                lights.append('<light name="ir_%s" pos="%g %g %g" dir="%g %g %g" cutoff="50" exponent="2" attenuation="1 0.05 0.004" diffuse="1.3 1.3 1.3" specular="0 0 0" castshadow="false" />' % (
                    c["name"], c["p"][0], c["p"][1], c["p"][2] - 0.1, fwd[0], fwd[1], fwd[2]))
        xml = ['<mujoco model="cctv"><compiler angle="radian" /><option timestep="0.002" />',
               '<visual><global offwidth="%d" offheight="%d" fovy="%g" /><quality shadowsize="2048" />'
               '<headlight ambient="0 0 0" diffuse="0 0 0" specular="0 0 0" /><map znear="0.02" zfar="150" /></visual>' % (W, H, fovy),
               G1_XML[G1_XML.index("<default>"):G1_XML.index("<asset>")],
               '<asset><texture name="floor" type="2d" builtin="checker" rgb1="%s" rgb2="%s" width="512" height="512" />'
               '<material name="floor" texture="floor" texrepeat="%d %d" reflectance="0.04" />'
               '<material name="silver" rgba="0.7 0.7 0.7 1" /><material name="black" rgba="0.2 0.2 0.2 1" />'
               '%s<material name="emit" emission="1" specular="0" /><material name="gloss" specular="1" shininess="1" reflectance="0.3" /></asset>' % (
                   rgb(floor_rgb), rgb(np.array(floor_rgb) * 0.95), int((hall["x1"] - hall["x0"]) / 1.0), int((hall["y1"] - hall["y0"]) / 1.0),
                   ('<texture name="sky" type="skybox" builtin="gradient" rgb1="%s" rgb2="%s" width="256" height="256" />' % (
                       {"day": "0.45 0.62 0.86", "dusk": "0.35 0.3 0.45"}.get(cond["time"], "0.01 0.015 0.03"),
                       {"day": "0.88 0.9 0.94", "dusk": "0.85 0.5 0.3"}.get(cond["time"], "0.04 0.05 0.08")) if kind == "outdoor" else "")),
               "<worldbody>",
               '<geom name="floor" type="plane" size="%g %g 0.1" pos="%g %g 0" material="floor" group="0" />' % (
                   (hall["x1"] - hall["x0"]) / 2 + 30, (hall["y1"] - hall["y0"]) / 2 + 30, (hall["x0"] + hall["x1"]) / 2, (hall["y0"] + hall["y1"]) / 2)]
        if E.get("builtin") == "spot_warehouse":
            for y in (5.0, 11.2, 17.2):
                for s_ in (-1.75, 1.75):
                    xml.append('<geom type="box" size="12.5 0.05 0.002" pos="12.8 %g 0.002" rgba="0.9 0.75 0.1 1" contype="0" conaffinity="0" group="0" />' % (y + s_))
        if (E.get("floor") or {}).get("lines") == "parking":
            for row in E.get("rows_of_cars") or []:
                x = float(row["x0"])
                while x < float(row["x1"]):
                    xml.append('<geom type="box" size="0.05 2.4 0.002" pos="%g %g 0.002" rgba="0.92 0.92 0.9 1" contype="0" conaffinity="0" group="0" />' % (x, row["y"]))
                    x += 2.6
        for i, (x0, x1, y0, y1, z0, z1, kd) in enumerate(boxes):
            c_ = kind_color(kd)
            alpha = 0.35 if kd == "glass" else 1.0
            xml.append('<geom name="w%d" type="box" size="%g %g %g" pos="%g %g %g" rgba="%s %g" contype="0" conaffinity="0" group="0" />' % (
                i, (x1 - x0) / 2, (y1 - y0) / 2, max(0.005, (z1 - z0) / 2), (x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2, rgb(c_), alpha))
        if kind == "indoor" and hall.get("height"):
            xml.append('<geom type="box" size="%g %g 0.05" pos="%g %g %g" rgba="0.18 0.19 0.21 1" contype="0" conaffinity="0" group="0" />' % (
                (hall["x1"] - hall["x0"]) / 2 + 0.5, (hall["y1"] - hall["y0"]) / 2 + 0.5, (hall["x0"] + hall["x1"]) / 2, (hall["y0"] + hall["y1"]) / 2, hall["height"]))
        xml += lights
        for c in cams:
            xml.append('<camera name="%s" pos="%g %g %g" xyaxes="%s" fovy="%g" />' % (c["name"], *c["p"], " ".join("%.5f" % v for v in c["xyaxes"]), fovy))
        for k, pp in enumerate(people):
            body = person_xml(G1_XML, k, None, None, None, None)
            ins = body.index('<body name="p%d_torso_link">' % k) + len('<body name="p%d_torso_link">' % k)
            xml.append(body[:ins] + attire_xml(k, pp["worn"]) + body[ins:])
        for j, pr in enumerate(props):
            xml.append(prop_xml(j, pr["kind"], pr["spec"], pr["color"], rng))
        xml.append('<body name="carried" mocap="true" pos="0 0 -20"><geom name="carried_box" type="box" size="0.2 0.16 0.14" rgba="0.7 0.55 0.35 1" contype="0" conaffinity="0" /></body>')
        xml.append("</worldbody></mujoco>")
        m = mujoco.MjModel.from_xml_string("".join(xml))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        fkey = env_name
        if fkey not in floors:
            floors[fkey] = Floor(mujoco, m, d, cams, boxes, hall, fovy)
        fl = floors[fkey]
        # colours and geom ownership
        gids, head_g, torso_g = [], [], []
        for k, pp in enumerate(people):
            g = colour_person(m, k, pp["shirt"] + (pp["sleeves"],), pp["pants"], pp["skin"], pp["hair"], mujoco)
            for a_ in g:                                    # attire keeps its own colour
                nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, a_) or ""
                if "_att_" in nm:
                    for (wn, spec, col) in pp["worn"]:
                        if ("_att_head_%s" % wn) in nm or ("_att_torso_%s" % wn) in nm:
                            m.geom_rgba[a_][:3] = (spec["stripes"] if "stripe" in nm and spec.get("stripes") else col)[:3]
            gids.append(g)
            names_ = {a_: (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, a_) or "") for a_ in g}
            head_g.append([a_ for a_ in g if "head" in names_[a_] or "neck" in names_[a_]])
            torso_g.append([a_ for a_ in g if any(s_ in names_[a_] for s_ in ("torso", "chest", "att_torso"))])
        prop_g = []
        for j in range(len(props)):
            prop_g.append([i for i in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("prop%d_" % j)])
        qadr = [m.jnt_qposadr[m.joint("p%d_root" % k).id] for k in range(len(people))]
        headc = [m.geom("p%d_head_col" % k).id for k in range(len(people))]
        torso_b = [m.body("p%d_torso_link" % k).id for k in range(len(people))]
        pelvis_b = [m.body("p%d_pelvis" % k).id for k in range(len(people))]
        prop_mocap = [m.body("prop%d" % j).mocapid[0] for j in range(len(props))]
        carried_mocap = m.body("carried").mocapid[0]
        plight = {j: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_LIGHT, "plight%d" % j) for j in range(len(props))}
        kp_body = [{kn: m.body("p%d_%s" % (k, bn)).id for kn, bn in KPT_BODY.items()} for k in range(len(people))]
        trans = {j for j, pr in enumerate(props) if pr["spec"].get("alpha")}
        trans_g = [g_ for j in trans for g_ in prop_g[j]]
        trans_a = {g_: float(m.geom_rgba[g_][3]) for g_ in trans_g}
        base_size = m.geom_size.copy()
        base_pos = m.geom_pos.copy()
        # where things go: the main camera of the clip, the actor in what it sees
        cam_main = cams[int(rng.integers(0, len(cams)))]
        pool = fl.visible.get(cam_main["name"])
        if pool is None or len(pool) < 5:
            pool = fl.pts
        zones = E.get("zones") or {}

        def rand_pt(pl=None):
            pl = pool if pl is None else pl
            x, y = pl[int(rng.integers(0, len(pl)))]
            return float(x), float(y)
        timing = (ev.get("recipe") or {}).get("timing") or {}
        at_lo, at_hi = (timing.get("at") or [1.0, min(3.0, secs * 0.5)])[:2]
        actors = []
        for k in range(len(people)):
            if k == 0 and act != "none":
                a_ = act
                at = float(rng.uniform(at_lo, at_hi)) if not ev["kind"] == "rule" else float(rng.uniform(2.0, 5.0))
            else:
                a_ = pick(rng, {"walk": 3, "carry_box": 1.5, "stand": 1.0})
                at = secs + 1
            x, y = rand_pt()
            yaw = float(rng.choice([0, math.pi / 2, math.pi, -math.pi / 2]) + rng.normal(0, 0.15))
            spd = 0.0 if a_ == "stand" else float(rng.uniform(0.9, 1.5))
            plan_ = {"action": a_, "at": at, "x": x, "y": y, "yaw": yaw, "speed": spd, "phase0": float(rng.uniform(0, 6.28)), "back_at": None}
            if k == 0 and item.get("zone") in zones and a_ in ("enter_zone", "loiter"):
                poly = zones[item["zone"]]
                inside = [q for q in fl.pts if in_poly(q[0], q[1], poly)] or [np.mean(poly, axis=0)]
                tx, ty = inside[int(rng.integers(0, len(inside)))]
                cx_, cy_ = np.mean(poly, axis=0)
                ang = rng.uniform(0, 6.28)
                sx_, sy_ = cx_ + math.cos(ang) * 7, cy_ + math.sin(ang) * 7
                if not fl.free_at(sx_, sy_):
                    sx_, sy_ = rand_pt(fl.pts)
                path = [(sx_, sy_), (float(tx), float(ty))]
                if a_ == "loiter":
                    for _ in range(8):
                        q = inside[int(rng.integers(0, len(inside)))]
                        path.append((float(q[0]), float(q[1])))
                    plan_["speed"] = 0.5
                plan_["path"] = path
                plan_["at"] = secs + 1
            elif k == 0 and (item.get("avoid_zone") in zones or item.get("through_zone") in zones):
                zn = item.get("avoid_zone") or item.get("through_zone")
                poly = zones[zn]
                if item.get("through_zone"):
                    cx_, cy_ = np.mean(poly, axis=0)
                    ang = rng.uniform(0, 6.28)
                    plan_["path"] = [(cx_ - math.cos(ang) * 6, cy_ - math.sin(ang) * 6), (cx_ + math.cos(ang) * 6, cy_ + math.sin(ang) * 6)]
                else:
                    tries = 0
                    while in_poly(x, y, poly) and tries < 20:
                        x, y = rand_pt()
                        tries += 1
                    plan_["x"], plan_["y"] = x, y
            if a_.startswith("pose:"):
                hold = timing.get("hold") or [1.5, 3.0]
                if rng.random() < float(timing.get("get_up", 0.5)):
                    plan_["back_at"] = at + float(rng.uniform(hold[0], hold[1]))
            if not plan_.get("path"):
                plan_["speed"] = fl.path_speed(plan_["x"], plan_["y"], plan_["yaw"], plan_["speed"], min(at, secs) if not a_.startswith(("walk", "carry", "leave")) else secs)
            actors.append(Actor(plan_))
        # falls in the physics
        for k, ac in enumerate(actors):
            if ac.p["action"].startswith("fall:"):
                q, x, y, yaw, _ = ac.kin(ac.p["at"])
                vel = np.array([math.cos(yaw), math.sin(yaw)]) * ac.p["speed"]
                tt, qq = simulate_fall(G1_XML, (0.79, q), vel, yaw, "fall_" + ac.p["action"][5:], rng, mujoco, np, seconds=max(1.0, secs - ac.p["at"] + 0.3))
                qq[:, 0] += x
                qq[:, 1] += y
                ac.fall = (tt + ac.p["at"], qq)
        # props' placement and motion
        for j, pr in enumerate(props):
            sh = pr["spec"].get("shape")
            pr["t0"] = 0.0
            if pr.get("owned") and actors:
                pr["owner"] = 0
            elif sh == "forklift":
                sx_, sy_ = rand_pt()
                if item.get("near") == pr["kind"] and actors:              # drives past the actor
                    ax_, ay_ = actors[0].p["x"], actors[0].p["y"]
                    sx_, sy_ = ax_ + rng.uniform(-1.5, 1.5), ay_ + rng.uniform(-1.5, 1.5)
                elif item.get("far") == pr["kind"] and actors:
                    far = [q for q in pool if math.hypot(q[0] - actors[0].p["x"], q[1] - actors[0].p["y"]) > 7]
                    if far:
                        sx_, sy_ = rand_pt(np.array(far))
                yaw = float(rng.choice([0, math.pi / 2, math.pi, -math.pi / 2]))
                vmin, vmax = (pr["spec"].get("speed") or [1.0, 2.5])[:2]
                v = fl.path_speed(sx_ - math.cos(yaw) * 3, sy_ - math.sin(yaw) * 3, yaw, float(rng.uniform(vmin, vmax)), secs)
                pr.update({"x": sx_ - math.cos(yaw) * 3, "y": sy_ - math.sin(yaw) * 3, "yaw": yaw, "v": v, "stop": float(rng.uniform(0.5, 1.0)) * secs if rng.random() < 0.3 else secs})
            elif sh == "lamp":
                x, y = rand_pt()
                pr.update({"x": x, "y": y, "yaw": 0.0})
            else:
                if actors and not pr.get("clutter") and sh == "box" and act.startswith("pose:"):
                    ax_, ay_, yw_ = actors[0].p["x"], actors[0].p["y"], actors[0].p["yaw"]
                    _, ax_, ay_, yw_, _ = actors[0].kin(actors[0].p["at"])
                    x, y = ax_ + math.cos(yw_) * 0.55, ay_ + math.sin(yw_) * 0.55
                elif actors and not pr.get("clutter") and sh in ("flames", "plume", "puddle"):
                    ax_, ay_ = actors[0].p["x"], actors[0].p["y"]
                    near = [q for q in pool if 1.5 < math.hypot(q[0] - ax_, q[1] - ay_) < 5]
                    x, y = rand_pt(np.array(near)) if near else rand_pt()
                elif pr["kind"] in ("orange_reflection",) and any(q["spec"].get("shape") == "lamp" for q in props):
                    lp = [q for q in props if q["spec"].get("shape") == "lamp"][0]
                    x, y = lp["x"] + 0.8, lp["y"]
                else:
                    x, y = rand_pt()
                pr.update({"x": x, "y": y, "yaw": float(rng.uniform(0, 6.28))})
                if sh in ("flames", "plume"):
                    g0, g1 = (timing.get("grow_s") or [1.0, 3.0])[:2]
                    pr["grow"] = float(rng.uniform(g0, g1))
                    pr["t0"] = float(rng.uniform(0.0, 1.5))

        unatt = {j: 0.0 for j in range(len(props))}
        prop_prev = {}
        last_t = [None]
        dwell = {}

        def set_state(t):
            for k, ac in enumerate(actors):
                a = qadr[k]
                if ac.fall is not None and t >= ac.p["at"]:
                    tt, qq = ac.fall
                    i = int(np.clip(np.searchsorted(tt, t), 0, len(tt) - 1))
                    d.qpos[a:a + 36] = qq[i]
                else:
                    q, x, y, yaw, phase = ac.kin(t)
                    d.qpos[a:a + 3] = (x, y, 0.8 + 0.015 * math.sin(2 * phase))
                    d.qpos[a + 3:a + 7] = yaw_quat(yaw)
                    d.qpos[a + 7:a + 36] = q
                    place_on_floor(m, d, a, mujoco, np, gids[k])
            mujoco.mj_kinematics(m, d)
            d.mocap_pos[carried_mocap] = (0, 0, -20)
            for k, ac in enumerate(actors):
                if ac.p["action"] == "carry_box" and (ac.fall is None or t < ac.p["at"]):
                    R_ = d.xmat[torso_b[k]].reshape(3, 3)
                    if k == 0:
                        d.mocap_pos[carried_mocap] = d.xpos[torso_b[k]] + R_ @ np.array([0.3, 0.0, 0.12])
                        d.mocap_quat[carried_mocap] = d.xquat[torso_b[k]]
            m.geom_size[:] = base_size
            m.geom_pos[:] = base_pos
            for j, pr in enumerate(props):
                mc = prop_mocap[j]
                sh = pr["spec"].get("shape")
                if pr.get("owner") is not None:
                    ow = pr["owner"]
                    ac = actors[ow]
                    if ac.p["action"] in ("leave_object", "stay_with_object") and t >= ac.p["at"]:
                        if "drop" not in pr:
                            _, x, y, yaw, _ = ac.kin(ac.p["at"])
                            pr["drop"] = (x + math.cos(yaw + 1.2) * 0.45, y + math.sin(yaw + 1.2) * 0.45, yaw)
                        x, y, yaw = pr["drop"]
                        d.mocap_pos[mc] = (x, y, 0.0)
                        d.mocap_quat[mc] = yaw_quat(yaw)
                    else:                                   # carried at its side
                        R_ = d.xmat[pelvis_b[ow]].reshape(3, 3)
                        d.mocap_pos[mc] = d.xpos[pelvis_b[ow]] + R_ @ np.array([0.0, -0.32, -0.35])
                        d.mocap_quat[mc] = d.xquat[pelvis_b[ow]]
                elif sh == "forklift":
                    tt_ = min(t, pr["stop"])
                    d.mocap_pos[mc] = (pr["x"] + math.cos(pr["yaw"]) * pr["v"] * tt_, pr["y"] + math.sin(pr["yaw"]) * pr["v"] * tt_, 0.0)
                    d.mocap_quat[mc] = yaw_quat(pr["yaw"])
                else:
                    z = 0.0
                    if t < pr.get("t0", 0.0):
                        z = -20.0
                    d.mocap_pos[mc] = (pr["x"], pr["y"], z)
                    d.mocap_quat[mc] = yaw_quat(pr.get("yaw", 0.0))
                    g = max(0.05, min(1.0, (t - pr.get("t0", 0.0)) / max(0.1, pr.get("grow", 0.1))))
                    if sh == "flames":
                        r, hgt = (list(pr["spec"].get("size") or [0.6, 1.4]) + [1.4])[:2]
                        for n_, gi in enumerate([x for x in prop_g[j] if "_f" in mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, x)]):
                            flick = 0.75 + 0.5 * rng.random()
                            m.geom_size[gi] = (r * 0.35 * g * flick, r * 0.35 * g * flick, hgt * 0.28 * g * flick)
                            m.geom_pos[gi] = (rng.normal(0, r * 0.18) * g, rng.normal(0, r * 0.18) * g, hgt * 0.28 * g * (0.6 + 0.6 * rng.random()) * (1 + n_ % 3 * 0.35))
                    elif sh == "plume":
                        r, hgt = (list(pr["spec"].get("size") or [1.0, 2.5]) + [2.5])[:2]
                        sp = [x for x in prop_g[j] if "_s" in mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, x)]
                        age = max(0.0, t - pr.get("t0", 0.0))
                        for n_, gi in enumerate(sp):
                            u = ((n_ / len(sp)) + age * 0.12) % 1.0
                            m.geom_size[gi][0] = r * (0.15 + 0.45 * u) * g
                            m.geom_pos[gi] = (math.sin(n_ * 2.1 + age) * r * 0.25 * u, math.cos(n_ * 1.7 + age * 0.7) * r * 0.25 * u, 0.2 + hgt * u * g)
                    elif sh == "lamp" and pr["spec"].get("blink"):
                        on = (t * float(pr["spec"]["blink"])) % 1.0 < 0.5
                        for gi in prop_g[j]:
                            if "lamp" in mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gi):
                                m.geom_rgba[gi][3] = 1.0 if on else 0.35
                lid = plight.get(j, -1)
                if lid is not None and lid >= 0:
                    zz = 2.6 if sh == "lamp" else 1.2
                    d.light_xpos[lid] = (pr.get("x", 0), pr.get("y", 0), zz)
                    m.light_pos[lid] = (pr.get("x", 0), pr.get("y", 0), zz)
            mujoco.mj_kinematics(m, d)

        def person_states(t, prev):
            out = []
            for k, ac in enumerate(actors):
                hz = float(d.geom_xpos[headc[k]][2])
                up = float(d.xmat[torso_b[k]].reshape(3, 3)[2, 2])
                px, py = float(d.xpos[pelvis_b[k]][0]), float(d.xpos[pelvis_b[k]][1])
                pv = prev.get(k) if prev else None
                worn = {w[0] for w in people[k]["worn"]}
                cur_act = ac.p["action"] if t >= ac.p["at"] or ac.p["action"] in ("walk", "carry_box", "stand", "enter_zone", "loiter", "leave_object") else "walk"
                out.append({"head_z": hz, "head_vz": (hz - pv[0]) / 0.1 if pv else 0.0, "torso_tilt": math.degrees(math.acos(max(-1, min(1, up)))),
                            "pelvis_z": float(d.xpos[pelvis_b[k]][2]), "speed": (math.hypot(px - pv[1], py - pv[2]) / 0.1) if pv else ac.p["speed"],
                            "action": cur_act, "wears": (lambda a, w=worn: a in w), "_xy": (px, py)})
            return out

        def prop_states(t, dt):
            out = []
            for j, pr in enumerate(props):
                pos = np.array(d.mocap_pos[prop_mocap[j]])
                pv = prop_prev.get(j)
                spd = float(np.linalg.norm((pos - pv)[:2]) / max(dt, 1e-3)) if pv is not None and dt else 0.0
                prop_prev[j] = pos.copy()
                od = -1.0
                if pr.get("owner") is not None:
                    od = float(math.hypot(pos[0] - d.xpos[pelvis_b[pr["owner"]]][0], pos[1] - d.xpos[pelvis_b[pr["owner"]]][1]))
                visible = pos[2] > -5
                out.append({"speed": spd, "moving": spd > 0.2, "age_s": max(0.0, t - pr.get("t0", 0.0)), "owner_dist": od,
                            "unattended_s": 0.0, "kind": pr["kind"], "_xy": (float(pos[0]), float(pos[1])), "_on": visible})
            return out

        # renderers for this clip
        for r_ in (rend, segr, depr):
            if r_ is not None:
                r_.close()
        rend = mujoco.Renderer(m, H, W)
        segr = mujoco.Renderer(m, H, W)
        segr.enable_segmentation_rendering()
        depr = None
        if cond.get("weather") == "haze":
            depr = mujoco.Renderer(m, H, W)
            depr.enable_depth_rendering()
        opt = mujoco.MjvOption()
        opt.geomgroup[:] = [1, 1, 0, 0, 0, 0]
        ir_ids = {c["name"]: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_LIGHT, "ir_" + c["name"]) for c in cams}
        if mode == "preview":
            times = [i / 8.0 for i in range(int(secs * 8))]
        else:
            times = [(i + 0.5) / FPS_LABEL for i in range(int(round(secs * FPS_LABEL)))]
        cam_list = cams if cam_mode == "all" else [cam_main]
        clip_id = "%s_%s_%04d" % (ev["name"], {"positive": "pos", "hard_negative": "neg"}.get(sample, sample.replace("rule_eval_", "rule")), ci)
        scen = "+".join([act] + spawn + ["%s=%s" % (k_, v_) for k_, v_ in (item.get("attire") or {}).items()])
        prev = {}
        top_frames = []
        for fi, t in enumerate(times):
            set_state(max(0.0, t - 0.1))
            pst_prev = {k: (float(d.geom_xpos[headc[k]][2]), float(d.xpos[pelvis_b[k]][0]), float(d.xpos[pelvis_b[k]][1])) for k in range(len(actors))}
            set_state(t)
            P_ = person_states(t, pst_prev)
            dt = (t - last_t[0]) if last_t[0] is not None else 0.0
            last_t[0] = t
            S_ = prop_states(t, dt)
            for j, s in enumerate(S_):                    # time with the owner away
                rad = 3.0
                for ev_ in cat["events"]:
                    if (ev_.get("rule") or {}).get("type") == "unattended":
                        rad = float(ev_["rule"].get("owner_radius_m", rad))
                if s["owner_dist"] > rad:
                    unatt[j] += dt
                elif s["owner_dist"] >= 0:
                    unatt[j] = 0.0
                s["unattended_s"] = unatt[j]
            # rule truth (generic rule types)
            truth = {}
            for ev_ in cat["events"]:
                r = ev_.get("rule") or {}
                if ev_["kind"] != "rule":
                    continue
                ty = r.get("type")
                val = False
                if ty in ("zone", "dwell") and zones.get(r.get("zone")):
                    poly = zones[r["zone"]]
                    for k, s in enumerate(P_):
                        key = (ev_["name"], k)
                        if in_poly(s["_xy"][0], s["_xy"][1], poly):
                            dwell[key] = dwell.get(key, 0.0) + dt
                        else:
                            dwell[key] = 0.0
                        if dwell[key] >= float(r.get("seconds", 0)) and in_poly(s["_xy"][0], s["_xy"][1], poly):
                            val = True
                elif ty == "unattended":
                    val = any(s["unattended_s"] >= float(r.get("seconds", 20)) and s["kind"] in (r.get("objects") or []) for s in S_)
                elif ty == "proximity":
                    for s in S_:
                        if s["kind"] != r.get("b") or (r.get("b_moving") and not s["moving"]):
                            continue
                        for ps in P_:
                            if math.hypot(ps["_xy"][0] - s["_xy"][0], ps["_xy"][1] - s["_xy"][1]) < float(r.get("distance_m", 2.0)) + 1.0:
                                val = True
                elif ty == "count":
                    val = len(P_) >= int(r.get("at_least", 5))
                truth[ev_["name"]] = val
            # the classes of every subject
            subj_labels = []          # (class id, kind, index, part)
            for c in classes:
                fr = str(c.get("from"))
                if fr == "person" or fr.startswith("attire:"):
                    for k, s in enumerate(P_):
                        if fr.startswith("attire:") and not s["wears"](fr[7:]):
                            continue
                        if holds(WHEN[c["id"]], s):
                            subj_labels.append((c["id"], "person", k, c.get("box", "person")))
                elif fr.startswith("prop:"):
                    for j, s in enumerate(S_):
                        if props[j]["kind"] == fr[5:] and s["_on"] and holds(WHEN[c["id"]], s):
                            subj_labels.append((c["id"], "prop", j, "prop"))
            top_frames.append([t] + [v for s in P_ for v in (s["_xy"][0], s["_xy"][1], s["head_z"])])
            for c in cam_list:
                for nm, lid in ir_ids.items():
                    if lid >= 0:
                        m.light_active[lid] = 1 if nm == c["name"] else 0
                rend.update_scene(d, camera=c["name"], scene_option=opt)
                img = rend.render()
                segr.update_scene(d, camera=c["name"], scene_option=opt)
                sg = segr.render()
                dep = None
                if depr is not None:
                    depr.update_scene(d, camera=c["name"], scene_option=opt)
                    dep = depr.render()
                vis_ok = None
                if trans and any(k_ == "prop" and i_ in trans for (_c, k_, i_, _p) in subj_labels):
                    for gi in trans_g:                     # the same view without the see-through props
                        m.geom_rgba[gi][3] = 0.0
                    rend.update_scene(d, camera=c["name"], scene_option=opt)
                    bare = rend.render()
                    for gi in trans_g:
                        m.geom_rgba[gi][3] = trans_a[gi]
                    vis_ok = np.abs(img.astype(np.int16) - bare.astype(np.int16)).max(axis=2) > 10
                img = weather(img, cond, rng, np, cv2, dep)
                jpg = effects(img, cond, rng, np, cv2, (cond.get("glare_px") if cond.get("glare") else None))
                geom_img = np.where(sg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), sg[..., 0], -1)
                lines, kp_lines, drawn, drawn_subj = [], [], [], set()
                for (cid, kind_, idx, part) in subj_labels:
                    if kind_ == "person":
                        gs = gids[idx] if part == "person" else head_g[idx] if part == "head" else torso_g[idx]
                    else:
                        gs = prop_g[idx]
                    mask = np.isin(geom_img, gs)
                    if vis_ok is not None and kind_ == "prop" and idx in trans:
                        mask &= vis_ok                      # only where the smoke or puddle actually shows
                    if part == "person" and kind_ == "person" and props:     # what the person carries is part of them
                        for j, pr in enumerate(props):
                            if pr.get("owner") == idx and "drop" not in pr:
                                mask |= np.isin(geom_img, prop_g[j])
                    npx = int(mask.sum())
                    if npx < (min_px if part in ("person", "prop") else max(12, min_px // 6)):
                        continue
                    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cnts = [cv2.approxPolyDP(cc, 1.5, True) for cc in cnts if cv2.contourArea(cc) >= 4]
                    if not cnts:
                        continue
                    ys_, xs_ = np.nonzero(mask)
                    if ys_.max() - ys_.min() < (8 if part != "head" else 4):
                        continue
                    big = max(cnts, key=cv2.contourArea)
                    if len(cnts) > 1:                           # occluded in pieces: the hull keeps one polygon
                        big = cv2.convexHull(np.vstack(cnts))
                    pts = big.reshape(-1, 2)
                    if len(pts) < 3:
                        continue
                    lines.append("%d " % cid + " ".join("%.5f %.5f" % (x / W, y / H) for x, y in pts))
                    drawn.append((cid, xs_.min(), ys_.min(), xs_.max() + 1, ys_.max() + 1, pts))
                    drawn_subj.add((kind_, idx))
                    counts[classes[cid]["name"]] += 1
                    if cid in pose_classes and kind_ == "person":
                        kp = []
                        Rt = d.xmat[torso_b[idx]].reshape(3, 3)
                        cam_id = m.camera(c["name"]).id
                        cp, cR = d.cam_xpos[cam_id], d.cam_xmat[cam_id].reshape(3, 3)
                        f_ = 0.5 * H / math.tan(math.radians(fovy) / 2)
                        for kn in COCO_KPTS:
                            wp = d.xpos[torso_b[idx]] + Rt @ np.array(HEAD_PTS[kn]) if kn in HEAD_PTS else d.xpos[kp_body[idx][kn]]
                            v = cR.T @ (wp - cp)
                            if v[2] >= -0.05:
                                kp += [0.0, 0.0, 0]
                                continue
                            u_, w_ = W / 2 + f_ * v[0] / -v[2], H / 2 - f_ * v[1] / -v[2]
                            inside = 0 <= u_ < W and 0 <= w_ < H
                            vis = 2 if inside and mask[int(w_), int(u_)] else (1 if inside else 0)
                            kp += [u_ / W if inside else 0.0, w_ / H if inside else 0.0, vis]
                        x0, y0_, x1, y1_ = xs_.min(), ys_.min(), xs_.max() + 1, ys_.max() + 1
                        kp_lines.append("%d %.5f %.5f %.5f %.5f " % (cid, (x0 + x1) / 2 / W, (y0_ + y1_) / 2 / H, (x1 - x0) / W, (y1_ - y0_) / H) +
                                        " ".join("%.5f" % v if i % 3 != 2 else "%d" % v for i, v in enumerate(kp)))
                if mode == "preview":
                    ctx.telemetry("cam%d" % (cams.index(c) + 1), {"image": "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii"),
                                                                  "t": round(t, 2), "camera": c["label"], "w": W, "h": H})
                    if fi == len(times) // 2:
                        with open(ctx.output("frames", "stills/%s.jpg" % c["name"]), "wb") as fh:
                            fh.write(jpg)
                        cv2.imwrite(ctx.output("previews", "%s.jpg" % c["name"]), draw(jpg, drawn, classes, cv2))
                    continue
                ev_cls = {x["id"] for x in classes if x["event"] == ev["name"]}
                subj_seen = any((k_ == "person" and i_ == 0) or (k_ == "prop" and i_ < len(spawn)) for (k_, i_) in drawn_subj)
                if sample == "positive":
                    hit = any(dr[0] in ev_cls for dr in drawn)
                else:                                     # the look-alike (actor or spawned prop) is in view
                    hit = subj_seen or (bool(actors) and act != "none" and int(np.isin(geom_img, gids[0]).sum()) >= min_px) or \
                        any(int(np.isin(geom_img, prop_g[j]).sum()) >= min_px for j in range(min(len(spawn), len(props))))
                    if act == "none" and not spawn:
                        hit = True
                if hit:
                    shown[(ev["name"], sample)] = shown.get((ev["name"], sample), 0) + 1
                elif not sample.startswith("rule") and rng.random() > float(p.get("keep_unrelated") or 0.25):
                    continue
                name = "%s__%s__f%02d" % (clip_id, c["name"], fi)
                rel = "images/render/%s/%s.jpg" % (ev["name"], name)
                with open(ctx.output("frames", rel), "wb") as fh:
                    fh.write(jpg)
                with open(ctx.output("frames", "labels/render/%s/%s.txt" % (ev["name"], name)), "w") as fh:
                    fh.write("".join(x + "\n" for x in lines))
                if kp_lines:
                    with open(ctx.output("frames", "kpts/render/%s/%s.txt" % (ev["name"], name)), "w") as fh:
                        fh.write("".join(x + "\n" for x in kp_lines))
                n_frames += 1
                cls_counts = {}
                for x in drawn:
                    cls_counts[classes[x[0]]["name"]] = cls_counts.get(classes[x[0]]["name"], 0) + 1
                rec = {"file": rel, "source": "render", "event": ev["name"], "sample": sample, "scenario": scen, "clip": clip_id,
                       "environment": env_name, "camera": c["name"], "camera_label": c["label"], "camera_height_m": c["height_m"],
                       "camera_tilt_deg": c["tilt_deg"], "fovy_deg": round(fovy, 1), "t": round(t, 2), "people": len(people),
                       "crowd": len(people) >= 5, "time": cond["time"], "night_ir": bool(cond["ir"]), "weather": cond["weather"],
                       "glare": bool(cond["glare"]), "motion_blur": bool(cond["motion_blur"]), "noise": round(cond["noise"], 4),
                       "jpeg_quality": cond["jpeg_quality"], "labels": "exact", "classes": cls_counts, "shows_subject": bool(hit),
                       "catalog": cat.get("version")}
                if truth:
                    rec["rule_truth"] = truth
                meta.append(json.dumps(rec))
                if previews < int(p.get("previews") or 150) and drawn and (rng.random() < 0.3 or sample != "positive"):
                    pv = "%s__%s.jpg" % (ev["name"], name)
                    cv2.imwrite(ctx.output("previews", pv), draw(jpg, drawn, classes, cv2))
                    previews += 1
                    gallery.append(json.dumps({"file": pv, "event": ev["name"], "sample": sample, "source": "render", "classes": cls_counts,
                                               "conditions": [x for x in (cond["time"], "night_ir" if cond["ir"] else "", "glare" if cond["glare"] else "",
                                                                          "motion_blur" if cond["motion_blur"] else "", cond["weather"] if cond["weather"] != "clear" else "",
                                                                          "crowd" if len(people) >= 5 else "", env_name) if x],
                                               "labels": "exact", "scenario": scen}))
                if fi % 3 == 0 and drawn:
                    im = draw(jpg, drawn, classes, cv2)
                    ok, b = cv2.imencode(".jpg", cv2.resize(im, (480, int(480 * H / W))), [cv2.IMWRITE_JPEG_QUALITY, 70])
                    ctx.telemetry("frame", {"image": "data:image/jpeg;base64," + base64.b64encode(b.tobytes()).decode("ascii"),
                                            "event": ev["name"], "camera": c["label"]})
        if top is None:
            top = {"env": env_name, "boxes": boxes, "cams": cams, "n": len(people), "frames": top_frames, "clip": clip_id}
        done = sum(min(1.0, shown.get(k_, 0) / max(1, frames_per_event)) for k_ in shown) / max(1, n_jobs)
        ctx.progress(min(99, int(100 * done)), "%d clips, %d frames" % (n_clips, n_frames))
        ctx.telemetry("progress", dict({"clips": ci + 1, "frames": n_frames}, **counts))
    for r_ in (rend, segr, depr):
        if r_ is not None:
            r_.close()
    secs_total = time.time() - t0
    write_top_scene(ctx, top)
    if mode == "preview":
        ctx.write_json("metrics", "preview.json", {"environment": top["env"] if top else "", "cameras": len(top["cams"]) if top else 0, "seconds": round(secs_total, 1)})
        return {"cameras": len(top["cams"]) if top else 0}
    ctx.write_text("frames", "meta/render.jsonl", "\n".join(meta) + ("\n" if meta else ""))
    ctx.write_text("previews", "gallery.jsonl", "\n".join(gallery) + ("\n" if gallery else ""))
    ctx.write_text("frames", "classes.txt", "".join(c["name"] + "\n" for c in classes))
    ctx.write_json("frames", "catalog.json", {k: v for k, v in cat.items()})
    mets = {"source": "render", "frames": n_frames, "clips": n_clips, "frames_showing": {"%s/%s" % k_: v_ for k_, v_ in shown.items()}, "compute_seconds": round(secs_total, 1),
            "compute_device": "worker (MuJoCo physics on the CPU, OpenGL rendering)", "compute_minutes_per_1000_frames": round(secs_total / 60 / max(1, n_frames) * 1000, 2),
            "labels": "exact (from the simulator)", "catalog": cat.get("version"), "boxes": counts}
    ctx.write_json("metrics", "render_metrics.json", mets)
    import csv
    with open(ctx.output("table", "render_classes.csv"), "w", newline="") as fh:
        w_ = csv.writer(fh)
        w_.writerow(["class", "labels"])
        for k_, v_ in counts.items():
            w_.writerow([k_, v_])
    ctx.log("Rendered %d frames from %d clips in %.0f s; labels: %s." % (n_frames, n_clips, secs_total, ", ".join("%s %d" % kv for kv in counts.items())))
    return {"frames": n_frames, "clips": n_clips, "minutes_per_1000": mets["compute_minutes_per_1000_frames"]}


def draw(jpg, drawn, classes, cv2):
    im = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    for (cid, x0, y0, x1, y1, pts) in drawn:
        r, g, b = PALETTE[cid % len(PALETTE)]
        if classes[cid]["task"] == "segment":
            cv2.polylines(im, [pts.reshape(-1, 1, 2).astype(np.int32)], True, (b, g, r), 2)
        else:
            cv2.rectangle(im, (int(x0), int(y0)), (int(x1), int(y1)), (b, g, r), 2)
        cv2.putText(im, classes[cid]["name"], (int(x0), max(12, int(y0) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (b, g, r), 1, cv2.LINE_AA)
    return im


def write_top_scene(ctx, top):
    if not top:
        return
    ents = []
    for i, (x0, x1, y0, y1, z0, z1, kind) in enumerate(top["boxes"]):
        if kind in ("beam", "load", "upright", "guard"):
            continue
        c = kind_color(kind)
        ents.append({"id": "w%d" % i, "label": kind, "shape": "box", "size": [round(x1 - x0, 3), round(y1 - y0, 3), round(max(0.02, z1 - z0), 3)],
                     "position": [round((x0 + x1) / 2, 3), round((y0 + y1) / 2, 3), round((z0 + z1) / 2, 3)], "color": "#%02x%02x%02x" % tuple(int(v * 255) for v in c)})
    if top["env"] == "warehouse":
        for (x0, x1, y0, y1) in [(1.6, 11.0, 0.8, 3.0), (14.8, 24.0, 0.8, 3.0), (1.6, 11.0, 7.0, 9.2), (14.8, 24.0, 7.0, 9.2),
                                 (1.6, 11.0, 13.2, 15.4), (14.8, 24.0, 13.2, 15.4), (-5.95, -4.85, 0.6, 19.0)]:
            ents.append({"id": "rack_%g_%g" % (x0, y0), "label": "racking (8 m)", "shape": "box", "size": [x1 - x0, y1 - y0, 8.0],
                         "position": [(x0 + x1) / 2, (y0 + y1) / 2, 4.0], "color": "#2a5aa8"})
    for c in top["cams"]:
        pos = np.array(c["p"])
        right, up = np.array(c["xyaxes"][:3]), np.array(c["xyaxes"][3:])
        f = np.cross(up, right)
        yaw = math.atan2(f[1], f[0])
        pitch = math.atan2(-f[2], np.linalg.norm(f[:2]))
        cy_, sy_, cp_, sp_ = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pitch / 2), math.sin(pitch / 2)
        ents.append({"id": c["name"], "label": "%s · %s (%.1f m)" % (c["name"], c["label"], c["p"][2]), "shape": "arrow",
                     "position": list(c["p"]), "q": [-sy_ * sp_, cy_ * sp_, sy_ * cp_, cy_ * cp_], "scale": 2.0, "color": "#ff3b30"})
        hit = pos + f * (pos[2] / max(0.05, -f[2]))
        ents.append({"id": c["name"] + "_aim", "label": c["label"] + ": centre of view", "shape": "sphere", "radius": 0.3,
                     "position": [float(hit[0]), float(hit[1]), 0.05], "color": "#ff9f0a"})
    n = top["n"]
    runs = []
    if n:
        for k in range(n):
            ents.append({"id": "person%d" % k, "label": "person %d" % (k + 1), "shape": "box", "size": [0.45, 0.45, 1.3], "color": "#34c759"})
        fields = ["t"] + [f for k in range(n) for f in ("person%d.x" % k, "person%d.y" % k, "person%d.z" % k)]
        frames = [[r[0]] + [v for k in range(n) for v in (r[1 + 3 * k], r[2 + 3 * k], max(0.25, r[3 + 3 * k] / 2))] for r in top["frames"]]
        runs.append({"label": top["clip"], "fields": fields, "frames": frames})
    ctx.write_json("scene", "scene.json", {"format": "esasim.scene/1", "title": "%s: the cameras, seen from above" % top["env"], "up": "z",
                                           "environment": {"preset": "studio", "grid": True}, "entities": ents, "runs": runs})
    ctx.write_json("frames", "cameras.json", {"environment": top["env"], "cameras": [{"name": c["name"], "label": c["label"], "pos": c["p"],
                                                                                         "height_m": c["height_m"], "tilt_deg": c["tilt_deg"]} for c in top["cams"]]})


G1_XML = r'''<mujoco model="g1_29dof"><compiler angle="radian" /><option iterations="3" ls_iterations="5" timestep=".002" integrator="Euler"><flag eulerdamp="disable" /></option><default><default class="g1"><geom condim="1" contype="0" conaffinity="0" /><joint frictionloss="0.1" damping="2" /><position inheritrange="1" kp="75" /><default class="hip"><default class="hip_pitch"><joint axis="0 1 0" range="-2.5307 2.8798" actuatorfrcrange="-88 88" armature="0.01017752004" /></default><default class="hip_roll"><joint axis="1 0 0" range="-0.5236 2.9671" actuatorfrcrange="-139 139" armature="0.025101925" /></default><default class="hip_yaw"><joint axis="0 0 1" range="-2.7576 2.7576" actuatorfrcrange="-88 88" armature="0.01017752004" /></default></default><default class="knee"><joint axis="0 1 0" range="-0.087267 2.8798" actuatorfrcrange="-139 139" armature="0.025101925" /></default><default class="ankle"><default class="ankle_pitch"><position kp="20" /><joint axis="0 1 0" range="-0.87267 0.5236" actuatorfrcrange="-50 50" damping="1" armature="0.00721945" /></default><default class="ankle_roll"><position kp="2" /><joint axis="1 0 0" range="-0.2618 0.2618" actuatorfrcrange="-50 50" damping=".2" armature="0.00721945" /></default></default><default class="waist_yaw"><joint axis="0 0 1" range="-2.618 2.618" actuatorfrcrange="-88 88" armature="0.01017752004" /></default><default class="waist_pitch"><joint axis="0 1 0" range="-0.52 0.52" actuatorfrcrange="-50 50" armature="0.00721945" /></default><default class="waist_roll"><joint axis="1 0 0" range="-0.52 0.52" actuatorfrcrange="-50 50" armature="0.00721945" /></default><default class="shoulder"><default class="shoulder_pitch"><joint axis="0 1 0" range="-3.0892 2.6704" actuatorfrcrange="-25 25" armature="0.003609725" /></default><default class="shoulder_roll"><joint axis="1 0 0" actuatorfrcrange="-25 25" armature="0.003609725" /></default><default class="shoulder_yaw"><joint axis="0 0 1" range="-2.618 2.618" actuatorfrcrange="-25 25" armature="0.003609725" /></default></default><default class="elbow"><joint axis="0 1 0" range="-1.0472 2.0944" actuatorfrcrange="-25 25" armature="0.003609725" /></default><default class="wrist"><position kp="2" /><joint damping=".2" /><default class="wrist_roll"><joint axis="1 0 0" range="-1.97222 1.97222" actuatorfrcrange="-25 25" armature="0.003609725" /></default><default class="wrist_pitch"><joint axis="0 1 0" range="-1.61443 1.61443" actuatorfrcrange="-5 5" armature="0.00425" /></default><default class="wrist_yaw"><joint axis="0 0 1" range="-1.61443 1.61443" actuatorfrcrange="-5 5" armature="0.00425" /></default></default><default class="visual"><geom group="2" type="mesh" density="0" material="silver" /></default><default class="collision"><geom group="3" rgba=".2 .6 .2 .3" /><default class="foot"><geom size="0.085 0.03 0.005" /></default></default><site group="5" rgba="1 0 0 1" /></default></default><asset><hfield name="terrain" nrow="581" ncol="921" size="23 14.5 2 0.1" /><material name="silver" rgba="0.7 0.7 0.7 1" /><material name="black" rgba="0.2 0.2 0.2 1" /></asset><worldbody><geom name="floor" size="0 0 0.01" type="plane" pos="0 0 -0.001" /><geom name="terrain" type="hfield" hfield="terrain" pos="15 7.5 -0.05" /><light name="spotlight" mode="targetbodycom" target="pelvis" pos="0 -2 4" exponent="20" /><body name="pelvis" pos="0 0 0.793" childclass="g1"><geom name="pelvis_col" class="collision" type="capsule" size="0.07" fromto="0 -0.07 -0.06 0 0.07 -0.06" /><camera name="track" pos="1.734 -1.135 .35" xyaxes="0.552 0.834 -0.000 -0.170 0.112 0.979" mode="trackcom" /><inertial pos="0 0 -0.07605" quat="1 0 -0.000399148 0" mass="3.813" diaginertia="0.010549 0.0093089 0.0079184" /><freejoint name="floating_base_joint" /><site name="imu_in_pelvis" size="0.01" pos="0.04525 0 -0.08339" /><body name="left_hip_pitch_link" pos="0 0.064452 -0.1027"><inertial pos="0.002741 0.047791 -0.02606" quat="0.954862 0.293964 0.0302556 0.030122" mass="1.35" diaginertia="0.00181517 0.00153422 0.00116212" /><joint name="left_hip_pitch_joint" class="hip_pitch" /><body name="left_hip_roll_link" pos="0 0.052 -0.030465" quat="0.996179 0 -0.0873386 0"><inertial pos="0.029812 -0.001045 -0.087934" quat="0.977808 -1.97119e-05 0.205576 -0.0403793" mass="1.52" diaginertia="0.00254986 0.00241169 0.00148755" /><joint name="left_hip_roll_joint" class="hip_roll" /><geom name="left_thigh" class="collision" type="capsule" size="0.06" fromto="0.02 0 0 0.02 0 -0.2" /><body name="left_hip_yaw_link" pos="0.025001 0 -0.12412"><inertial pos="-0.057709 -0.010981 -0.15078" quat="0.600598 0.15832 0.223482 0.751181" mass="1.702" diaginertia="0.00776166 0.00717575 0.00160139" /><joint name="left_hip_yaw_joint" class="hip_yaw" /><body name="left_knee_link" pos="-0.078273 0.0021489 -0.17734" quat="0.996179 0 0.0873386 0"><inertial pos="0.005457 0.003964 -0.12074" quat="0.923418 -0.0327699 0.0158246 0.382067" mass="1.932" diaginertia="0.0113804 0.0112778 0.00146458" /><joint name="left_knee_joint" class="knee" /><geom name="left_shin" class="collision" type="capsule" size="0.08" fromto="0.02 0 0 0.02 0 -0.25" /><body name="left_ankle_pitch_link" pos="0 -9.4445e-05 -0.30001"><inertial pos="-0.007269 0 0.011137" quat="0.603053 0.369225 0.369225 0.603053" mass="0.074" diaginertia="1.89e-05 1.40805e-05 6.9195e-06" /><joint name="left_ankle_pitch_joint" class="ankle_pitch" /><body name="left_ankle_roll_link" pos="0 0 -0.017558"><site name="left_foot" rgba="1 0 0 1" /><inertial pos="0.026505 0 -0.016425" quat="-0.000481092 0.728482 -0.000618967 0.685065" mass="0.608" diaginertia="0.00167218 0.0016161 0.000217621" /><joint name="left_ankle_roll_joint" class="ankle_roll" /><geom name="left_foot" class="foot" pos="0.04 0 -0.029" size="0.09 0.03 0.008" type="box" conaffinity="2" friction="0.8 0.02 0.01" /></body></body></body></body></body></body><body name="right_hip_pitch_link" pos="0 -0.064452 -0.1027"><inertial pos="0.002741 -0.047791 -0.02606" quat="0.954862 -0.293964 0.0302556 -0.030122" mass="1.35" diaginertia="0.00181517 0.00153422 0.00116212" /><joint name="right_hip_pitch_joint" class="hip_pitch" /><body name="right_hip_roll_link" pos="0 -0.052 -0.030465" quat="0.996179 0 -0.0873386 0"><inertial pos="0.029812 0.001045 -0.087934" quat="0.977808 1.97119e-05 0.205576 0.0403793" mass="1.52" diaginertia="0.00254986 0.00241169 0.00148755" /><joint name="right_hip_roll_joint" class="hip_roll" /><geom name="right_thigh" class="collision" type="capsule" size="0.06" fromto="0.02 0 0 0.02 0 -0.2" /><body name="right_hip_yaw_link" pos="0.025001 0 -0.12412"><inertial pos="-0.057709 0.010981 -0.15078" quat="0.751181 0.223482 0.15832 0.600598" mass="1.702" diaginertia="0.00776166 0.00717575 0.00160139" /><joint name="right_hip_yaw_joint" class="hip_yaw" /><body name="right_knee_link" pos="-0.078273 -0.0021489 -0.17734" quat="0.996179 0 0.0873386 0"><inertial pos="0.005457 -0.003964 -0.12074" quat="0.923439 0.0345276 0.0116333 -0.382012" mass="1.932" diaginertia="0.011374 0.0112843 0.00146452" /><joint name="right_knee_joint" class="knee" /><geom name="right_shin" class="collision" type="capsule" size="0.08" fromto="0.02 0 0 0.02 0 -0.25" /><body name="right_ankle_pitch_link" pos="0 9.4445e-05 -0.30001"><inertial pos="-0.007269 0 0.011137" quat="0.603053 0.369225 0.369225 0.603053" mass="0.074" diaginertia="1.89e-05 1.40805e-05 6.9195e-06" /><joint name="right_ankle_pitch_joint" class="ankle_pitch" /><body name="right_ankle_roll_link" pos="0 0 -0.017558"><site name="right_foot" pos="0 0 0" /><inertial pos="0.026505 0 -0.016425" quat="0.000481092 0.728482 0.000618967 0.685065" mass="0.608" diaginertia="0.00167218 0.0016161 0.000217621" /><joint name="right_ankle_roll_joint" class="ankle_roll" /><geom name="right_foot" class="foot" pos="0.04 0 -0.029" size="0.09 0.03 0.008" type="box" conaffinity="2" friction="0.8 0.02 0.01" /></body></body></body></body></body></body><body name="waist_yaw_link"><inertial pos="0.003494 0.000233 0.018034" quat="0.289697 0.591001 -0.337795 0.672821" mass="0.214" diaginertia="0.000163531 0.000107714 0.000102205" /><joint name="waist_yaw_joint" class="waist_yaw" /><body name="waist_roll_link" pos="-0.0039635 0 0.044"><inertial pos="0 2.3e-05 0" quat="0.5 0.5 -0.5 0.5" mass="0.086" diaginertia="8.245e-06 7.079e-06 6.339e-06" /><joint name="waist_roll_joint" class="waist_roll" /><body name="torso_link"><geom name="torso_col" class="collision" type="capsule" size="0.1" fromto="0 0 0.08 0 0 0.34" /><geom name="head_col" class="collision" type="sphere" size="0.09" pos="0.01 0 0.45" /><inertial pos="0.00203158 0.000339683 0.184568" quat="0.999803 -6.03319e-05 0.0198256 0.00131986" mass="7.818" diaginertia="0.121847 0.109825 0.0273735" /><joint name="waist_pitch_joint" class="waist_pitch" /><site name="imu_in_torso" size="0.01" pos="-0.03959 -0.00224 0.14792" /><body name="left_shoulder_pitch_link" pos="0.0039563 0.10022 0.24778" quat="0.990264 0.139201 1.38722e-05 -9.86868e-05"><inertial pos="0 0.035892 -0.011628" quat="0.654152 0.0130458 -0.326267 0.68225" mass="0.718" diaginertia="0.000465864 0.000432842 0.000406394" /><joint name="left_shoulder_pitch_joint" class="shoulder_pitch" /><geom size="0.03 0.025" pos="0 0.04 -0.01" quat="0.707107 0 0.707107 0" type="cylinder" class="visual" /><body name="left_shoulder_roll_link" pos="0 0.038 -0.013831" quat="0.990268 -0.139172 0 0"><inertial pos="-0.000227 0.00727 -0.063243" quat="0.701256 -0.0196223 -0.00710317 0.712604" mass="0.643" diaginertia="0.000691311 0.000618011 0.000388977" /><joint name="left_shoulder_roll_joint" range="-1.5882 2.2515" class="shoulder_roll" /><geom size="0.03 0.015" pos="-0.004 0.006 -0.053" type="cylinder" class="visual" /><body name="left_shoulder_yaw_link" pos="0 0.00624 -0.1032"><inertial pos="0.010773 -0.002949 -0.072009" quat="0.716879 -0.0964829 -0.0679942 0.687134" mass="0.734" diaginertia="0.00106187 0.00103217 0.000400661" /><joint name="left_shoulder_yaw_joint" class="shoulder_yaw" /><body name="left_elbow_link" pos="0.015783 0 -0.080518"><inertial pos="0.064956 0.004454 -0.010062" quat="0.541765 0.636132 0.388821 0.388129" mass="0.6" diaginertia="0.000443035 0.000421612 0.000259353" /><joint name="left_elbow_joint" class="elbow" /><body name="left_wrist_roll_link" pos="0.1 0.00188791 -0.01"><inertial pos="0.0171394 0.000537591 4.8864e-07" quat="0.575338 0.411667 -0.574906 0.411094" mass="0.085445" diaginertia="5.48211e-05 4.96646e-05 3.57798e-05" /><joint name="left_wrist_roll_joint" class="wrist_roll" /><body name="left_wrist_pitch_link" pos="0.038 0 0"><inertial pos="0.0229999 -0.00111685 -0.00111658" quat="0.249998 0.661363 0.293036 0.643608" mass="0.48405" diaginertia="0.000430353 0.000429873 0.000164648" /><joint name="left_wrist_pitch_joint" class="wrist_pitch" /><body name="left_wrist_yaw_link" pos="0.046 0 0"><inertial pos="0.0708244 0.000191745 0.00161742" quat="0.510571 0.526295 0.468078 0.493188" mass="0.254576" diaginertia="0.000646113 0.000559993 0.000147566" /><joint name="left_wrist_yaw_joint" class="wrist_yaw" /><site name="left_palm" pos="0.08 0 0" size="0.01" /><geom name="left_hand_collision" class="collision" type="capsule" size="0.05" fromto="0.05 0 0 0.1 0 0" rgba=".2 .6 .2 .2" /></body></body></body></body></body></body></body><body name="right_shoulder_pitch_link" pos="0.0039563 -0.10021 0.24778" quat="0.990264 -0.139201 1.38722e-05 9.86868e-05"><inertial pos="0 -0.035892 -0.011628" quat="0.68225 -0.326267 0.0130458 0.654152" mass="0.718" diaginertia="0.000465864 0.000432842 0.000406394" /><joint name="right_shoulder_pitch_joint" class="shoulder_pitch" /><geom size="0.03 0.025" pos="0 -0.04 -0.01" quat="0.707107 0 0.707107 0" type="cylinder" class="visual" /><body name="right_shoulder_roll_link" pos="0 -0.038 -0.013831" quat="0.990268 0.139172 0 0"><inertial pos="-0.000227 -0.00727 -0.063243" quat="0.712604 -0.00710317 -0.0196223 0.701256" mass="0.643" diaginertia="0.000691311 0.000618011 0.000388977" /><joint name="right_shoulder_roll_joint" range="-2.2515 1.5882" class="shoulder_roll" /><geom size="0.03 0.015" pos="-0.004 -0.006 -0.053" type="cylinder" class="visual" /><body name="right_shoulder_yaw_link" pos="0 -0.00624 -0.1032"><inertial pos="0.010773 0.002949 -0.072009" quat="0.687134 -0.0679942 -0.0964829 0.716879" mass="0.734" diaginertia="0.00106187 0.00103217 0.000400661" /><joint name="right_shoulder_yaw_joint" class="shoulder_yaw" /><body name="right_elbow_link" pos="0.015783 0 -0.080518"><inertial pos="0.064956 -0.004454 -0.010062" quat="0.388129 0.388821 0.636132 0.541765" mass="0.6" diaginertia="0.000443035 0.000421612 0.000259353" /><joint name="right_elbow_joint" class="elbow" /><body name="right_wrist_roll_link" pos="0.1 -0.00188791 -0.01"><inertial pos="0.0171394 -0.000537591 4.8864e-07" quat="0.411667 0.575338 -0.411094 0.574906" mass="0.085445" diaginertia="5.48211e-05 4.96646e-05 3.57798e-05" /><joint name="right_wrist_roll_joint" class="wrist_roll" /><body name="right_wrist_pitch_link" pos="0.038 0 0"><inertial pos="0.0229999 0.00111685 -0.00111658" quat="0.643608 0.293036 0.661363 0.249998" mass="0.48405" diaginertia="0.000430353 0.000429873 0.000164648" /><joint name="right_wrist_pitch_joint" class="wrist_pitch" /><body name="right_wrist_yaw_link" pos="0.046 0 0"><inertial pos="0.0708244 -0.000191745 0.00161742" quat="0.493188 0.468078 0.526295 0.510571" mass="0.254576" diaginertia="0.000646113 0.000559993 0.000147566" /><joint name="right_wrist_yaw_joint" class="wrist_yaw" /><site name="right_palm" pos="0.08 0 0" size="0.01" /><geom name="right_hand_collision" class="collision" type="capsule" size="0.05" fromto="0.05 0 0 0.1 0 0" rgba=".2 .6 .2 .2" /></body></body></body></body></body></body></body></body></body></body></body></worldbody><contact><pair name="left_foot_floor" geom1="left_foot" geom2="floor" condim="3" friction="0.6 0.6" /><pair name="right_foot_floor" geom1="right_foot" geom2="floor" condim="3" friction="0.6 0.6" /><pair name="left_foot_terrain" geom1="left_foot" geom2="terrain" condim="3" friction="0.8 0.8" /><pair name="right_foot_terrain" geom1="right_foot" geom2="terrain" condim="3" friction="0.8 0.8" /><pair name="left_hand_thigh" geom1="left_hand_collision" geom2="left_thigh" condim="1" /><pair name="right_hand_thigh" geom1="right_hand_collision" geom2="right_thigh" condim="1" /><pair name="left_foot_right_foot" geom1="left_foot" geom2="right_foot" condim="1" /><pair geom1="floor" geom2="left_shin" condim="3" friction="0.6 0.6" /><pair geom1="floor" geom2="right_shin" condim="3" friction="0.6 0.6" /><pair geom1="floor" geom2="left_thigh" condim="3" friction="0.6 0.6" /><pair geom1="floor" geom2="right_thigh" condim="3" friction="0.6 0.6" /><pair geom1="floor" geom2="left_hand_collision" condim="3" friction="0.6 0.6" /><pair geom1="floor" geom2="right_hand_collision" condim="3" friction="0.6 0.6" /><pair geom1="floor" geom2="pelvis_col" condim="3" friction="0.6 0.6" /><pair geom1="floor" geom2="torso_col" condim="3" friction="0.6 0.6" /><pair geom1="floor" geom2="head_col" condim="3" friction="0.6 0.6" /><pair geom1="terrain" geom2="left_shin" condim="3" friction="0.6 0.6" /><pair geom1="terrain" geom2="right_shin" condim="3" friction="0.6 0.6" /><pair geom1="terrain" geom2="left_thigh" condim="3" friction="0.6 0.6" /><pair geom1="terrain" geom2="right_thigh" condim="3" friction="0.6 0.6" /><pair geom1="terrain" geom2="left_hand_collision" condim="3" friction="0.6 0.6" /><pair geom1="terrain" geom2="right_hand_collision" condim="3" friction="0.6 0.6" /><pair geom1="terrain" geom2="pelvis_col" condim="3" friction="0.6 0.6" /><pair geom1="terrain" geom2="torso_col" condim="3" friction="0.6 0.6" /><pair geom1="terrain" geom2="head_col" condim="3" friction="0.6 0.6" /></contact><actuator><position class="hip_pitch" name="left_hip_pitch_joint" joint="left_hip_pitch_joint" /><position class="hip_roll" name="left_hip_roll_joint" joint="left_hip_roll_joint" /><position class="hip_yaw" name="left_hip_yaw_joint" joint="left_hip_yaw_joint" /><position class="knee" name="left_knee_joint" joint="left_knee_joint" /><position class="ankle_pitch" name="left_ankle_pitch_joint" joint="left_ankle_pitch_joint" /><position class="ankle_roll" name="left_ankle_roll_joint" joint="left_ankle_roll_joint" /><position class="hip_pitch" name="right_hip_pitch_joint" joint="right_hip_pitch_joint" /><position class="hip_roll" name="right_hip_roll_joint" joint="right_hip_roll_joint" /><position class="hip_yaw" name="right_hip_yaw_joint" joint="right_hip_yaw_joint" /><position class="knee" name="right_knee_joint" joint="right_knee_joint" /><position class="ankle_pitch" name="right_ankle_pitch_joint" joint="right_ankle_pitch_joint" /><position class="ankle_roll" name="right_ankle_roll_joint" joint="right_ankle_roll_joint" /><position class="waist_yaw" name="waist_yaw_joint" joint="waist_yaw_joint" /><position class="waist_roll" name="waist_roll_joint" joint="waist_roll_joint" /><position class="waist_pitch" name="waist_pitch_joint" joint="waist_pitch_joint" /><position class="shoulder_pitch" name="left_shoulder_pitch_joint" joint="left_shoulder_pitch_joint" /><position class="shoulder_roll" name="left_shoulder_roll_joint" joint="left_shoulder_roll_joint" /><position class="shoulder_yaw" name="left_shoulder_yaw_joint" joint="left_shoulder_yaw_joint" /><position class="elbow" name="left_elbow_joint" joint="left_elbow_joint" /><position class="wrist_roll" name="left_wrist_roll_joint" joint="left_wrist_roll_joint" /><position class="wrist_pitch" name="left_wrist_pitch_joint" joint="left_wrist_pitch_joint" /><position class="wrist_yaw" name="left_wrist_yaw_joint" joint="left_wrist_yaw_joint" /><position class="shoulder_pitch" name="right_shoulder_pitch_joint" joint="right_shoulder_pitch_joint" /><position class="shoulder_roll" name="right_shoulder_roll_joint" joint="right_shoulder_roll_joint" /><position class="shoulder_yaw" name="right_shoulder_yaw_joint" joint="right_shoulder_yaw_joint" /><position class="elbow" name="right_elbow_joint" joint="right_elbow_joint" /><position class="wrist_roll" name="right_wrist_roll_joint" joint="right_wrist_roll_joint" /><position class="wrist_pitch" name="right_wrist_pitch_joint" joint="right_wrist_pitch_joint" /><position class="wrist_yaw" name="right_wrist_yaw_joint" joint="right_wrist_yaw_joint" /></actuator><sensor><framezaxis objtype="site" objname="imu_in_torso" name="upvector_torso" /><velocimeter site="imu_in_torso" name="local_linvel_torso" /><velocimeter site="imu_in_pelvis" name="local_linvel_pelvis" /><accelerometer site="imu_in_torso" name="accelerometer_torso" /><accelerometer site="imu_in_pelvis" name="accelerometer_pelvis" /><gyro site="imu_in_torso" name="gyro_torso" /><gyro site="imu_in_pelvis" name="gyro_pelvis" /><framezaxis objtype="site" objname="imu_in_pelvis" name="upvector_pelvis" /><framexaxis objtype="site" objname="imu_in_torso" name="forwardvector_torso" /><framexaxis objtype="site" objname="imu_in_pelvis" name="forwardvector_pelvis" /><framequat objtype="site" objname="imu_in_torso" name="orientation_torso" /><framequat objtype="site" objname="imu_in_pelvis" name="orientation_pelvis" /><framelinvel objtype="site" objname="imu_in_torso" name="global_linvel_torso" /><framelinvel objtype="site" objname="imu_in_pelvis" name="global_linvel_pelvis" /><frameangvel objtype="site" objname="imu_in_torso" name="global_angvel_torso" /><frameangvel objtype="site" objname="imu_in_pelvis" name="global_angvel_pelvis" /><framelinvel objtype="site" objname="left_foot" name="left_foot_global_linvel" /><framelinvel objtype="site" objname="right_foot" name="right_foot_global_linvel" /><framezaxis objtype="site" objname="left_foot" name="left_foot_upvector" /><framezaxis objtype="site" objname="right_foot" name="right_foot_upvector" /><force name="left_foot_force" site="left_foot" /><force name="right_foot_force" site="right_foot" /><contact name="left_foot_floor_found" geom1="left_foot" geom2="floor" reduce="mindist" num="1" data="found" /><contact name="right_foot_floor_found" geom1="right_foot" geom2="floor" reduce="mindist" num="1" data="found" /><contact name="left_foot_terrain_found" geom1="left_foot" geom2="terrain" reduce="mindist" num="1" data="found" /><contact name="right_foot_terrain_found" geom1="right_foot" geom2="terrain" reduce="mindist" num="1" data="found" /><contact name="right_foot_left_foot_found" geom1="right_foot" geom2="left_foot" reduce="mindist" num="1" data="found" /><contact name="left_foot_right_shin_found" geom1="left_foot" geom2="right_shin" reduce="mindist" num="1" data="found" /><contact name="right_foot_left_shin_found" geom1="right_foot" geom2="left_shin" reduce="mindist" num="1" data="found" /><contact name="left_hand_left_thigh_found" geom1="left_hand_collision" geom2="left_thigh" reduce="mindist" num="1" data="found" /><contact name="right_hand_right_thigh_found" geom1="right_hand_collision" geom2="right_thigh" reduce="mindist" num="1" data="found" /><framepos objtype="site" objname="left_foot" name="left_foot_pos" /><framepos objtype="site" objname="right_foot" name="right_foot_pos" /><framezaxis objtype="body" objname="torso_link" name="torso_zaxis" /></sensor><keyframe><key name="home" qpos=" 0 0 0.785 1 0 0 0 -0.1 0 0 0.3 -0.2 0 -0.1 0 0 0.3 -0.2 0 0 0 0 0.2 0.2 0 1.28 0 0 0 0.2 -0.2 0 1.28 0 0 0 " ctrl=" -0.1 0 0 0.3 -0.2 0 -0.1 0 0 0.3 -0.2 0 0 0 0 0.2 0.2 0 1.28 0 0 0 0.2 -0.2 0 1.28 0 0 0 " /><key name="knees_bent" qpos=" 0 0 0.755 1 0 0 0 -0.312 0 0 0.669 -0.363 0 -0.312 0 0 0.669 -0.363 0 0 0 0.073 0.2 0.2 0 0.6 0 0 0 0.2 -0.2 0 0.6 0 0 0 " ctrl=" -0.312 0 0 0.669 -0.363 0 -0.312 0 0 0.669 -0.363 0 0 0 0.073 0.2 0.2 0 0.6 0 0 0 0.2 -0.2 0 0.6 0 0 0 " /></keyframe></mujoco>'''
