<!-- esasim: cover -->
![Synthetic data factory for vision AI](assets/cover.jpg)
<!-- /esasim: cover -->

<div align="center">

<!-- Banner: upload a picture named banner.png under Data › Readme pictures; it shows here. -->

# Synthetic data factory for vision AI

**A reusable pipeline that fine-tunes a small YOLO26 detector on any set of events defined in a catalog, from synthetic data (3D rendering and/or text-to-video) plus optional real data, and reports whether the synthetic data helps on real footage: recall, precision and false alarms per camera per day, by event, condition and data source.**

![type](https://img.shields.io/badge/type-Computer%20vision-blue) ![language](https://img.shields.io/badge/language-Python-3776AB) ![runs on](https://img.shields.io/badge/runs%20on-NVIDIA%20GPU-6f42c1) ![model](https://img.shields.io/badge/model-YOLO26-orange) ![status](https://img.shields.io/badge/status-in%20build%20%C2%B7%20no%20results%20yet-lightgrey) [![made with](https://img.shields.io/badge/made%20with-EsaSim-0b7285)](https://esacode.com/)

</div>

## Overview

Everything event-specific lives in one file: the **event catalog** (`assets/catalog/catalog.yaml`). The blocks are generic. To add an event, you add a catalog entry; you don't build new flows.

For every run the pipeline answers one question with numbers: *does the synthetic data improve detection on real footage?*

> **Status (4 Dec 2026):** flow 1 (Event catalog) is built; flows 2–8 are being built. The catalog check, the simulator and the prompt builder have been tested outside EsaSim. **Nothing has run on the workspace's workers yet, so there are no results.** The [Latest results](#latest-results) section will fill in after the first runs.

---

## Contents

1. [How it works](#how-it-works)
2. [Quick start](#quick-start)
3. [The flows](#the-flows)
4. [The event catalog](#the-event-catalog)
5. [Adding a new event: a worked example](#adding-a-new-event-a-worked-example)
6. [Data sources in detail](#data-sources-in-detail)
7. [Evaluation: what the numbers mean](#evaluation-what-the-numbers-mean)
8. [Rerunning and reproducing](#rerunning-and-reproducing)
9. [Hardware, time and cost](#hardware-time-and-cost)
10. [Real datasets and licences](#real-datasets-and-licences)
11. [Privacy](#privacy)
12. [Known limitations](#known-limitations)
13. [Blocks](#blocks)
14. [Latest results](#latest-results)

---

## How it works

![The pipeline: catalog, three data sources, curation, five training variants, evaluation, rules, live test and deployment](assets/docs/pipeline.svg)

Three principles hold throughout:

- **Positives and hard negatives in equal amounts.** Every detector event has look-alikes that must *not* trigger it: crouching vs fallen, steam vs smoke, a beanie vs a hard hat, a shadow vs a spill. They are generated as deliberately as the positives, and the evaluation measures how often each one fools the detector.
- **Split by clip, never by frame.** Neighbouring frames are near-copies, so all frames of a clip go to the same split. Real test data sits in `test_real`, which no training variant ever reads.
- **The catalog's version travels with everything.** Every frame, model and result records the catalog version it came from (version number plus a hash of the text).

### What the rendered data looks like

Frames below come from the Scene simulator: tested on a CPU while this README was being written, not yet run on the workspace's workers. Each event's positive is on the left, a zoom on its exact labels in the middle, and the look-alike that must **not** trigger it on the right.

![Examples of rendered frames per event: person fallen, fire, bags, forklift, liquid spill; each with a zoom on the labels and a look-alike](assets/docs/events_rendered.webp)

The same scenes under the randomized conditions. Day, night infrared with the camera's own illuminator, haze with lens flare, and night under sodium lamps:

![The same kind of scenes by day, at night in infrared, in haze with glare, and at night under sodium lamps](assets/docs/conditions.webp)

The warehouse from above, with its four CCTV cameras, what each one sees, and the floor zones the rules use:

![Plan of the warehouse: racking, docks, mezzanine, the four cameras with their fields of view, and the restricted and forklift-lane zones](assets/docs/warehouse_plan.webp)

---

## Quick start

1. **Check the catalog.** Open flow **1 · Event catalog**, read or edit the catalog in the *Catalog* view, and press **Check and save**. A valid catalog is saved to `assets/catalog/catalog.yaml`. If it isn't valid, the problems are listed and nothing is saved.
2. **Look at the cameras.** Run flow **2 · Scene and cameras** with *Environment* set to `warehouse`, `parking_lot` or `lobby`. The cameras play live in a grid, with a top-down 3D view showing where each one hangs.
3. **Generate a small first batch.** In flow **3 · Generate**, set the *Generation plan* to `source: render`, `scale: 0.1` and the events you want. Run it, then look at the gallery.
4. **Curate.** Run flow **4 · Curate**. Read the before/after report and the class balance.
5. **Train.** Run flow **5 · Fine-tune**. Five variants train with the same settings, with live loss and mAP charts.
6. **Evaluate.** Run flow **6 · Evaluate** for the summary table, the false-alarm chart, the error galleries and the recommended source mix per event.
7. **Try it live.** Use flow **7 · Rules and live test** with your webcam or an uploaded video.
8. **Check deployment.** Flow **8 · Deploy check** reports model size, latency, accuracy lost to INT8 and how many streams one GPU can serve.

Scale up by raising *Scale* in the generation plan. Nothing else needs to change.

---

## The flows

| # | Flow | What it does | Main views |
|---|------|--------------|------------|
| 1 | **Event catalog** | Edits and checks the catalog, and saves it to the project's assets when it is valid. | Catalog editor · events table · check report |
| 2 | **Scene and cameras** | Renders a short demo clip in one environment and streams every camera live. | Camera grid (live) · top-down 3D view with cameras marked |
| 3 | **Generate** | Turns the *Generation plan* (events, frames per event, source mix) into rendered clips and/or text-to-video clips, then auto-labels the video clips. Exports frames at 2 fps in YOLO format with one metadata record per frame. | Gallery filterable by event, class, source and condition · clips kept or dropped and why · labels per class |
| 4 | **Curate** | Runs the real-data conversion (when an event has real data), quality checks, duplicate and near-duplicate removal, CLIP embeddings, then merges and splits by clip. | Before/after report · removed by reason · class balance per event and source · embedding map |
| 5 | **Fine-tune** | Trains YOLO26 variants A–E from the COCO checkpoint with the same seed and settings. Saves each model with its catalog version and data recipe. | Live loss and mAP charts per variant · training summary |
| 6 | **Evaluate** | Scores every event and variant on real test data (or on synthetic test data, clearly marked), evaluates the rules on long synthetic clips, and recommends the cheapest source mix that meets each event's target. | Summary table · false-alarm bar chart · recall by condition · hard-negative confusion · cost per source · galleries of errors fixed and errors left |
| 7 | **Rules and live test** | Runs the best model plus the rule events on your webcam or a video file. | Live picture with detections and alerts · event log |
| 8 | **Deploy check** | Exports to ONNX and TensorRT INT8 and measures size, latency on GPU and CPU, accuracy lost to quantization, and streams per GPU. | Deployment table · latency chart |

Large data moves between flows through datasets on the GPU worker's storage, and trained models through the project's assets (`assets/models/`). So each flow can be rerun on its own, and a downstream flow can be rerun without regenerating everything upstream.

---

## The event catalog

The catalog is plain YAML in `assets/catalog/catalog.yaml`. It has seven sections.

### `defaults`

Frame rate (2 fps), clip length, frames per event, the default operating point, and the **randomization ranges**:

| key | meaning | default |
|-----|---------|---------|
| `time_of_day` | weights of day / dusk / night | 0.45 / 0.20 / 0.35 |
| `night_ir` | share of night clips seen in infrared (grey, the camera's own illuminator) | 0.75 |
| `weather` | clear / haze (rendered from depth) / rain on the lens (outdoor only) | 0.75 / 0.15 / 0.10 |
| `glare` | lens flare from a bright light | 0.25 |
| `motion_blur` | directional blur, 5–15 px | 0.30 |
| `noise` | sensor noise, σ on a 0–1 scale | 0–0.04 |
| `jpeg_quality` | compression | 35–92 |
| `camera_height`, `camera_tilt` | jitter of each camera | ±10 % |
| `camera_fov_deg` | lens (vertical field of view) | 40–52° |
| `people`, `crowd_share` | people per clip, and the share of crowded clips (5–8 people) | 1–4, 0.20 |
| `clutter` | extra boxes lying about | 0–6 |

An event can override any of them in its `recipe.randomization`.

### `vocabulary`

The words that build text-to-video prompts: environments, camera views, times of day, conditions, a style line and a negative prompt. The renderer and the prompts use the same vocabulary, so the two sources describe the same scenes.

### `environments`

Each environment has fixed CCTV cameras (`name`, `label`, `pos` as x, y, height in metres, and `look`, the floor point it aims at). It can also have **zones** (floor polygons for the rules). There are two kinds:

- `builtin: spot_warehouse`: the 42 × 28 m warehouse of *Spot Mini · Autonomous Warehouse Security* (8 m pallet racking with aisles A–C, loading docks, staging, the east floor and mezzanine, parked forklifts).
- Described by `size` plus `boxes` (`[x0, x1, y0, y1, z0, z1, kind]`), with optional `rows_of_cars` and floor markings. The **parking lot** and the **lobby** are built this way. A new environment is just another entry.

### `poses`, `attire`, `props`

- **poses**: key poses for the humanoid actors, as G1 joint angles in radians. Joints you don't name keep the standing pose.
- **attire**: things actors wear. Each has a `part` (head or torso), a shape, a size and colours. Examples: hard hat, beanie, cap, hood, hi-vis vest, a yellow shirt as the vest's look-alike.
- **props**: things in the scene. Each has a shape (`box`, `forklift`, `flames`, `plume`, `lamp`, `puddle`), a size, colours and optional `alpha`, `emissive`, `glossy`, `light` and `speed`. Examples: bags, suitcases, cartons, a forklift, fire, smoke, steam, fog, an orange warning light and its reflection, a spill, a shadow patch, a wet sheen.

### `events`

Every event has:

| field | meaning |
|-------|---------|
| `name`, `description` | lower-case id; what it is and what must **not** trigger it |
| `kind` | `detector` (learned by YOLO) or `rule` (computed from detections, never trained) |
| `task` | `box`, `segment` or `pose` (detectors) |
| `classes` | each with a `name`, `from` (which subjects: `person`, `prop:<name>`, `attire:<name>`), `box` (the pixels that make the label: `person`, `head`, `torso` or `prop`), `when` (a condition on the subject's state), `teacher` (how text-to-video frames are auto-labelled) and `alarm` (whether a detection is an alert; default yes) |
| `recipe` | environments, `positives` and `hard_negatives` (each an action, optional spawned props and attire overrides, and a weight), `timing`, optional `randomization` |
| `prompts` | text-to-video templates for positives and hard negatives |
| `real_data` | optional: name, URL, licence, format (`yolo`/`voc`), `class_map`, how to split it |
| `target` | the metric and operating point, e.g. `{metric: recall, at_least: 0.90}`, then the lowest false-alarm rate |
| `uses`, `rule` | for rule events: the classes they read, and the rule (`zone`, `dwell`, `unattended`, `proximity`, `count`) with its parameters |

**What `when` can read** (plain Python comparisons only, checked when the catalog is saved):

- For a person: `head_z` (m), `head_vz` (m/s), `torso_tilt` (deg), `pelvis_z`, `speed`, `action` (such as `'pose:crouch'` or `'fall:trip'`) and `wears('<attire>')`.
- For a prop: `speed`, `moving`, `age_s`, `owner_dist`, `unattended_s` and `kind`.
- The heights are those of the G1 actor: its head is at about 1.28 m when it stands.

**Actions:** `walk`, `stand`, `carry_box`, `pose:<pose>`, `fall:forward|backward|sideways|trip|collapse`, `leave_object`, `stay_with_object`, `enter_zone`, `loiter`, `none`.

**The seeded events:**

| event | kind | classes / rule | hard negatives |
|-------|------|----------------|----------------|
| `person` | detector (box) | person | empty scenes with boxes and bags |
| `person_fallen` | detector (box; pose possible) | person_fallen | crouch, sit on the floor, bend to pick up a box, kneel |
| `fire_smoke` | detector (box) | fire, smoke | steam, fog, orange warning light, its reflection |
| `missing_ppe` | detector (box) | head_no_hard_hat, head_hard_hat, person_no_vest | beanie, cap, hood, yellow shirt |
| `bags_and_boxes` | detector (box) | bag, suitcase | cartons carried about |
| `abandoned_object` | rule: `unattended` | bag or suitcase, nobody within 3 m, for more than 20 s | owner stays next to the bag |
| `forklift` | detector (box) | forklift | cartons and pallets |
| `person_near_forklift` | rule: `proximity` | a person within 2 m of a *moving* forklift | forklift far away |
| `liquid_spill` | detector (segment) | spill | shadow patches, wet sheen |
| `zone_intrusion` | rule: `zone` | a person in the `restricted` zone | walking past it |
| `loitering` | rule: `dwell` | a person in the `loiter` zone for more than 30 s | walking through it |

A rule event automatically brings in the detector events that make the classes it uses. Choosing `zone_intrusion` adds `person`, for example.

---

## Adding a new event: a worked example

**Goal:** alert when a worker **reaches up into the racking** (a climbing hazard), but not when they walk, carry a box or stand.

**1. Add a pose, if the catalog has none for it.** The catalog already has `reach_up` (both arms raised). For a new posture, add an entry under `poses:` with the G1 joints that change:

```yaml
poses:
  reach_up: {left_shoulder_pitch: -2.6, right_shoulder_pitch: -2.6, left_elbow: 0.2, right_elbow: 0.2}
```

**2. Add the event under `events:`:**

```yaml
  - name: reaching_up
    description: A worker reaching up into the racking with both arms. Must not fire on walking, carrying or standing.
    kind: detector
    task: box
    classes:
      - name: person_reaching_up
        from: person
        box: person
        when: "action == 'pose:reach_up'"
        teacher: {detect: "person", check: "Is this person reaching up above their head with both arms?", expect: yes}
    recipe:
      environments: [warehouse]
      positives:      [{action: "pose:reach_up", weight: 1}]
      hard_negatives: [{action: walk, weight: 1}, {action: carry_box, weight: 1}, {action: stand, weight: 1}]
      timing: {at: [1.0, 2.5], hold: [2.0, 3.5], get_up: 0.6}
    prompts:
      positives:      ["{view}, in the {environment} {time}, a worker reaches up to a high shelf with both arms, {conditions}"]
      hard_negatives: ["{view}, in the {environment} {time}, a worker walks along the aisle carrying a box, {conditions}"]
    target: {metric: recall, at_least: 0.85}
```

**3. Check and save.** Press **Check and save** in flow 1. The check catches typos (an unknown pose, action, prop or environment), unsafe or unknown names in `when`, class names that clash, and prompt placeholders that don't exist.

**4. Generate, curate, train, evaluate.** Add `reaching_up` to *Events* in flows 3–6 and run them. No block changes.

**A rule event is even shorter.** For example, alert when more than six people gather in front of the docks:

```yaml
  - name: crowding_at_docks
    description: More than six people at once in view of a dock camera.
    kind: rule
    uses: [person]
    rule: {type: count, objects: [person], at_least: 7}
    recipe: {positives: [{action: walk}], hard_negatives: [{action: walk}]}
    target: {metric: recall, at_least: 0.9}
```

**Not in the vocabulary?** A new prop shape, actor kind or rule type is a change to a block, not to the catalog. That should be rare: most events are new combinations of the existing actions, poses, attire, props and rule types.

---

## Data sources in detail

### 1 · Rendering (Scene simulator)

- **Engine:** MuJoCo, rendered with its OpenGL renderer on the worker.
- **Actors:** the Unitree G1 humanoid of the *Humanoid* block (29 joints), dressed in randomly coloured shirts and trousers, often in hi-vis, with no face.
- **Falls** are simulated in the physics: weakened joints, a push or a tripped foot, and the body comes down under gravity and contacts. The other actions are catalog key poses blended over time, each placed on the floor by its lowest point.
- **Labels are exact.** A second, segmentation render says which pixels belong to which person, head, torso or prop. So boxes and polygons are what the camera actually sees, occlusion included. For see-through props (smoke, steam, puddles), only the pixels where the prop visibly changes the picture count.
- **Formats:** YOLO segmentation polygons (boxes are their extent) and COCO-17 keypoints for pose tasks.
- **Balance:** clips keep coming until each event has as many frames *showing* its positives as frames showing its hard negatives (capped at four times the estimate). Frames that show neither are kept only at the *Keep unrelated* rate (default 25 %).
- **Rule clips:** each rule event gets a few long one-camera clips (30–45 s) with the rule's ground truth per frame. They are used only to evaluate the rules.

### 2 · Text-to-video (Prompt builder → Text to video → Auto-labeller)

- **Prompts** come from the event's templates and the catalog vocabulary, sized to reach the plan's frames per event after the expected drop rate.
- **Models:** the *Text to video* block, where you choose the model: Wan 2.1 1.3B (fits 8 GB), Kandinsky 5.0 Video Lite, Wan 2.2 5B, HunyuanVideo 1.5 and others. A copy of the block makes nothing when the plan's source is `render`.
- **Auto-labelling:**
  - Frames are sampled at 2 fps.
  - A **teacher** draws the boxes: Grounding DINO (base or tiny), SAM 3 (gated: request access on Hugging Face first), or YOLO26x as a fallback for COCO classes.
  - **SAM 2.1** turns boxes into masks for segmentation classes.
  - **Qwen3-VL** answers each class's yes/no `check` on the crop.
- **Quality filter:** a clip is dropped, with the reason recorded, for flicker, the action not seen, a look-alike that reads as a positive, not matching its prompt, malformed people, or an unconfident teacher. The kept/dropped table and its chart are in flow 3.

### 3 · Real data (Real data block)

The block converts a public dataset to the catalog's classes using the event's `real_data` entry. It splits without leakage (by subject, by the dataset's own split, or at random for independent photos) and blurs heads and faces. Read `class_ids_by_scenario.csv` after the first conversion to confirm the class mapping.

Every frame carries one metadata record: `source`, `event`, `sample` (positive / hard_negative / rule_eval), `scenario`, `clip`, `camera`, `environment`, `time`, `night_ir`, `glare`, `weather`, `motion_blur`, `crowd`, `labels` (`exact` / `automatic` / `real (…)`), the class counts and the catalog version.

---

## Evaluation: what the numbers mean

- **Test set.** Each event is scored on `test_real` when it has real data. Otherwise it is scored on `test_synthetic`, and every row says so in the *Test set* column. Synthetic-only scores show whether the pipeline works, not how it does on real cameras.
- **Recall, precision, mAP50, mAP50–95.** These cover the event's *alarm* classes. Counter-classes such as `head_hard_hat` are not alarms.
- **Operating point.** The confidence threshold is chosen per event and variant so that recall reaches the event's target at the lowest false-alarm rate. If no threshold reaches it, the table says so and gives the closest one.
- **False alarms per camera per day.** An alarm is a detection of an alarm class that matches no labelled instance. Consecutive alarm frames from one camera count as one false alarm (with *Persistence*, the number of frames needed, default 2). The rate is the number of false alarms ÷ seconds of test footage × 86,400, assuming 2 fps around the clock. The per-frame rate is reported too.
- **Confusion with each hard negative.** The share of look-alike frames (crouching, steam, beanie…) on which the detector raises the event's alarm.
- **Recall by condition.** Day, night/IR, glare, haze, rain and crowds. Real test sets rarely cover every condition: a missing condition is scored on the synthetic test split and marked so.
- **Cost to produce the data.** GPU-minutes per 1,000 labelled frames, per source. Rendering counts the simulator's time; text-to-video counts generation plus auto-labelling, including the clips that were dropped.
- **Errors fixed and errors left.** For each variant compared with A (real only): frames that A got wrong and the variant gets right, and frames both still get wrong.
- **Recommendation.** For each event, the cheapest variant (in GPU-minutes of synthetic data) that meets its target. If synthetic data doesn't help an event, the recommendation says so.

---

## Rerunning and reproducing

- **Same data:** the *Generation plan*'s seed fixes the clips, people, conditions and prompts. The text-to-video seeds are in `prompts.csv`.
- **Same split:** the split is a hash of (seed, source, clip), so it is stable across reruns.
- **Same models:** every model is saved with a card `<variant>_<task>.json` holding the catalog version, classes, sources and frame counts, settings, seed, and the SHA-1 of the training file list. Models and cards are kept in `assets/models/` (and on GitHub with the project).
- **Rerunning part of the pipeline:** each flow reads the dataset the previous flow wrote. Rerun flow 6 alone to re-evaluate, or flows 5–6 to retrain on the same data.

---

## Hardware, time and cost

- **Worker:** the **NVIDIA RTX 3070 (8 GB)**. It fits YOLO26n/s training at 640 px, Wan 2.1 1.3B, Grounding DINO, SAM 2.1 tiny and Qwen3-VL 2B (loaded one after the other). Release it from *Robot Lab* before running.
- **Rendering:** about 6–9 compute-minutes per 1,000 frames at 640 × 360 in tests on a CPU with software OpenGL. On the worker's GPU it should be faster; the first run will measure it.
- **Text-to-video** is by far the most expensive source. At 150 frames per event and sample for the 7 detector events, about 336 clips are needed. At about 8 GPU-minutes a clip with Wan 2.1 1.3B on the 3070, that is **about 45 GPU-hours** before auto-labelling. Start small: `frames_t2v` 30–50 or *Scale* 0.2.
- **Training:** five variants × (one detect model + one segment model for the spill) at 60 epochs.
- **Large installs,** which are asked for before they happen: PyTorch with CUDA, ultralytics, transformers (Grounding DINO, SAM 2.1, Qwen3-VL), the video models (several GB each) and TensorRT for the INT8 export.

---

## Real datasets and licences

None of these is downloaded without your go-ahead.

| event | dataset | licence | notes |
|-------|---------|---------|-------|
| person_fallen | **CAUCAFall** (Universidad del Cauca, Mendeley Data, doi:10.17632/7w7fccy7ky) | CC BY 4.0 | 10 subjects; falls, plus sitting, kneeling and picking up objects (good hard negatives); YOLO labels fall / no-fall; split by subject (test 8–10, val 7). A home, not a warehouse. |
| missing_ppe | **SHWD**, Safety Helmet Wearing Dataset | to confirm | VOC format, hat / person (head) |
| fire_smoke | **D-Fire** | to confirm | YOLO format, smoke / fire |
| person, bags, forklift, spill | none yet | — | evaluated on the synthetic test split, clearly marked |

---

## Privacy

This project is about **events and actions, not people**.

- The rendered actors have no faces.
- In text-to-video and real frames, heads are blurred: the top of each upright person box, every head box, and faces OpenCV finds.
- No identity is stored, and nothing here recognises individuals.

---

## Known limitations

- **The actors are a 1.3 m robot shape.** The G1 is shorter and blockier than a person. Its posture is plausible, but it doesn't look like a real person. Expect a gap between sim and reality on people events; variant E (synthetic only) measures it.
- **Rendered fire, smoke and spills are simple shapes.** For those events, text-to-video and real data are likely to matter more. The evaluation will show by how much.
- **Text-to-video labels are automatic.** The teacher and the VLM make mistakes, and some get through the filter. The `labels` field marks them, so results can be split by label kind.
- **Rules measure distance from box sizes.** Proximity and unattended rules estimate metres from person height in pixels, and zones come from the catalog's camera poses. A real deployment should calibrate each camera.
- **The false-alarm rate is an extrapolation.** It comes from a few hours of test footage at most, so a rate of a few per day carries wide error bars.
- **Partial labels in real data.** A real dataset labels only its own classes. Frames from a fall dataset don't label hard hats, for example. Training variants with real data therefore see some unlabelled instances of other events' classes.

---

## Blocks

New blocks are workspace blocks (`My blocks`) and contain no event-specific code:

| block | what it does |
|-------|--------------|
| Event catalog | reads, checks and resolves the catalog; picks the events; versions it |
| Catalog editor (view) | edit the YAML, check and save |
| Generation plan | the source mix, frames per event, scale and seed |
| Scene simulator | MuJoCo environments, cameras, G1 actors, attire and props; exact labels; preview mode |
| Prompt builder | text-to-video prompts from templates and vocabulary |
| Text to video (skippable) | a copy of the built-in block that makes nothing when given no prompts |
| Auto-labeller | teacher plus VLM checks plus quality filter, with dropped clips explained |
| Real data | dataset → catalog classes, split without leakage, faces blurred |
| Merge and split | flags applied, split by clip, manifest, before/after report |
| Fine-tune YOLO26 | variants A–E, per task, live curves, model cards |
| Evaluate | per event × variant, conditions, hard negatives, cost, errors, rules, recommendation |
| Live test | detector plus rules on a webcam or video, alerts and event log |
| Export | ONNX, TensorRT INT8, size, latency, accuracy lost, streams per GPU |
| Labelled frame gallery (view) | frames with labels, filterable by event, class, source and condition |

Reused as they are: **Text to video** (*Text to video* project), **Image quality check**, **Embed images**, **Find duplicates**, **Embedding map**, **Image previews** (*Data curation*), **Download files**, **Project assets**, **3D view**, **Images**, **Chart**, **Table**, **Text**, **Telemetry**. The warehouse layout is the one in *Spot Mini · Autonomous Warehouse Security*, and the G1 model is the one in the *Humanoid* block.

The built-in **Render** block can't be used: it moves rigid objects only and makes no labels. No **Cameras** block exists in the workspace, so cameras are defined in the catalog.

---

## Latest results

*No runs yet.* After flow 6 has run, this section will hold the summary table (event × variant: recall, precision, mAP, false alarms per camera per day, test set), the recommended source mix per event, and the cost per 1,000 frames per source.

<!-- esasim: files of the project -->

---

An [EsaSim](https://esacode.com/) project of the workspace Gianluca De Novi's workspace (Research).

### Blueprints in this repository

- [1 · Event catalog](blueprints/1-event-catalog.json) · 5 blocks
- [2 · Scene and cameras](blueprints/2-scene-and-cameras.json) · 9 blocks
- [3 · Generate](blueprints/3-generate.json) · 13 blocks
- [4 · Curate](blueprints/4-curate.json) · 15 blocks
- [5 · Fine-tune](blueprints/5-fine-tune.json) · 9 blocks
- [6 · Evaluate](blueprints/6-evaluate.json) · 8 blocks
- [7 · Rules and live test](blueprints/7-rules-and-live-test.json) · 8 blocks
- [8 · Deploy check](blueprints/8-deploy-check.json) · 5 blocks

### Workspace blocks it uses

- [Event catalog](blocks/ws-event-catalog-2) · version 1
- [Catalog editor](blocks/ws-catalog-editor) · version 1
- [Scene simulator](blocks/ws-scene-simulator) · version 1
- [Camera picture](blocks/ws-camera-picture) · version 1
- [Labelled frame gallery](blocks/ws-labelled-frame-gallery) · version 1
- [Generation plan](blocks/ws-generation-plan-2) · version 1
- [Prompt builder](blocks/ws-prompt-builder) · version 1
- [Text to video (skippable)](blocks/ws-text-to-video-skippable) · version 2
- [Auto-labeller](blocks/ws-auto-labeller) · version 1
- [Real data](blocks/ws-real-data) · version 1
- [Merge and split](blocks/ws-merge-and-split) · version 1
- [Fine-tune YOLO26](blocks/ws-fine-tune-yolo26) · version 1
- [Evaluate](blocks/ws-evaluate) · version 1
- [Live test](blocks/ws-live-test) · version 1
- [Export and deploy check](blocks/ws-export-and-deploy-check) · version 1

### Assets

The files the project's views draw with (3D models, textures, sounds), in [assets/](assets/):

- [catalog/catalog.yaml](assets/catalog/catalog.yaml) · 23 KB
- [covers/284507ef-766c-400e-89cc-7a2022649f3a.webp](assets/covers/284507ef-766c-400e-89cc-7a2022649f3a.webp) · 168 KB
- [docs/conditions.webp](assets/docs/conditions.webp) · 18 KB
- [docs/events_rendered.webp](assets/docs/events_rendered.webp) · 26 KB
- [docs/pipeline.svg](assets/docs/pipeline.svg) · 5.5 KB
- [docs/warehouse_plan.webp](assets/docs/warehouse_plan.webp) · 11 KB
- [textures/esacode-logo.png](assets/textures/esacode-logo.png) · 25 KB

The data the blueprints read (vf-render, vf-t2v, vf-real-raw, vf-dataset) stays in EsaSim.

Keys pasted in blocks (secret settings) are not saved here, nor are the team and the results of runs.
