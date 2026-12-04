# ── EsaSim block ──────────────────────────────────────────────────────
# Export and deploy check (ws-export-and-deploy-check) · version 1 · worker block, Python: def run(ctx)
# Exports a trained model to ONNX and TensorRT INT8 and measures size, latency (GPU and CPU), mAP lost to INT8 and 2-fps streams per GPU
# Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
# Saved: 2026-12-04
#
# Inputs   ctx.inputs["id"] is a list of files: .path .name .size .read_text() .read_json()
#   models      Files (pt, json)          Models and cards · several
#   dataset     Files                     Dataset · several · optional
# Outputs  ctx.output("id", "name.ext") is the path to write; ctx.write_json / ctx.write_text
#   table       Table (csv)               Deployment table
#   latency     Table (csv)               Latency
#   exports     Files (onnx, engine)      Exported models
#   metrics     Metrics (json)            Metrics
#   telemetry   Live telemetry            ctx.telemetry("channel", data) while it runs
# Settings ctx.params["key"]
#   model       text      Model (empty = all) = "D_box.pt"
#   imgsz       number    Image size = 640
#   runs        number    Timed runs = 200
#   headroom    number    Headroom (share of GPU for the model) = 0.6
#   install_tensorrt bool      Install TensorRT (1-2 GB download) = false
# Runs on  Any worker, NVIDIA GPU. Return a dict to fill the "result" output.
# Packages torch, ultralytics>=8.4.0, onnx, onnxruntime, onnxslim (installed by the worker with pip when missing)
# EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
# ── end of EsaSim block header ────────────────────────────────────────

"""Deploy check: the chosen model exported to ONNX and TensorRT INT8, and what that costs and buys.

For each model wired in (a .pt with its card; Model picks one, empty = every one): ONNX (FP32) and a TensorRT engine
in INT8, calibrated on the dataset's validation frames (ultralytics' exporter). Measured on this worker: file size in
MB, latency per frame at the model's image size (warm, median of Runs) for PyTorch FP16 and TensorRT INT8 on the GPU
and ONNX Runtime on the CPU, the accuracy lost to INT8 (mAP50 of the INT8 engine against the PyTorch model on the
same test frames), and the number of 2-fps camera streams one GPU can run (frames per second the engine does,
divided by 2, times Headroom for decoding and the rest of the pipeline). TensorRT needs its pip package (large):
the block stops with a clear message if it is missing and Install TensorRT is off.
"""
import csv
import json
import os
import shutil
import statistics
import time


def run(ctx):
    p = ctx.params
    import numpy as np
    import torch
    from ultralytics import YOLO
    want = str(p.get("model") or "").strip()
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
    names = [n for n in pts if not want or n == want or n.startswith(want)]
    if not names:
        raise ValueError("No model: wire the models (Project assets: assets/models/*) and set Model (e.g. D_box.pt), or leave it empty for all.")
    gpu = torch.cuda.is_available()
    if gpu and p.get("install_tensorrt"):
        try:
            import tensorrt  # noqa
        except ImportError:
            import subprocess, sys
            ctx.log("Installing TensorRT (pip tensorrt-cu12, about 1-2 GB)...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "tensorrt-cu12", "onnxruntime-gpu"])
    # a small YOLO dataset of the val frames for calibration and of the test frames for accuracy
    by_rel, man = {}, None
    for f in ctx.inputs.get("dataset", []) or []:
        rel = (getattr(f, "rel", None) or f.name).replace("\\", "/")
        for root in ("images/", "labels/"):
            if root in rel:
                by_rel[rel[rel.index(root):]] = f
        if f.name == "manifest.csv":
            man = list(csv.DictReader(open(f.path, newline="", encoding="utf-8")))
    imgsz = int(p.get("imgsz") or 640)
    runs = int(p.get("runs") or 200)
    headroom = float(p.get("headroom") or 0.6)
    rows = []
    work = os.path.join(getattr(ctx, "folder", None) or ".", "export")
    for name in names:
        card = cards.get(name) or {}
        task = card.get("task", "box")
        cls = card.get("classes") or []
        remap = {c["catalog_id"]: c["id"] for c in cls}
        d = os.path.join(work, name[:-3])
        shutil.rmtree(d, ignore_errors=True)
        yaml_path = None
        if man:
            for sp, src_split in (("val", ("val",)), ("test", ("test_real", "test_synthetic"))):
                n = 0
                for r in man:
                    if r["split"] not in src_split or r["file"] not in by_rel or n >= 400:
                        continue
                    stem = r["file"][len("images/"):].replace("/", "__")
                    os.makedirs(os.path.join(d, "images", sp), exist_ok=True)
                    os.makedirs(os.path.join(d, "labels", sp), exist_ok=True)
                    shutil.copyfile(by_rel[r["file"]].path, os.path.join(d, "images", sp, stem))
                    lab = by_rel.get("labels/" + r["file"][len("images/"):].rsplit(".", 1)[0] + ".txt")
                    out = []
                    if lab:
                        for ln in open(lab.path).read().splitlines():
                            q = ln.split()
                            if q and int(q[0]) in remap:
                                v = [float(x) for x in q[1:]]
                                if task == "box" and len(v) > 4:
                                    xs, ys = v[0::2], v[1::2]
                                    v = [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)]
                                out.append(" ".join([str(remap[int(q[0])])] + ["%.5f" % x for x in v]))
                    open(os.path.join(d, "labels", sp, stem.rsplit(".", 1)[0] + ".txt"), "w").write("".join(x + "\n" for x in out))
                    n += 1
            yaml_path = os.path.join(d, "data.yaml")
            with open(yaml_path, "w") as fh:
                fh.write("path: %s\ntrain: images/val\nval: images/test\nnames:\n" % d.replace("\\", "/"))
                for c in cls:
                    fh.write("  %d: %s\n" % (c["id"], c["name"]))
        os.makedirs(d, exist_ok=True)
        src = os.path.join(d, name)
        shutil.copyfile(pts[name], src)
        res = {"model": name, "task": task, "variant": card.get("variant", ""), "catalog": card.get("catalog", ""), "imgsz": imgsz,
               "pt_mb": round(os.path.getsize(src) / 1e6, 2)}
        dummy = (np.random.rand(imgsz, imgsz, 3) * 255).astype(np.uint8)

        def bench(m, device, half=False):
            for _ in range(10):
                m.predict(dummy, imgsz=imgsz, device=device, half=half, verbose=False)
            ts = []
            for _ in range(runs):
                t = time.perf_counter()
                m.predict(dummy, imgsz=imgsz, device=device, half=half, verbose=False)
                ts.append((time.perf_counter() - t) * 1000)
            return round(statistics.median(ts), 2)
        base = YOLO(src)
        if gpu:
            res["pytorch_fp16_gpu_ms"] = bench(base, 0, half=True)
        try:
            onnx = base.export(format="onnx", imgsz=imgsz, dynamic=False, simplify=True)
            res["onnx_mb"] = round(os.path.getsize(onnx) / 1e6, 2)
            res["onnx_cpu_ms"] = bench(YOLO(onnx), "cpu")
        except Exception as e:
            res["onnx_error"] = str(e)[:200]
        if gpu:
            try:
                eng = YOLO(src).export(format="engine", imgsz=imgsz, int8=True, data=yaml_path, device=0, workspace=4)
                res["tensorrt_int8_mb"] = round(os.path.getsize(eng) / 1e6, 2)
                res["tensorrt_int8_gpu_ms"] = bench(YOLO(eng), 0)
                if yaml_path:
                    m_pt = YOLO(src).val(data=yaml_path, imgsz=imgsz, device=0, half=True, verbose=False, plots=False)
                    m_i8 = YOLO(eng).val(data=yaml_path, imgsz=imgsz, device=0, verbose=False, plots=False)
                    res["mAP50_pytorch"] = round(float(m_pt.box.map50), 4)
                    res["mAP50_int8"] = round(float(m_i8.box.map50), 4)
                    res["mAP50_lost_to_int8"] = round(res["mAP50_pytorch"] - res["mAP50_int8"], 4)
                fps = 1000.0 / res["tensorrt_int8_gpu_ms"]
                res["streams_per_gpu_at_2fps"] = int(fps / 2.0 * headroom)
                res["gpu"] = torch.cuda.get_device_name(0)
            except Exception as e:
                res["tensorrt_error"] = "%s: %s" % (type(e).__name__, str(e)[:240])
                ctx.log("TensorRT INT8 export failed for %s: %s. Turn on Install TensorRT (a large download), or check the CUDA version." % (name, res["tensorrt_error"]))
        for fn in os.listdir(d):
            if fn.endswith((".onnx", ".engine")):
                shutil.copyfile(os.path.join(d, fn), ctx.output("exports", fn))
        rows.append(res)
        ctx.log(json.dumps(res))
    order = ["model", "task", "variant", "gpu", "pt_mb", "onnx_mb", "tensorrt_int8_mb", "pytorch_fp16_gpu_ms", "tensorrt_int8_gpu_ms", "onnx_cpu_ms",
             "mAP50_pytorch", "mAP50_int8", "mAP50_lost_to_int8", "streams_per_gpu_at_2fps"]
    keys = {k for r in rows for k in r}
    cols = [k for k in order if k in keys] + sorted(keys - set(order))
    with open(ctx.output("table", "deploy.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    with open(ctx.output("latency", "latency.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["runtime", "ms_per_frame"])
        for r in rows:
            for k, lab in (("pytorch_fp16_gpu_ms", "PyTorch FP16 (GPU)"), ("tensorrt_int8_gpu_ms", "TensorRT INT8 (GPU)"), ("onnx_cpu_ms", "ONNX Runtime (CPU)")):
                if k in r:
                    w.writerow(["%s · %s" % (r["model"], lab), r[k]])
    ctx.write_json("metrics", "deploy.json", rows)
    return {"models": len(rows)}
