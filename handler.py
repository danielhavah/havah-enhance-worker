#!/usr/bin/env python3
"""HAVAH enhance — RunPod Serverless worker (bootstrap).

This file is the ONLY code baked into the Docker image. It contains no proprietary pipeline: it
loads the real enhance code + weights from the PRIVATE network volume at runtime, so nothing
valuable ever lives in a repo or a distributable image.

Job input (paths are RELATIVE to the volume root /runpod-volume):
    {
      "scenes_root": "projects/<pid>/scenes/train",   # prepped scenes the portal wrote to the volume
      "out_dir":     "projects/<pid>/outputs",          # where enhanced PNGs go (portal reads them)
      "weight":      "<file in weights/>"   (REQUIRED — supplied by the private portal)
      "sr":          "<file in weights/>"   (optional super-resolution model in weights/)
      "sky_mode":    "original"             (optional)
      "sr_strength": 1.0                    (optional)
    }
Returns: {ok, returncode, outputs:[...], new:[...], log_tail, err_tail}

The portal preps scenes (CPU) and submits one job per scene/batch; RunPod runs many workers in
PARALLEL, which is what gives multi-user / multi-GPU concurrency.
"""
import os
import glob
import subprocess

import runpod

VOL = os.environ.get("HAVAH_VOLUME", "/runpod-volume")
CODE = f"{VOL}/code"           # infer_scenes.py + model modules (uploaded via runpod_s3.py)
WEIGHTS = f"{VOL}/weights"     # .pt model + SR .pth (names are NOT hardcoded here — see below)

# NOTE: model filenames are deliberately NOT baked into this public bootstrap. The private portal
# passes `weight` (and optionally `sr`) with each job, so this image reveals nothing about the model.


def handler(job):
    inp = job.get("input", {}) or {}
    if not inp.get("scenes_root") or not inp.get("out_dir"):
        return {"ok": False, "error": "scenes_root and out_dir are required"}
    if not inp.get("weight"):
        return {"ok": False, "error": "weight is required (portal supplies the model filename)"}

    scenes_root = os.path.join(VOL, inp["scenes_root"].lstrip("/"))
    out_dir = os.path.join(VOL, inp["out_dir"].lstrip("/"))
    os.makedirs(out_dir, exist_ok=True)
    weight = os.path.join(WEIGHTS, os.path.basename(inp["weight"]))
    sr = os.path.join(WEIGHTS, os.path.basename(inp["sr"])) if inp.get("sr") else None

    if not os.path.isdir(scenes_root):
        return {"ok": False, "error": f"scenes_root not found on volume: {scenes_root}"}
    if not os.path.exists(weight):
        return {"ok": False, "error": f"weight not found on volume: {weight}"}

    # Same invocation the portal uses today (see portal_backend process()).
    cmd = [
        "python", "-u", f"{CODE}/infer_scenes.py",
        "--scenes_root", scenes_root, "--out_dir", out_dir,
        "--stage1", weight, "--stage2", weight,
        "--base", "64", "--tile_size", "2048", "--overlap", "512", "--infer_long_edge", "2048",
        "--native_out",
        "--sky_mode", inp.get("sky_mode", "original"), "--bf16",
    ]
    if sr and os.path.exists(sr):
        cmd += ["--sr_model", sr, "--sr_strength", str(inp.get("sr_strength", 1.0)), "--sr_luma_only", "1"]

    before = set(glob.glob(f"{out_dir}/*.png"))
    proc = subprocess.run(cmd, cwd=CODE, capture_output=True, text=True)
    after_all = set(glob.glob(f"{out_dir}/*.png"))
    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "outputs": sorted(os.path.basename(p) for p in after_all),
        "new": sorted(os.path.basename(p) for p in (after_all - before)),
        "log_tail": (proc.stdout or "")[-4000:],
        "err_tail": (proc.stderr or "")[-4000:],
    }


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
