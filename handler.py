#!/usr/bin/env python3
"""HAVAH enhance — RunPod Serverless worker (bootstrap).

This file is the ONLY code baked into the Docker image. It contains no proprietary pipeline: it
loads the real enhance code + weights from the PRIVATE network volume at runtime, so nothing
valuable ever lives in a repo or a distributable image.

TWO TRANSPORTS, one image (2026-07-29):
  • VOLUME MOUNTED (/runpod-volume exists) → read/write it directly. Zero transfer. Original path.
  • NO VOLUME (the default now)            → reach the SAME volume over its S3 API.

Why S3 became the default: attaching a RunPod network volume pins the endpoint to that volume's
single datacenter (EU-RO-1 for havah-vol). That collapsed GPU availability to Low Supply /
Unavailable on every tier, and jobs sat queued with zero workers. Unattached, the endpoint runs in
ANY datacenter on High-Supply GPUs. The volume's S3 endpoint and its filesystem mount are the same
storage — verified coherent both ways: an object PUT via S3 appears instantly on the portal pod's
mount, and a file written on the mount is readable through S3. So the PORTAL IS UNCHANGED: it
still preps scenes onto its mounted volume and reads finished PNGs out of out_dir.

Job input (paths are RELATIVE to the volume root — identical under both transports):
    {
      "scenes_root": "projects/<cid>/<pid>/scenes/train",  # prepped scenes the portal wrote
      "out_dir":     "projects/<cid>/<pid>/outputs",        # where enhanced PNGs go
      "scene_map":   {"scene_00000": "projects/<cid>/<pid>/brackets/<stem>", ...}
                     # S3 transport only: the REAL prefix of each scene. Required because the
                     # on-volume scenes/train/<scene> entries are symlinks and S3 listing does not
                     # follow them (GetObject does; ListObjects doesn't). Absent → list scenes_root.
      "weight":      "<file in weights/>"   (REQUIRED — supplied by the private portal)
      "sr":          "<file in weights/>"   (optional super-resolution model in weights/)
      "sky_mode":    "original"             (optional)
      "sr_strength": 1.0                    (optional)
    }
Returns: {ok, returncode, transport, outputs:[...], new:[...], log_tail, err_tail}

Endpoint env for the S3 transport:
    RUNPOD_S3_KEY / RUNPOD_S3_SECRET   (RunPod → Settings → S3 API Keys; set as endpoint secrets)
    HAVAH_S3_ENDPOINT  default https://s3api-eu-ro-1.runpod.io
    HAVAH_S3_BUCKET    default rru7ojhsr7   (= the network volume id)

The portal preps scenes (CPU) and submits one job per scene/batch; RunPod runs many workers in
PARALLEL, which is what gives multi-user / multi-GPU concurrency.
"""
import os
import sys
import json
import glob
import time
import shutil
import threading
import subprocess
from concurrent.futures import ThreadPoolExecutor

import runpod

# ── transport A: mounted volume (only when the endpoint actually has one attached) ────────────
VOL = os.environ.get("HAVAH_VOLUME", "/runpod-volume")
VOLUME_MOUNTED = os.path.isdir(VOL)

# ── transport B: the same volume over its S3 API (no mount → no datacenter pin) ───────────────
S3_ENDPOINT = os.environ.get("HAVAH_S3_ENDPOINT", "https://s3api-eu-ro-1.runpod.io")
S3_BUCKET = os.environ.get("HAVAH_S3_BUCKET", "rru7ojhsr7")
S3_REGION = os.environ.get("HAVAH_S3_REGION", "EU-RO-1")
XFER_THREADS = int(os.environ.get("HAVAH_S3_THREADS", "8"))

# Cache root. Survives WARM invocations of the same container, so the code (~3 MB) and weights
# (~250 MB) are fetched once per COLD START, not once per photo.
CACHE = os.environ.get("HAVAH_CACHE", "/tmp/havah")
_CACHE_LOCK = threading.Lock()
_code_ready = False
_s3_client = None


def _log(msg):
    print(f"[worker] {msg}", flush=True)


# ── S3 helpers ────────────────────────────────────────────────────────────────────────────────
# RunPod's S3 gateway rejects head_object / download_file with 403 Forbidden — get_object,
# list_objects_v2 and upload_fileobj are the supported calls. Don't "simplify" these back to
# download_file; it will 403 in production.
def _s3():
    global _s3_client
    if _s3_client is None:
        import boto3
        from botocore.config import Config
        key = os.environ.get("RUNPOD_S3_KEY", "").strip()
        sec = os.environ.get("RUNPOD_S3_SECRET", "").strip()
        if not (key and sec):
            raise RuntimeError(
                "RUNPOD_S3_KEY / RUNPOD_S3_SECRET are not set on this endpoint — with no network "
                "volume mounted, the worker cannot reach the storage without them.")
        _s3_client = boto3.client(
            "s3", endpoint_url=S3_ENDPOINT, aws_access_key_id=key, aws_secret_access_key=sec,
            region_name=S3_REGION,
            config=Config(signature_version="s3v4", max_pool_connections=XFER_THREADS * 2,
                          retries={"max_attempts": 5, "mode": "standard"}))
    return _s3_client


def _list(prefix):
    """Every object key under `prefix`, recursive. Directories are not objects here."""
    keys, token = [], None
    while True:
        kw = {"Bucket": S3_BUCKET, "Prefix": prefix}
        if token:
            kw["ContinuationToken"] = token
        r = _s3().list_objects_v2(**kw)
        for o in r.get("Contents", []):
            if not o["Key"].endswith("/"):
                keys.append((o["Key"], o.get("Size", 0)))
        if not r.get("IsTruncated"):
            return keys
        token = r.get("NextContinuationToken")


def _get_file(key, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    body = _s3().get_object(Bucket=S3_BUCKET, Key=key)["Body"]
    with open(dest, "wb") as f:
        shutil.copyfileobj(body, f, length=8 * 1024 * 1024)
    return os.path.getsize(dest)


def _pull_tree(prefix, dest_root):
    """Download everything under `prefix` into dest_root, preserving layout.
    Returns (file_count, bytes).

    NOTE on symlinks (measured 2026-07-29 against the live gateway): RunPod's S3 view does NOT
    descend into a symlinked directory when LISTING — the link shows up as one tiny object and
    listing its prefix returns 0 keys — but GetObject DOES resolve symlinks. The portal archives
    each prepped scene to brackets/<stem>/ and leaves scenes/train/scene_00000 as a symlink to it,
    so listing scenes_root alone finds nothing to download. That's why the portal sends an explicit
    `scene_map` (scene name → real volume prefix); this function is only ever pointed at REAL
    directories. Keys that turn out to be directories are skipped rather than failing the job."""
    prefix = prefix.strip("/") + "/"
    entries = _list(prefix)
    if not entries:
        return 0, 0

    def _one(item):
        key, _size = item
        try:
            return _get_file(key, os.path.join(dest_root, key[len(prefix):]))
        except Exception as exc:
            if "is a directory" in str(exc):
                _log(f"skipped {key} (directory/symlink, not an object)")
                return 0
            raise

    count = total = 0
    with ThreadPoolExecutor(max_workers=XFER_THREADS) as ex:
        for n in ex.map(_one, entries):
            if n:
                count += 1
                total += n
    return count, total


def _pull_scenes(inp, dest_root):
    """Materialise the run's scenes locally. Prefers the portal's explicit `scene_map`
    ({"scene_00000": "projects/<cid>/<pid>/brackets/<stem>", ...}) because the on-volume
    scenes/train/<scene> entries are symlinks that S3 listing can't follow. Falls back to listing
    scenes_root for older portals / un-archived layouts."""
    smap = inp.get("scene_map") or {}
    if smap:
        count = total = 0
        for name, prefix in sorted(smap.items()):
            c, b = _pull_tree(prefix, os.path.join(dest_root, name))
            if c == 0:
                raise RuntimeError(f"scene {name}: nothing found under s3://{S3_BUCKET}/{prefix}")
            count += c
            total += b
        return count, total
    return _pull_tree(inp["scenes_root"], dest_root)


def _push_files(paths, out_prefix):
    """Upload finished PNGs back to out_dir on the volume — where the portal already looks for
    them, so /status, the progress bar and per-photo credit settlement work unchanged."""
    out_prefix = out_prefix.strip("/")

    def _one(p):
        with open(p, "rb") as f:
            _s3().upload_fileobj(f, S3_BUCKET, f"{out_prefix}/{os.path.basename(p)}")
        return os.path.basename(p)

    with ThreadPoolExecutor(max_workers=XFER_THREADS) as ex:
        return sorted(ex.map(_one, paths))


# ── code + weights (cached for the life of the container) ─────────────────────────────────────
def _ensure_code():
    """Fetch the pipeline modules once per cold start. Deliberately NOT baked into the image —
    this is the proprietary code, and keeping it on the private volume is the point of the
    bootstrap."""
    global _code_ready
    code_dir = os.path.join(CACHE, "code")
    with _CACHE_LOCK:
        if _code_ready and os.path.exists(os.path.join(code_dir, "infer_scenes.py")):
            return code_dir
        t = time.time()
        n, b = _pull_tree("code", code_dir)
        if not os.path.exists(os.path.join(code_dir, "infer_scenes.py")):
            raise RuntimeError(
                f"infer_scenes.py not found under s3://{S3_BUCKET}/code/ ({n} files fetched)")
        _log(f"code: {n} modules, {b/1e6:.1f} MB in {time.time()-t:.1f}s")
        _code_ready = True
        return code_dir


def _ensure_weight(name):
    """Model filenames are supplied per job by the private portal, never hardcoded here."""
    base = os.path.basename(name)
    dest = os.path.join(CACHE, "weights", base)
    with _CACHE_LOCK:
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            return dest
        t = time.time()
        n = _get_file(f"weights/{base}", dest)
        _log(f"weight {base}: {n/1e6:.1f} MB in {time.time()-t:.1f}s")
        return dest


def _gpu_probe():
    """(name, used_MB) for this worker's GPU, or (None, 0). Sampled during inference to get a peak.

    The endpoint currently offers only 96/80/32 GB PRO cards ($3.49-$4.55/hr) and one worker sat
    THROTTLED because none were free. Knowing the real high-water mark is what lets cheaper, more
    plentiful tiers be enabled — so the worker reports it instead of leaving it to guesswork."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used",
                            "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        name, used = r.stdout.strip().splitlines()[0].split(",")
        return name.strip(), int(used)
    except Exception:
        return None, 0


def _gpu_info(peak_mb):
    name, _ = _gpu_probe()
    return f"gpu {name or '?'} peak {peak_mb/1024:.1f} GiB" if peak_mb else f"gpu {name or '?'}"


def _build_cmd(code_dir, scenes_root, out_dir, weight, sr, inp):
    """The SAME invocation the portal uses locally (see portal_backend process())."""
    cmd = [
        "python", "-u", os.path.join(code_dir, "infer_scenes.py"),
        "--scenes_root", scenes_root, "--out_dir", out_dir,
        "--stage1", weight, "--stage2", weight,
        "--base", "64", "--tile_size", "2048", "--overlap", "512", "--infer_long_edge", "2048",
        "--native_out",
        "--sky_mode", inp.get("sky_mode", "original"), "--bf16",
    ]
    if sr and os.path.exists(sr):
        cmd += ["--sr_model", sr, "--sr_strength", str(inp.get("sr_strength", 1.0)),
                "--sr_luma_only", "1"]
    return cmd


def _sky_scene_index(scenes_local):
    """stem -> (mid.tif, dark.tif, iso) over the scenes this worker already downloaded.

    Mirrors portal_backend._scene_index(): the output PNG is named after the scene's
    `mid_source_name`, and the sky matte is keyed from the MID bracket plus the DARKEST one
    (u2, falling back to u1) — at -2EV the sky is the only bright content, which is what keeps the
    matte off white siding."""
    idx = {}
    try:
        names = sorted(os.listdir(scenes_local))
    except Exception:
        return idx
    for name in names:
        d = os.path.join(scenes_local, name)
        mf = os.path.join(d, "manifest.json")
        if not os.path.isfile(mf):
            continue
        try:
            with open(mf) as fh:
                m = json.load(fh)
        except Exception:
            continue
        stem = os.path.splitext(os.path.basename(m.get("mid_source_name") or ""))[0]
        if not stem or stem in idx:
            continue
        isos = [fr.get("iso") for fr in (m.get("frames") or []) if fr.get("iso")]
        iso = float(isos[len(isos) // 2]) if isos else None
        mid = os.path.join(d, "inputs", "mid.tif")
        dark = next((c for c in (os.path.join(d, "inputs", "u2.tif"),
                                 os.path.join(d, "inputs", "u1.tif")) if os.path.isfile(c)), None)
        idx[stem] = (mid if os.path.isfile(mid) else None, dark, iso)
    return idx


def _build_sky_mattes(code_dir, scenes_local, out_local, produced, out_dir):
    """Build the transparent-sky matte for every photo this job just produced, and upload it to
    outputs/.skycache/ — exactly what the portal's _pregen_sky() writes, so the portal and the
    editor need no changes and simply find it already there.

    WHY HERE: the portal ran SegFormer on its own 2 vCPUs, ~71s per 20 photos, on the same box
    serving requests — it was a prime suspect in the 2026-08-04 OOM kill. This worker already has
    the GPU, the pre-baked SegFormer weights, AND the mid/u2 TIFs downloaded for the inference, so
    the matte costs almost nothing extra and needs no second transfer.

    Never fails the job: an enhance that delivered photos is a success even if a matte could not
    be built. The portal still generates lazily for anything missing. (Daniel, 2026-08-04)"""
    import numpy as np
    import cv2
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    from sky_enhance import sky_alpha, _local_sky_color

    def _tif01(path):
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            return None
        img = img.astype(np.float32) / (65535.0 if img.dtype == np.uint16 else 255.0)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    idx = _sky_scene_index(scenes_local)
    cache_dir = os.path.join(out_local, ".skycache")
    os.makedirs(cache_dir, exist_ok=True)
    made = none = 0
    files = []
    t0 = time.time()
    for p in produced:
        stem = os.path.splitext(os.path.basename(p))[0]
        mid_p, dark_p, iso = idx.get(stem, (None, None, None))
        if not mid_p:
            continue                                   # no brackets for this shot — leave it lazy
        try:
            bgr = cv2.imread(p, cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            out01 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            mid01 = _tif01(mid_p)
            if mid01 is None:
                continue
            dark01 = _tif01(dark_p) if dark_p else None
            m, _horizon, reason = sky_alpha(out01, mid01, iso=iso, dark01=dark01,
                                            min_sky_l=55.0, semantic=True)
            if m is None:
                f = os.path.join(cache_dir, stem + "__fg.none")
                with open(f, "w") as fh:
                    fh.write("No sky found here - " + (reason or "interior"))
                files.append(f); none += 1
                continue
            # Bake spill removal into the foreground colours so straight-alpha source-over in the
            # browser reproduces the server-side unmix exactly (see portal _pregen_sky).
            oldsky = _local_sky_color(out01, m)
            fg_rgb = np.clip(out01 + (4.0 * m * m)[:, :, None] * (out01 - oldsky), 0.0, 1.0)
            rgba = np.dstack([(fg_rgb * 255).round().astype(np.uint8),
                              ((1.0 - m) * 255).round().astype(np.uint8)])
            bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
            fpng = os.path.join(cache_dir, stem + "__fg.png")
            fwebp = os.path.join(cache_dir, stem + "__fg_webpq.webp")
            cv2.imwrite(fpng, bgra)                                          # master
            cv2.imwrite(fwebp, bgra, [cv2.IMWRITE_WEBP_QUALITY, 95])         # what the client asks for
            files += [fpng, fwebp]; made += 1
        except Exception as exc:
            _log(f"sky matte {stem}: {exc}")
    if files:
        _push_files(files, out_dir.strip("/") + "/.skycache")
    _log(f"sky mattes: {made} built, {none} without sky, of {len(produced)} photo(s) "
         f"in {time.time()-t0:.1f}s")
    return made


def handler(job):
    t_start = time.time()
    inp = job.get("input", {}) or {}
    if not inp.get("scenes_root") or not inp.get("out_dir"):
        return {"ok": False, "error": "scenes_root and out_dir are required"}
    if not inp.get("weight"):
        return {"ok": False, "error": "weight is required (portal supplies the model filename)"}

    # ── Transport A: volume mounted → operate in place, no transfer (original proven path) ────
    if VOLUME_MOUNTED:
        code_dir = f"{VOL}/code"
        scenes_root = os.path.join(VOL, inp["scenes_root"].lstrip("/"))
        out_dir = os.path.join(VOL, inp["out_dir"].lstrip("/"))
        os.makedirs(out_dir, exist_ok=True)
        weight = os.path.join(VOL, "weights", os.path.basename(inp["weight"]))
        sr = os.path.join(VOL, "weights", os.path.basename(inp["sr"])) if inp.get("sr") else None
        if not os.path.isdir(scenes_root):
            return {"ok": False, "error": f"scenes_root not found on volume: {scenes_root}"}
        if not os.path.exists(weight):
            return {"ok": False, "error": f"weight not found on volume: {weight}"}
        before = set(glob.glob(f"{out_dir}/*.png"))
        proc = subprocess.run(_build_cmd(code_dir, scenes_root, out_dir, weight, sr, inp),
                              cwd=code_dir, capture_output=True, text=True)
        after = set(glob.glob(f"{out_dir}/*.png"))
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "transport": "volume",
            "outputs": sorted(os.path.basename(p) for p in after),
            "new": sorted(os.path.basename(p) for p in (after - before)),
            "log_tail": (proc.stdout or "")[-4000:],
            "err_tail": (proc.stderr or "")[-4000:],
        }

    # ── Transport B: no volume → pull over S3, run locally, push the results back ─────────────
    work = os.path.join("/tmp", f"job_{job.get('id') or int(time.time() * 1000)}")
    scenes_local = os.path.join(work, "scenes")
    out_local = os.path.join(work, "outputs")
    try:
        os.makedirs(out_local, exist_ok=True)
        code_dir = _ensure_code()
        weight = _ensure_weight(inp["weight"])
        sr = _ensure_weight(inp["sr"]) if inp.get("sr") else None

        t = time.time()
        n_files, n_bytes = _pull_scenes(inp, scenes_local)
        t_down = time.time() - t
        if n_files == 0:
            return {"ok": False, "transport": "s3",
                    "error": f"no scene files under s3://{S3_BUCKET}/{inp['scenes_root']}"}
        _log(f"scenes: {n_files} files, {n_bytes/1e6:.1f} MB in {t_down:.1f}s")

        t = time.time()
        peak_vram = 0
        proc = subprocess.Popen(_build_cmd(code_dir, scenes_local, out_local, weight, sr, inp),
                                cwd=code_dir, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True)
        while proc.poll() is None:            # sample VRAM while it runs to get a real high-water
            time.sleep(2)
            peak_vram = max(peak_vram, _gpu_probe()[1])
        out, err = proc.communicate()
        t_infer = time.time() - t

        produced = sorted(glob.glob(f"{out_local}/*.png"))
        t = time.time()
        uploaded = _push_files(produced, inp["out_dir"]) if produced else []
        t_up = time.time() - t

        # Mattes AFTER the photos are safely uploaded, so a failure here can never cost a delivery.
        sky_made = 0
        if produced and int(inp.get("sky_matte", 1)):
            try:
                sky_made = _build_sky_mattes(code_dir, scenes_local, out_local, produced,
                                             inp["out_dir"])
            except Exception as exc:
                _log(f"sky mattes skipped: {exc}")

        n_sc = len(inp.get("scene_map") or {}) or 1
        timing = (f"[worker] {n_sc} scene(s) | transfer-in {t_down:.1f}s ({n_bytes/1e6:.0f} MB) | "
                  f"inference {t_infer:.1f}s ({t_infer/max(1, n_sc):.1f}s/scene) | "
                  f"transfer-out {t_up:.1f}s ({len(uploaded)} png) | "
                  f"total {time.time()-t_start:.1f}s | {_gpu_info(peak_vram)}")
        _log(timing)
        return {
            "ok": proc.returncode == 0 and bool(uploaded),
            "returncode": proc.returncode,
            "transport": "s3",
            "outputs": uploaded,
            "new": uploaded,
            "scenes": n_sc,
            "sky_mattes": sky_made,
            "peak_vram_mb": peak_vram,
            "log_tail": ((out or "") + "\n" + timing)[-4000:],
            "err_tail": (err or "")[-4000:],
        }
    except Exception as exc:
        import traceback
        return {"ok": False, "transport": "s3", "error": str(exc),
                "err_tail": traceback.format_exc()[-4000:]}
    finally:
        shutil.rmtree(work, ignore_errors=True)       # keep /tmp clean for the next warm job


if __name__ == "__main__":
    _log(f"starting — transport={'volume' if VOLUME_MOUNTED else 's3'} "
         f"bucket={S3_BUCKET} endpoint={S3_ENDPOINT}")
    runpod.serverless.start({"handler": handler})
