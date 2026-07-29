# HAVAH enhance — RunPod Serverless worker

This folder is the **entire distributable image**. It contains no proprietary HAVAH code:
just dependencies (`requirements.txt`), a CUDA base (`Dockerfile`), and a thin bootstrap
(`handler.py`) that loads the real pipeline + weights from the **private network volume** at
runtime. If this image ever leaked, it would do nothing without the volume.

```
serverless/
  handler.py         ← bootstrap: runs /runpod-volume/code/infer_scenes.py on the GPU
  Dockerfile         ← torch2.4.1-cuda12.4 base + deps + handler
  requirements.txt   ← generic pip deps only (torch/torchvision come from the base image)
```

**On the private volume `havah-vol` (`/runpod-volume`), already uploaded:**
- `code/` — the 9 pipeline modules (infer_scenes + models). Re-push with `runpod_s3.py`.
- `weights/` — `havah_v5_mdta_cam16_full2_ema_dists0.0324_20260718.pt` + `hat_real_gan_x4_sharper.pth`.

---

## Build + push the image

The image is deps-only, so a **private Docker Hub repo** is the simplest home. Two ways to build:

### A) Local Docker (no GitHub) — recommended if you have Docker Desktop
```bash
cd serverless
# Mac is ARM; RunPod GPUs are amd64 — cross-build with buildx:
docker buildx build --platform linux/amd64 -t <dockerhub-user>/havah-enhance:1 --push .
```
(`--push` needs `docker login` first. Make the repo private in Docker Hub settings.)

### B) Code-free public GitHub repo — if you don't have Docker
This folder has **zero AI code**, so it is safe to put in a public repo and let RunPod build it —
your pipeline and weights never leave the volume. Push ONLY `serverless/` (not the project root),
then in RunPod → Serverless → New Endpoint → "Import Git Repository".

---

## Create the endpoint (RunPod → Serverless)

1. **Deploy from a Docker image** → `<dockerhub-user>/havah-enhance:1` (add registry creds if private).
2. **GPU**: RTX 4090 (24 GB — ample for 2048 + HAT).
3. **Network volume**: attach `havah-vol` (mounts at `/runpod-volume`).
4. **Workers**: min 0 (scale-to-zero, no idle cost), **max 10** (up to 10 GPUs run in parallel; extra jobs queue).
5. Grab the **Endpoint ID** + create a RunPod **API key** → put both in the portal's env
   (`.portal_oauth.env` or a new `.runpod_api.env`), never in code.

## Test it (from the portal host)
```bash
curl -s https://api.runpod.ai/v2/<ENDPOINT_ID>/runsync \
  -H "Authorization: Bearer $RUNPOD_API_KEY" -H "Content-Type: application/json" \
  -d '{"input":{"scenes_root":"projects/<pid>/scenes/train","out_dir":"projects/<pid>/outputs"}}'
```
Expect `{"ok":true,"new":[...png],...}`. The portal preps scenes to the volume, POSTs one job per
scene, polls `/status/<id>`, then reads the PNGs back from the volume.
