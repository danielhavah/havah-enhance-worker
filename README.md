# HAVAH enhance — RunPod Serverless worker

This folder is the **entire distributable image**. It contains no proprietary HAVAH code:
just dependencies (`requirements.txt`), a CUDA base (`Dockerfile`), and a thin bootstrap
(`handler.py`) that loads the real pipeline + weights from the **private network volume** at
runtime. If this image ever leaked, it would do nothing without the volume.

```
serverless/
  handler.py         ← bootstrap: fetches code+weights+scenes, runs infer_scenes.py on the GPU
  Dockerfile         ← torch 2.8.0-cuda12.8 base (Blackwell-capable) + deps + handler
  requirements.txt   ← generic pip deps only (torch/torchvision come from the base image)
```

**On the private volume `havah-vol`, already uploaded:**
- `code/` — the pipeline modules (infer_scenes + models). Re-push with `runpod_s3.py`.
- `weights/` — `havah_v5_mdta_cam16_full2_ema_dists0.0324_20260718.pt` + `hat_real_gan_x4_sharper.pth`.

---

## ⚠️ DO NOT attach the network volume to this endpoint (2026-07-29)

Attaching a RunPod network volume **pins the endpoint to that volume's single datacenter**
(EU-RO-1 for `havah-vol`). Measured consequence: every GPU tier dropped to *Low Supply* or
*Unavailable*, workers cycled `initializing → ready → throttled`, and jobs sat queued with **zero
workers for 25+ minutes**. Unattached, the same account sees *High Supply* on 24 GB, 24 GB PRO and
80 GB PRO.

So the worker now reaches the **same volume over its S3 API** instead of mounting it. Verified
against the live gateway: an object PUT via S3 appears instantly on the portal pod's `/workspace`
mount, and a file written on the mount is readable through S3 — one storage, two views.

`handler.py` supports **both transports** and picks automatically:

| Condition | Transport | Behaviour |
|---|---|---|
| `/runpod-volume` exists | `volume` | reads/writes in place, zero transfer (original path) |
| no volume mounted | `s3` | pulls code/weights/scenes, runs, pushes PNGs back |

Measured S3 transport cost (in-datacenter, per photo): scene in **176 MB / 2.2s**, weights
**259 MB / 3.8s on cold start only** (cached warm), PNG out **< 1s**. Against ~47s of inference
that's noise — and it buys the entire GPU fleet.

### The symlink trap (why `scene_map` exists)

The portal archives each prepped scene to `brackets/<stem>/` and leaves
`scenes/train/scene_00000` as a **symlink** to it. Measured against RunPod's S3 gateway:

- **ListObjects does NOT follow symlinks** — listing the scene prefix returns 0 keys
- **GetObject DOES follow symlinks** — fetching a file through the symlinked path works

So a worker can *read* the scene but cannot *discover* it. The portal therefore sends an explicit
`scene_map` (`{"scene_00000": "projects/<cid>/<pid>/brackets/<stem>"}`) built at archive time.
Don't remove it, and don't "fix" `_pull_tree` to recurse into symlinks — listing can't see them.

---

## Endpoint setup (RunPod → Serverless)

1. **Source**: this repo (`github.com/danielhavah/havah-enhance-worker`) — RunPod rebuilds on push.
2. **GPU**: pick High-Supply tiers now that no volume pins the region. Suggested priority:
   32 GB PRO (Blackwell, proven ~47s/scene) → 80 GB PRO → 24 GB PRO. 24 GB is ample for 2048 + HAT.
3. **Network volume**: **none** — see above.
4. **Workers**: min 0 (scale-to-zero, no idle cost), max ≥ 10 for real client concurrency.
5. **Environment variables** (Settings → Secrets, then reference them on the endpoint):
   - `RUNPOD_S3_KEY`, `RUNPOD_S3_SECRET` — from RunPod → Settings → S3 API Keys.
     Same pair as the portal's `.runpod_s3.env`. **Required** — without a mounted volume the
     worker has no other way to reach storage, and it fails fast with a clear message.
   - `HAVAH_S3_ENDPOINT` — optional, defaults to `https://s3api-eu-ro-1.runpod.io`
   - `HAVAH_S3_BUCKET` — optional, defaults to `rru7ojhsr7` (the volume id)
6. Take the **Endpoint ID** and put it in `HAVAH_RUNPOD_ENDPOINT` in **both**
   `HAVAH_AI/.runpod_api.env` (Mac) and `/workspace/.portal_secrets.env` (portal pod), then
   restart the portal.

## Test it
```bash
curl -s https://api.runpod.ai/v2/<ENDPOINT_ID>/runsync \
  -H "Authorization: Bearer $RUNPOD_API_KEY" -H "Content-Type: application/json" \
  -d '{"input":{"scenes_root":"projects/<cid>/<pid>/scenes/train",
                "out_dir":"projects/<cid>/<pid>/outputs",
                "scene_map":{"scene_00000":"projects/<cid>/<pid>/brackets/<stem>"},
                "weight":"havah_v5_mdta_cam16_full2_ema_dists0.0324_20260718.pt",
                "sr":"hat_real_gan_x4_sharper.pth"}}'
```
Expect `{"ok":true,"transport":"s3","new":[...png],...}`. The `log_tail` carries a timing
breakdown (`transfer-in | inference | transfer-out | total`) — useful for confirming that
cross-datacenter transfer stays small relative to inference.
