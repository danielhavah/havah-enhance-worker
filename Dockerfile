# HAVAH enhance worker — GENERIC image. Contains ONLY dependencies + the thin bootstrap handler.
# The real pipeline code and the model weights live on the PRIVATE network volume and are loaded
# at runtime (see handler.py). Nothing proprietary is baked into this image.
#
# Base: torch 2.8 + CUDA 12.8 (cuDNN9). CUDA 12.8 = Blackwell support (RTX 5090, RTX PRO 6000
# Blackwell — the same GPU class the pipeline was TRAINED on). weights_only defaults to True on
# torch>=2.6, but infer_scenes.py already passes weights_only=False on every torch.load, so the
# cam16 checkpoints load cleanly.
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

# System libs: opencv needs libGL + glib; rawpy/lensfunpy wheels bundle their own C libs.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Pre-bake the SegFormer sky-matte model ────────────────────────────────────────────────────
# sky_segment.py calls from_pretrained() at first use, and handler.py spawns a FRESH python per
# job, so this was paid once per photo — and on a cold container it is a network fetch inside the
# request path, which also makes the sky matte depend on HuggingFace being reachable.
ENV HF_HOME=/opt/hf HF_HUB_OFFLINE=0
RUN python -c "from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor; \
    m='nvidia/segformer-b0-finetuned-ade-512-512'; \
    SegformerImageProcessor.from_pretrained(m); SegformerForSemanticSegmentation.from_pretrained(m)" \
    && du -sh /opt/hf

COPY handler.py .

# RunPod Serverless entrypoint (runpod.serverless.start blocks and polls for jobs).
CMD ["python", "-u", "handler.py"]
