# HAVAH enhance worker — GENERIC image. Contains ONLY dependencies + the thin bootstrap handler.
# The real pipeline code and the model weights live on the PRIVATE network volume and are loaded
# at runtime (see handler.py). Nothing proprietary is baked into this image, so it is safe even if
# the image is ever pulled — it does nothing without the volume.
#
# Base: torch 2.4.1 + torchvision + CUDA 12.4 (weights_only defaults to False here, so the .pt
# checkpoints load without needing safe-globals allow-listing).
FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime

# System libs: opencv needs libGL + glib; rawpy/lensfunpy wheels bundle their own C libs (libraw,
# lensfun) so nothing else is required.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY handler.py .

# RunPod Serverless entrypoint (runpod.serverless.start blocks and polls for jobs).
CMD ["python", "-u", "handler.py"]
