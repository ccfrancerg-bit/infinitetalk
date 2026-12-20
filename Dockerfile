# syntax=docker/dockerfile:1

# --- Étage build : environnement ComfyUI + nœuds + SageAttention (arch 12.0) + huggingface_hub ---
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel AS build

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /workspace

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY scripts/setup-prod.sh /workspace/scripts/setup-prod.sh
COPY scripts/patches /workspace/scripts/patches
RUN chmod +x /workspace/scripts/setup-prod.sh \
    && IT_ENV_ONLY=1 /workspace/scripts/setup-prod.sh

# Vérifications au build : l'image ne doit pas être publiée si les imports échouent.
RUN /workspace/venv/bin/python -c "import sageattention; print('sageattention import OK')" \
    && /workspace/venv/bin/python -c "import hf_xet; print('hf_xet import OK')"

# --- Étage final : runtime propre (sans CUDA devel ni outils de compilation) ---
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime AS final

ENV DEBIAN_FRONTEND=noninteractive \
    PATH="/workspace/venv/bin:${PATH}"

WORKDIR /workspace

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        git ffmpeg aria2 wget curl build-essential python3-dev \
        libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /workspace /workspace
COPY scripts/boot.sh /workspace/scripts/boot.sh
COPY scripts/worker.py /workspace/scripts/worker.py
COPY scripts/generate.py /workspace/scripts/generate.py
RUN chmod +x /workspace/scripts/boot.sh /workspace/scripts/worker.py /workspace/scripts/generate.py

# Test au build : si cv2 manque (ou une lib système), le build échoue.
RUN /workspace/venv/bin/python -c "import cv2; print('cv2 import OK')"

# 8189 = serveur HTTP des logs /workspace/logs. ComfyUI reste sur 127.0.0.1:8188.
EXPOSE 8189

ENTRYPOINT ["/workspace/scripts/boot.sh"]
