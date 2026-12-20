# infinitetalk

Image Docker et scripts de la machine GPU pour **InfiniteTalk / Wan 2.1 + ComfyUI** (RTX 5090 / RTX PRO, architecture 12.0).

Aucun secret n'est présent dans ce dépôt : les clés et jetons passent uniquement par des variables d'environnement.

## Contenu

- `Dockerfile` en deux étages :
  - **build** : `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel`, lance `scripts/setup-prod.sh` avec
    `IT_ENV_ONLY=1` (ComfyUI dans `/workspace/ComfyUI`, venv `/workspace/venv`
    `--system-site-packages`, les 4 nœuds `ComfyUI-WanVideoWrapper`, `ComfyUI-KJNodes`,
    `ComfyUI-VideoHelperSuite`, `ComfyUI-Frame-Interpolation` avec leurs requirements,
    SageAttention 2.2.0 compilée pour `TORCH_CUDA_ARCH_LIST=12.0`, `huggingface_hub[cli,hf_xet]>=0.32`).
    Vérifie `import sageattention` et `import hf_xet`.
  - **final** : `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime`, copie `/workspace`, installe
    `git ffmpeg aria2 wget curl libgl1 libglib2.0-0 libsm6 libxext6 libxrender1`, vérifie
    `import cv2` au build.
- `scripts/setup-prod.sh` : idempotent. Télécharge les 7 modèles (~33 Go, jamais dans l'image)
  dans `/workspace/ComfyUI/models` avec `aria2c -x16 -s16 -c` puis repli `huggingface_hub`
  authentifié par `HF_TOKEN`, vérifie les tailles plancher et l'absence de `.aria2`, puis démarre
  ComfyUI sur `127.0.0.1:8188` (jamais exposé).
- `scripts/boot.sh` : point d'entrée. Sert uniquement `/workspace/logs` en HTTP sur le port `8189`,
  lance `setup-prod.sh`, vérifie ComfyUI, puis boucle sur `scripts/worker.py`. Si ComfyUI ne
  démarre pas, demande l'arrêt de la machine.
- `scripts/worker.py` : boucle `/claim`, téléchargement image/audio, `generate.py`, dépôt PUT curl
  avec rejeu (4 essais / 960 s max ; jamais sur refus net), progression toutes les 45 s, `/free`
  après chaque travail, `/complete`, arrêt après `IDLE_EXIT_SECONDS` sans travail.
- `scripts/generate.py` : graphe ComfyUI InfiniteTalk Single (Wan 2.1 I2V fp8 + LoRA lightx2v +
  InfiniteTalk Single, steps 4, euler, shift 3, audio_scale 1.0, blockswap 10/20, colormatch mkl,
  attention sageattn sur Blackwell sinon sdpa, jamais SageAttention 3 ni torch.compile), fenêtres
  81 + 72k à 25 i/s, audio complété de silence, RIFE x2 si la mémoire libre couvre 3 x les images
  (marge 1,6), rejeu sans RIFE en cas d'échec d'interpolation.
- `.github/workflows/build-image.yml` : construit et pousse
  `ghcr.io/[compte]/infinitetalk-comfy:latest` quand `Dockerfile` ou `scripts/setup-prod.sh` change.

## Variables d'environnement

| Variable | Rôle |
| --- | --- |
| `HF_TOKEN` | jeton Hugging Face pour le repli `huggingface_hub` (et l'en-tête aria2c) |
| `MACHINE_SHUTDOWN_URL` (+ `MACHINE_SHUTDOWN_TOKEN` optionnel) | endpoint POST d'arrêt demandé au serveur |
| `SERVER_URL` + `MACHINE_ID` (+ `SERVER_TOKEN` optionnel) | variante : `POST ${SERVER_URL}/machines/${MACHINE_ID}/shutdown` |
| `WORKER_SCRIPT` | chemin du script worker (défaut `/workspace/worker.py`) |
| `WORKER_RESTART_DELAY` | pause avant relance du worker (défaut 5 s) |
| `LOG_HTTP_PORT` | port du serveur de logs (défaut 8189) |

Sans endpoint d'arrêt configuré, `boot.sh` tente `shutdown -h now` (puis `poweroff`).

## Modèles téléchargés (dans `/workspace/ComfyUI/models`)

| Dépôt Hugging Face | Fichier distant | Destination |
| --- | --- | --- |
| `Kijai/WanVideo_comfy_fp8_scaled` | `I2V/Wan2_1-I2V-14B-720p_fp8_e4m3fn_scaled_KJ.safetensors` | `diffusion_models/` |
| `Kijai/WanVideo_comfy_fp8_scaled` | `InfiniteTalk/Wan2_1-InfiniteTalk-Single_fp8_e4m3fn_scaled_KJ.safetensors` | `diffusion_models/InfiniteTalk/` |
| `Kijai/wav2vec2_safetensors` | `wav2vec2-chinese-base_fp16.safetensors` | `wav2vec2/` |
| `Kijai/WanVideo_comfy` | `umt5-xxl-enc-bf16.safetensors` | `text_encoders/` |
| `Kijai/WanVideo_comfy` | `Wan2_1_VAE_bf16.safetensors` | `vae/` |
| `Comfy-Org/Wan_2.1_ComfyUI_repackaged` | `split_files/clip_vision/clip_vision_h.safetensors` | `clip_vision/` |
| `Kijai/WanVideo_comfy` | `Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors` | `loras/` |

Planchers de taille : 14 Go (I2V), 5 Go (umt5), 1 Go (InfiniteTalk, clip_vision), 100 Mo (autres).
Un fichier n'est considéré présent que sans `.aria2` à côté et au-dessus du plancher.

## Build local (optionnel)

```bash
docker build -t infinitetalk-comfy:latest .
```
