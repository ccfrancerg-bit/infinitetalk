#!/usr/bin/env python3
"""
generate.py — soumet à ComfyUI le graphe InfiniteTalk Single (ComfyUI-WanVideoWrapper)
et récupère le MP4 final.

Réglages fixes :
  Wan2_1-I2V-14B-720p_fp8_e4m3fn_scaled_KJ + LoRA lightx2v + InfiniteTalk Single
  steps 4, scheduler euler, shift 3, audio_scale 1.0, colormatch mkl
  attention sageattn sur Blackwell (sdpa sinon) — jamais SageAttention 3 ni torch.compile
  blockswap 10 (20 sur carte 24 Go)
  prompt neutre fixe

Fenêtres : 81 + 72k images à 25 i/s ; l'audio est complété de silence jusqu'à la fin de fenêtre.
RIFE x2 (25 → 50 i/s) seulement si la mémoire libre couvre 3 x les images du travail (marge 1,6).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

COMFY_URL = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188").rstrip("/")
WS_URL = COMFY_URL.replace("http://", "ws://").replace("https://", "wss://")
COMFY_DIR = Path(os.environ.get("COMFYUI_DIR", "/workspace/ComfyUI"))
COMFY_INPUT_DIR = Path(os.environ.get("COMFYUI_INPUT_DIR", str(COMFY_DIR / "input")))
COMFY_OUTPUT_DIR = Path(os.environ.get("COMFYUI_OUTPUT_DIR", str(COMFY_DIR / "output")))

FPS = 25
FRAME_WINDOW = 81
MOTION_FRAME = 9
FRAME_STRIDE = FRAME_WINDOW - MOTION_FRAME  # 72
RIFE_MULTIPLIER = 2
RIFE_MEMORY_FACTOR = 3.0
RIFE_MEMORY_MARGIN = 1.6

PROMPT_POSITIVE = (
    "a person calmly speaking to the camera, talking naturally to a friend, "
    "realistic, highly detailed face, sharp"
)
PROMPT_NEGATIVE = (
    "bright tones, overexposed, static, blurred details, subtitles, style, works, "
    "paintings, images, static, overall gray, worst quality, low quality, JPEG "
    "compression residue, ugly, incomplete, extra fingers, poorly drawn hands, "
    "poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, "
    "still picture, messy background, three legs, many people in the background, "
    "walking backwards"
)

MODEL_BASE = "Wan2_1-I2V-14B-720p_fp8_e4m3fn_scaled_KJ.safetensors"
MODEL_INFINITETALK = "InfiniteTalk/Wan2_1-InfiniteTalk-Single_fp8_e4m3fn_scaled_KJ.safetensors"
MODEL_LORA = "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors"
MODEL_VAE = "Wan2_1_VAE_bf16.safetensors"
MODEL_TEXT_ENCODER = "umt5-xxl-enc-bf16.safetensors"
MODEL_CLIP_VISION = "clip_vision_h.safetensors"
MODEL_WAV2VEC = "wav2vec2-chinese-base_fp16.safetensors"
RIFE_CKPT = "rife49.pth"

# Délais : 5400 s d'attente max de ComfyUI dans generate.py ; worker tue le sous-processus à 7200 s.
COMFY_WAIT_TIMEOUT_SEC = 5400

# Plancher mémoire physique (surchargeable par variables d'environnement).
MIN_VRAM_TOTAL_GB = float(os.environ.get("MIN_VRAM_TOTAL_GB", "20"))
MIN_RAM_FREE_GB = float(os.environ.get("MIN_RAM_FREE_GB", "8"))


# ---------------------------------------------------------------------------
# Découpage des fenêtres
# ---------------------------------------------------------------------------

def aligned_frames(duration_sec: float, fps: int = FPS, window: int = FRAME_WINDOW, stride: int = FRAME_STRIDE) -> int:
    """Nombre d'images aligné sur une fin de fenêtre 81 + 72k."""
    raw_frames = max(1, math.ceil(max(0.0, duration_sec) * fps))
    if raw_frames <= window:
        return window
    k = math.ceil((raw_frames - window) / stride)
    return window + stride * k


def rife_memory_required_bytes(total_frames: int, width: int, height: int) -> float:
    """Mémoire estimée pour RIFE x2 : 3 x les images du travail, marge 1,6 (float32, 3 canaux)."""
    une_image = total_frames * width * height * 3 * 4
    return float(une_image) * RIFE_MEMORY_FACTOR * RIFE_MEMORY_MARGIN


# ---------------------------------------------------------------------------
# Mémoire / carte
# ---------------------------------------------------------------------------

def _url_json(url: str, timeout: float = 5.0):
    with urllib.request.urlopen(url, timeout=timeout) as res:
        return json.loads(res.read().decode("utf-8"))


def system_stats() -> dict | None:
    try:
        return _url_json(f"{COMFY_URL}/system_stats", timeout=4.0)
    except Exception:
        return None


def meminfo_available_bytes() -> int | None:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return None


def memory_snapshot() -> dict:
    """Renvoie vram_total/vram_free/ram_free en octets (ComfyUI puis repli torch)."""
    out = {"vram_total": 0, "vram_free": 0, "ram_free": 0, "device_name": "", "compute_major": None}
    stats = system_stats()
    if isinstance(stats, dict):
        devices = stats.get("devices") or []
        if devices:
            d = devices[0]
            out["vram_total"] = int(d.get("vram_total") or 0)
            out["vram_free"] = int(d.get("vram_free") or 0)
            out["device_name"] = str(d.get("name") or "")
        system = stats.get("system") or {}
        out["ram_free"] = int(system.get("ram_free") or 0)

    if not out["vram_total"] or out["compute_major"] is None:
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                free, total = torch.cuda.mem_get_info(0)
                out["vram_total"] = out["vram_total"] or int(total)
                out["vram_free"] = out["vram_free"] or int(free)
                out["device_name"] = out["device_name"] or str(props.name)
                out["compute_major"] = int(torch.cuda.get_device_capability(0)[0])
        except Exception:
            pass

    if not out["ram_free"]:
        out["ram_free"] = int(meminfo_available_bytes() or 0)
    return out


def is_blackwell(snapshot: dict) -> bool:
    major = snapshot.get("compute_major")
    if isinstance(major, int):
        return major >= 12
    name = str(snapshot.get("device_name") or "").lower()
    return any(x in name for x in ("5090", "5080", "5070", "rtx pro", "b100", "b200", "gb200", "blackwell"))


def attention_mode_for(snapshot: dict) -> str:
    # Jamais SageAttention 3 ni torch.compile : uniquement sageattn (Blackwell) ou sdpa.
    return "sageattn" if is_blackwell(snapshot) else "sdpa"


def blockswap_for(snapshot: dict) -> int:
    return 20 if int(snapshot.get("vram_total") or 0) < 26_000_000_000 else 10


def check_memory_floor() -> dict:
    """Refuse en moins de 10 s si la mémoire physique est sous le plancher."""
    snap = memory_snapshot()
    vram_floor = int(MIN_VRAM_TOTAL_GB * 1_000_000_000)
    ram_floor = int(MIN_RAM_FREE_GB * 1_000_000_000)
    if snap["vram_total"] < vram_floor:
        raise RuntimeError(
            f"mémoire VRAM totale {snap['vram_total'] / 1e9:.1f} Go sous le plancher physique "
            f"{MIN_VRAM_TOTAL_GB:.1f} Go (carte: {snap.get('device_name') or 'inconnue'})"
        )
    if snap["ram_free"] and snap["ram_free"] < ram_floor:
        raise RuntimeError(
            f"mémoire RAM libre {snap['ram_free'] / 1e9:.1f} Go sous le plancher physique "
            f"{MIN_RAM_FREE_GB:.1f} Go"
        )
    return snap


# ---------------------------------------------------------------------------
# Audio : durée + silence jusqu'à la fin de fenêtre
# ---------------------------------------------------------------------------

def ffprobe_duration(path: str | Path) -> float:
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=nw=1:nk=1", str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(res.stdout.strip())


def pad_audio_to_duration(src: str | Path, dst: str | Path, target_seconds: float) -> None:
    """Complète l'audio avec du silence (apad) jusqu'à exactement target_seconds."""
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src), "-af", "apad", "-t", f"{target_seconds:.6f}",
        "-c:a", "pcm_s16le", str(dst),
    ]
    subprocess.run(cmd, check=True)


# ---------------------------------------------------------------------------
# Graphe ComfyUI (API prompt)
# ---------------------------------------------------------------------------

def build_graph(
    *,
    image_name: str,
    audio_name: str,
    width: int,
    height: int,
    total_frames: int,
    seed: int,
    attention_mode: str,
    blockswap: int,
    use_rife: bool,
    filename_prefix: str,
) -> dict:
    graph: dict[str, dict] = {
        "image": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "audio": {"class_type": "LoadAudio", "inputs": {"audio": audio_name}},
        "vae": {
            "class_type": "WanVideoVAELoader",
            "inputs": {"model_name": MODEL_VAE, "precision": "bf16"},
        },
        "clip": {
            "class_type": "CLIPVisionLoader",
            "inputs": {"clip_name": MODEL_CLIP_VISION},
        },
        "wav2vec": {
            "class_type": "Wav2VecModelLoader",
            "inputs": {
                "model": MODEL_WAV2VEC,
                "base_precision": "fp16",
                "load_device": "main_device",
            },
        },
        "multitalk_model": {
            "class_type": "MultiTalkModelLoader",
            "inputs": {"model": MODEL_INFINITETALK},
        },
        "lora": {
            "class_type": "WanVideoLoraSelect",
            "inputs": {
                "lora": MODEL_LORA,
                "strength": 1.0,
                "low_mem_load": False,
                "merge_loras": False,
            },
        },
        "blockswap": {
            "class_type": "WanVideoBlockSwap",
            "inputs": {
                "blocks_to_swap": int(blockswap),
                "offload_img_emb": False,
                "offload_txt_emb": False,
                "use_non_blocking": True,
                "vace_blocks_to_swap": 0,
                "prefetch_blocks": 1,
                "block_swap_debug": False,
            },
        },
        "model": {
            "class_type": "WanVideoModelLoader",
            "inputs": {
                "model": MODEL_BASE,
                "base_precision": "fp16",
                "quantization": "fp8_e4m3fn_scaled",
                "load_device": "offload_device",
                "attention_mode": attention_mode,
                "block_swap_args": ["blockswap", 0],
                "lora": ["lora", 0],
                "multitalk_model": ["multitalk_model", 0],
            },
        },
        "clip_encode": {
            "class_type": "WanVideoClipVisionEncode",
            "inputs": {
                "clip_vision": ["clip", 0],
                "image_1": ["image", 0],
                "strength_1": 1.0,
                "strength_2": 1.0,
                "crop": "center",
                "combine_embeds": "average",
                "force_offload": True,
                "tiles": 0,
                "ratio": 0.5,
            },
        },
        "text": {
            "class_type": "WanVideoTextEncodeCached",
            "inputs": {
                "model_name": MODEL_TEXT_ENCODER,
                "precision": "bf16",
                "positive_prompt": PROMPT_POSITIVE,
                "negative_prompt": PROMPT_NEGATIVE,
                "quantization": "disabled",
                "use_disk_cache": True,
                "device": "gpu",
            },
        },
        "audio_embeds": {
            "class_type": "MultiTalkWav2VecEmbeds",
            "inputs": {
                "wav2vec_model": ["wav2vec", 0],
                "audio_1": ["audio", 0],
                "normalize_loudness": True,
                "num_frames": int(total_frames),
                "fps": float(FPS),
                "audio_scale": 1.0,
                "audio_cfg_scale": 1.0,
                "multi_audio_type": "para",
            },
        },
        "i2v": {
            "class_type": "WanVideoImageToVideoMultiTalk",
            "inputs": {
                "vae": ["vae", 0],
                "width": int(width),
                "height": int(height),
                "frame_window_size": FRAME_WINDOW,
                "motion_frame": MOTION_FRAME,
                "force_offload": False,
                "colormatch": "mkl",
                "start_image": ["image", 0],
                "tiled_vae": False,
                "clip_embeds": ["clip_encode", 0],
                "mode": "infinitetalk",
                "output_path": "",
            },
        },
        "sampler": {
            "class_type": "WanVideoSampler",
            "inputs": {
                "model": ["model", 0],
                "image_embeds": ["i2v", 0],
                "text_embeds": ["text", 0],
                "multitalk_embeds": ["audio_embeds", 0],
                "steps": 4,
                "cfg": 1.0,
                "shift": 3.0,
                "seed": int(seed),
                "force_offload": True,
                "scheduler": "euler",
                "riflex_freq_index": 0,
                "denoise_strength": 1.0,
                "batched_cfg": False,
                "rope_function": "comfy",
            },
        },
        "pass_images": {
            "class_type": "WanVideoPassImagesFromSamples",
            "inputs": {"samples": ["sampler", 0]},
        },
    }

    images_ref = ["pass_images", 0]
    if use_rife:
        graph["rife"] = {
            "class_type": "RIFE VFI",
            "inputs": {
                "ckpt_name": RIFE_CKPT,
                "frames": ["pass_images", 0],
                "clear_cache_after_n_frames": 10,
                "multiplier": RIFE_MULTIPLIER,
                "fast_mode": True,
                "ensemble": True,
                "scale_factor": 1.0,
                "dtype": "float16",
                "torch_compile": False,
                "batch_size": 1,
            },
        }
        images_ref = ["rife", 0]

    graph["video"] = {
        "class_type": "VHS_VideoCombine",
        "inputs": {
            "images": images_ref,
            "audio": ["audio", 0],
            "frame_rate": FPS * RIFE_MULTIPLIER if use_rife else FPS,
            "loop_count": 0,
            "filename_prefix": filename_prefix,
            "format": "video/h264-mp4",
            "pingpong": False,
            "save_output": True,
        },
    }
    return graph


# ---------------------------------------------------------------------------
# Dialogue avec ComfyUI + suivi de progression
# ---------------------------------------------------------------------------

class ComfyError(RuntimeError):
    pass


def http_json_post(url: str, payload: dict, timeout: float = 15.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            body = res.read().decode("utf-8")
            return json.loads(body) if body else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise ComfyError(f"HTTP {exc.code} sur {url}: {body[:1000]}") from exc


def http_json_get(url: str, timeout: float = 10.0):
    with urllib.request.urlopen(url, timeout=timeout) as res:
        body = res.read().decode("utf-8")
        return json.loads(body) if body else None


def fetch_history(prompt_id: str) -> dict | None:
    try:
        hist = http_json_get(f"{COMFY_URL}/history/{prompt_id}", timeout=10.0)
    except Exception:
        return None
    if isinstance(hist, dict) and prompt_id in hist:
        return hist[prompt_id]
    return None


def history_status_error(entry: dict) -> str | None:
    status = entry.get("status") or {}
    if status.get("status_str") == "error":
        messages = status.get("messages") or []
        return json.dumps(messages)[:1000]
    for msg in status.get("messages") or []:
        if isinstance(msg, list) and len(msg) > 1 and msg[0] == "execution_error":
            return json.dumps(msg[1])[:1000]
    return None


def find_output_file(entry: dict, prefix: str) -> Path | None:
    outputs = entry.get("outputs") or {}
    candidates = []
    for node_out in outputs.values():
        if not isinstance(node_out, dict):
            continue
        for key in ("gifs", "videos", "images"):
            items = node_out.get(key)
            if isinstance(items, list):
                candidates.extend(i for i in items if isinstance(i, dict))
    for item in candidates:
        filename = item.get("filename")
        if filename and str(filename).lower().endswith(".mp4"):
            subfolder = item.get("subfolder") or ""
            type_ = item.get("type") or "output"
            if type_ == "output":
                path = COMFY_OUTPUT_DIR / subfolder / filename
                if path.exists():
                    return path
            return None
    # Repli : chercher le fichier préfixé dans output
    if COMFY_OUTPUT_DIR.exists():
        matches = sorted(COMFY_OUTPUT_DIR.glob(f"{prefix}*.mp4"), key=lambda p: p.stat().st_mtime)
        if matches:
            return matches[-1]
    return None


def start_ws_progress(client_id: str, state: dict, stop: threading.Event) -> None:
    try:
        import aiohttp  # type: ignore
        import asyncio
    except Exception:
        return

    async def runner():
        try:
            async with aiohttp.ClientSession() as session:
                async with session.ws_connect(f"{WS_URL}/ws?clientId={client_id}", heartbeat=30) as ws:
                    async for msg in ws:
                        if stop.is_set():
                            break
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            try:
                                data = json.loads(msg.data)
                            except Exception:
                                continue
                            if data.get("type") == "progress":
                                p = data.get("data") or {}
                                try:
                                    value = float(p.get("value", 0))
                                    maximum = float(p.get("max", 0))
                                except Exception:
                                    continue
                                if maximum > 0:
                                    total = state.get("total", 0)
                                    if total > 0:
                                        est = int(round(total * max(0.0, min(1.0, value / maximum))))
                                        if est > state.get("done", 0):
                                            state["done"] = min(total, est)
        except Exception:
            return

    def thread_main():
        try:
            asyncio.run(runner())
        except Exception:
            pass

    threading.Thread(target=thread_main, daemon=True).start()


def progress_printer(state: dict, stop: threading.Event) -> None:
    def loop():
        while not stop.wait(30.0):
            print(f"gen PROGRESSION images={state.get('done', 0)}/{state.get('total', 0)}", flush=True)

    threading.Thread(target=loop, daemon=True).start()


def run_comfy_workflow(
    *,
    graph: dict,
    prefix: str,
    state: dict,
    stop: threading.Event,
    output_path: Path,
) -> Path:
    client_id = uuid.uuid4().hex
    start_ws_progress(client_id, state, stop)
    try:
        resp = http_json_post(f"{COMFY_URL}/prompt", {"prompt": graph, "client_id": client_id}, timeout=15.0)
    except Exception as exc:
        raise ComfyError(f"soumission du graphe impossible : {exc}") from exc
    prompt_id = resp.get("prompt_id")
    if not prompt_id:
        raise ComfyError(f"réponse /prompt sans prompt_id : {json.dumps(resp)[:500]}")

    started = time.monotonic()
    while True:
        if time.monotonic() - started > COMFY_WAIT_TIMEOUT_SEC:
            raise ComfyError(f"ComfyUI n'a pas terminé après {COMFY_WAIT_TIMEOUT_SEC} s")
        entry = fetch_history(prompt_id)
        if entry is not None:
            err = history_status_error(entry)
            if err:
                raise ComfyError(f"échec ComfyUI : {err}")
            status = entry.get("status") or {}
            completed = status.get("completed") is True or status.get("status_str") == "success"
            out_file = find_output_file(entry, prefix)
            if completed or out_file is not None:
                if out_file is None:
                    raise ComfyError("sortie MP4 introuvable dans l'historique ComfyUI")
                state["done"] = state.get("total", 0)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(out_file, output_path)
                return output_path
        time.sleep(2.0)


def generate(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    try:
        snap = check_memory_floor()
    except Exception as exc:
        print(f"gen REFUS mémoire : {exc}", flush=True)
        return 3

    duration = ffprobe_duration(args.audio)
    if duration <= 0:
        print("gen ERREUR : durée audio illisible", flush=True)
        return 2
    total_frames = aligned_frames(duration)
    target_duration = total_frames / FPS

    work_dir = Path(args.work_dir) if args.work_dir else Path("/workspace/tmp") / f"gen-{uuid.uuid4().hex[:10]}"
    work_dir.mkdir(parents=True, exist_ok=True)
    COMFY_INPUT_DIR.mkdir(parents=True, exist_ok=True)

    job_tag = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(args.output).stem)[:40] or uuid.uuid4().hex[:8]
    img_name = f"it_{job_tag}_{uuid.uuid4().hex[:6]}{Path(args.image).suffix or '.png'}"
    audio_name = f"it_{job_tag}_{uuid.uuid4().hex[:6]}.wav"
    padded_audio = work_dir / audio_name
    pad_audio_to_duration(args.audio, padded_audio, target_duration)
    shutil.copyfile(args.image, COMFY_INPUT_DIR / img_name)
    shutil.copyfile(padded_audio, COMFY_INPUT_DIR / audio_name)

    attention_mode = attention_mode_for(snap)
    blockswap = blockswap_for(snap)
    rife_need = rife_memory_required_bytes(total_frames, args.width, args.height)
    free_for_rife = int(snap.get("vram_free") or snap.get("ram_free") or 0)
    use_rife = free_for_rife >= rife_need
    print(
        f"gen CONFIG frames={total_frames} audio={duration:.2f}s cible={target_duration:.2f}s "
        f"attention={attention_mode} blockswap={blockswap} rife={'oui' if use_rife else 'non'} "
        f"memoire_libre={free_for_rife} besoin_rife={int(rife_need)}",
        flush=True,
    )
    state = {"done": 0, "total": total_frames}
    print(f"gen PROGRESSION images=0/{total_frames}", flush=True)
    stop = threading.Event()
    progress_printer(state, stop)

    output_path = Path(args.output)
    prefix = f"it_{job_tag}_{uuid.uuid4().hex[:6]}"

    def attempt(rife: bool, suffix: str) -> Path:
        graph = build_graph(
            image_name=img_name,
            audio_name=audio_name,
            width=args.width,
            height=args.height,
            total_frames=total_frames,
            seed=args.seed,
            attention_mode=attention_mode,
            blockswap=blockswap,
            use_rife=rife,
            filename_prefix=f"{prefix}_{suffix}",
        )
        return run_comfy_workflow(
            graph=graph,
            prefix=f"{prefix}_{suffix}",
            state=state,
            stop=stop,
            output_path=output_path,
        )

    try:
        try:
            final = attempt(use_rife, "rife" if use_rife else "base")
        except Exception as exc:
            if use_rife:
                print(f"gen WARN interpolation/RIFE en échec ({exc}) — rejeu du même travail sans RIFE", flush=True)
                state["done"] = 0
                print(f"gen PROGRESSION images=0/{total_frames}", flush=True)
                final = attempt(False, "sans_rife")
            else:
                raise
    except Exception as exc:
        print(f"gen ERREUR : {exc}", flush=True)
        return 1
    finally:
        stop.set()
        try:
            shutil.rmtree(work_dir, ignore_errors=True)
        except Exception:
            pass

    print(f"gen DONE in {time.monotonic() - t0:.1f}s -> {final}", flush=True)
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Génération InfiniteTalk via ComfyUI")
    parser.add_argument("--image", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--height", type=int, default=1280)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--work-dir", default="")
    return parser.parse_args(argv)


if __name__ == "__main__":
    sys.exit(generate(parse_args(sys.argv[1:])))
