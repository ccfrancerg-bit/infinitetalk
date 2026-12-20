#!/usr/bin/env python3
"""
worker.py — boucle du worker GPU InfiniteTalk.

Variables d'environnement :
  MASSCONTENT_BASE_URL   adresse publique du serveur MassContent (requis)
  WORKER_SECRET          seul secret de la machine, en-tête x-pipeline-secret (requis)
  IDLE_EXIT_SECONDS      défaut 600 : sans travail depuis ce délai -> terminate puis sortie
  HEARTBEAT_SECONDS      défaut 45 : intervalle d'envoi de /progress pendant la génération
  POLL_EMPTY_SECONDS     défaut 10 : attente quand /claim répond vide
  RUNPOD_POD_ID          identifiant machine chez RunPod
  NOVITA_WORKER_NAME     identifiant machine chez Novita
  COMFYUI_URL            défaut http://127.0.0.1:8188
  GENERATE_PY            défaut scripts/generate.py à côté de ce fichier

Aucune clé RunPod, aucun identifiant AWS : uniquement WORKER_SECRET + URLs présignées.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import deque
from pathlib import Path

BASE_URL = os.environ.get("MASSCONTENT_BASE_URL", "").rstrip("/")
WORKER_SECRET = os.environ.get("WORKER_SECRET", "")
IDLE_EXIT_SECONDS = float(os.environ.get("IDLE_EXIT_SECONDS", "600"))
HEARTBEAT_SECONDS = float(os.environ.get("HEARTBEAT_SECONDS", "45"))
POLL_EMPTY_SECONDS = float(os.environ.get("POLL_EMPTY_SECONDS", "10"))
COMFY_URL = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188").rstrip("/")
SCRIPT_DIR = Path(__file__).resolve().parent
GENERATE_PY = Path(os.environ.get("GENERATE_PY", str(SCRIPT_DIR / "generate.py")))
JOBS_ROOT = Path(os.environ.get("JOBS_ROOT", "/workspace/jobs"))

COMFY_WAIT_TIMEOUT_SEC = 5400       # attente ComfyUI (dans generate.py)
GENERATE_KILL_TIMEOUT_SEC = 7200    # le worker tue le sous-processus au-delà
UPLOAD_MAX_ATTEMPTS = 4
UPLOAD_DEADLINE_SEC = 960.0

LOG = lambda msg: print(f"[worker {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}", flush=True)


def machine_id() -> str:
    mid = (os.environ.get("RUNPOD_POD_ID") or os.environ.get("NOVITA_WORKER_NAME") or "").strip()
    if mid:
        return mid
    import socket
    return socket.gethostname()


def available_memory_mb() -> int:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except Exception:
        pass
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // (1024 * 1024))
    except Exception:
        return 0


def _headers() -> dict:
    return {
        "Content-Type": "application/json",
        "x-pipeline-secret": WORKER_SECRET,
    }


def http_json(method: str, url: str, payload: dict | None = None, timeout: float = 30.0) -> tuple[int, dict | None, str]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=_headers(), method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            raw = res.read().decode("utf-8", errors="replace")
            parsed = None
            if raw.strip():
                try:
                    parsed = json.loads(raw)
                except Exception:
                    parsed = None
            return res.status, parsed, raw
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw.strip() else None
        except Exception:
            parsed = None
        return exc.code, parsed, raw
    except Exception as exc:
        return 0, None, str(exc)


def _pick(d: dict, *keys):
    for key in keys:
        if key in d and d[key] not in (None, ""):
            return d[key]
    return None


def parse_claim(data) -> dict | None:
    if data is None:
        return None
    if isinstance(data, list):
        if not data:
            return None
        data = data[0]
    if not isinstance(data, dict):
        return None
    if "job" in data:
        if not isinstance(data["job"], dict):
            return None
        job = data["job"]
    elif "work" in data:
        if not isinstance(data["work"], dict):
            return None
        job = data["work"]
    else:
        job = data
    if not job or not isinstance(job, dict):
        return None

    image_url = _pick(job, "imageUrl", "image_url", "imagePresignedUrl", "image_presigned_url", "image")
    audio_url = _pick(job, "audioUrl", "audio_url", "audioPresignedUrl", "audio_presigned_url", "audio")
    upload_url = _pick(job, "uploadUrl", "upload_url", "uploadPresignedUrl", "upload_presigned_url", "outputUrl", "output_url", "putUrl", "put_url")
    job_id = _pick(job, "jobId", "job_id", "id", "videoId", "video_id") or uuid.uuid4().hex
    if not image_url or not audio_url or not upload_url:
        if not any(k in job for k in ("idle", "empty")):
            LOG(f"claim : travail incomplet ignoré : {json.dumps(job)[:500]}")
        return None
    try:
        width = int(_pick(job, "width", "largeur") or 720)
        height = int(_pick(job, "height", "hauteur") or 1280)
    except Exception:
        width, height = 720, 1280
    return {
        "jobId": str(job_id),
        "imageUrl": str(image_url),
        "audioUrl": str(audio_url),
        "uploadUrl": str(upload_url),
        "width": width,
        "height": height,
        "raw": job,
    }


def claim_job(mid: str) -> dict | None:
    payload = {"machineId": mid, "workerId": mid, "availableMemoryMb": available_memory_mb()}
    status, data, raw = http_json("POST", f"{BASE_URL}/api/workers/runpod/claim", payload, timeout=30.0)
    if status in (204, 205):
        return None
    if status == 0:
        LOG(f"claim : serveur injoignable ({raw[:200]})")
        return None
    if status >= 400:
        LOG(f"claim HTTP {status}: {raw[:300]}")
        return None
    return parse_claim(data)


def download_file(url: str, dest: Path, timeout: float = 300.0) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as res, open(dest, "wb") as fh:
                shutil.copyfileobj(res, fh, length=1024 * 1024)
            if dest.stat().st_size > 0:
                return
            last_err = RuntimeError("fichier vide")
        except Exception as exc:
            last_err = exc
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"téléchargement impossible ({url}): {last_err}")


class UploadError(RuntimeError):
    pass


class UploadRefusedError(UploadError):
    pass


def upload_mp4_curl(
    upload_url: str,
    path: Path,
    *,
    max_attempts: int = UPLOAD_MAX_ATTEMPTS,
    deadline_seconds: float = UPLOAD_DEADLINE_SEC,
    base_sleep: float = 5.0,
) -> int:
    """PUT curl vers l'URL présignée. Rejoue réseau/408/429/5xx (4 essais, 960 s max).
    Ne rejoue JAMAIS un refus net (4xx hors 408/429). Renvoie le nombre d'essais."""
    started = time.monotonic()
    attempts = 0
    last = "aucune tentative"
    while attempts < max_attempts:
        elapsed = time.monotonic() - started
        if elapsed >= deadline_seconds:
            break
        attempts += 1
        remaining = max(1.0, deadline_seconds - elapsed)
        curl_timeout = int(max(1.0, min(300.0, remaining)))
        cmd = [
            "curl", "-sS", "-o", "/dev/null", "-w", "%{http_code}",
            "-X", "PUT", "--upload-file", str(path),
            "--connect-timeout", "20", "--max-time", str(curl_timeout),
            upload_url,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        code = (proc.stdout or "").strip()
        rc = proc.returncode
        if rc == 0 and code.startswith("2"):
            return attempts
        if rc != 0:
            last = f"réseau/curl rc={rc} {proc.stderr.strip()[:200]}"
        elif code in ("408", "429") or code.startswith("5"):
            last = f"HTTP {code}"
        elif code.startswith("2"):
            return attempts
        else:
            raise UploadRefusedError(f"dépôt refusé net (HTTP {code}) — pas de rejeu")
        if attempts >= max_attempts:
            break
        sleep_for = min(base_sleep * attempts, max(0.0, deadline_seconds - (time.monotonic() - started)))
        if sleep_for > 0:
            time.sleep(sleep_for)
    raise UploadError(f"dépôt en échec après {attempts} essai(s) / {time.monotonic() - started:.0f}s : {last}")


def ffprobe_duration_ms(path: Path) -> int:
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=nw=1:nk=1", str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return int(round(float(res.stdout.strip()) * 1000))


def free_comfyui() -> None:
    try:
        data = json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8")
        req = urllib.request.Request(
            f"{COMFY_URL}/free", data=data, headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(req, timeout=10.0):
            pass
        LOG("ComfyUI libéré (/free)")
    except Exception as exc:
        LOG(f"/free impossible : {exc}")


def complete_job(job_id: str, mid: str, duration_ms: int, video_duration_ms: int | None, error: str | None) -> None:
    payload = {
        "jobId": job_id,
        "workerId": mid,
        "machineId": mid,
        "durationMs": int(duration_ms),
        "videoDurationMs": int(video_duration_ms) if video_duration_ms is not None else None,
        "error": error,
    }
    status, _, raw = http_json("POST", f"{BASE_URL}/api/workers/runpod/complete", payload, timeout=30.0)
    if not (200 <= status < 300):
        LOG(f"complete HTTP {status}: {raw[:300]}")


def send_progress(job_id: str, mid: str, done: int, total: int, rate: float, log_tail: list[str]) -> None:
    payload = {
        "jobId": job_id,
        "workerId": mid,
        "machineId": mid,
        "imagesDone": int(done),
        "imagesTotal": int(total),
        "imagesPerSecond": round(float(rate), 4),
        "logTail": log_tail[-50:],
    }
    status, _, raw = http_json("POST", f"{BASE_URL}/api/workers/runpod/progress", payload, timeout=15.0)
    if not (200 <= status < 300):
        LOG(f"progress HTTP {status}: {raw[:200]}")


def terminate(mid: str) -> None:
    status, _, raw = http_json(
        "POST", f"{BASE_URL}/api/workers/runpod/terminate",
        {"machineId": mid, "workerId": mid}, timeout=20.0,
    )
    LOG(f"terminate HTTP {status}" + (f": {raw[:200]}" if status >= 400 else ""))


def run_generate(
    mid: str,
    job: dict,
    image_path: Path,
    audio_path: Path,
    output_path: Path,
) -> tuple[int, str | None]:
    """Lance generate.py, relaie la progression, tue à 7200 s. Renvoie (rc, erreur)."""
    job_id = job["jobId"]
    cmd = [
        sys.executable, str(GENERATE_PY),
        "--image", str(image_path),
        "--audio", str(audio_path),
        "--output", str(output_path),
        "--width", str(job["width"]),
        "--height", str(job["height"]),
    ]
    LOG(f"lance generate.py ({job['width']}x{job['height']}) pour job {job_id}")
    log_tail: deque[str] = deque(maxlen=50)
    state = {"done": 0, "total": 0}
    started = time.monotonic()

    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        start_new_session=True,
    )

    def reader():
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip("\n")
            log_tail.append(line)
            print(line, flush=True)
            m = re.search(r"gen PROGRESSION images=(\d+)/(\d+)", line)
            if m:
                state["done"] = int(m.group(1))
                state["total"] = int(m.group(2))

    th_reader = threading.Thread(target=reader, daemon=True)
    th_reader.start()
    stop_progress = threading.Event()

    def progress_loop():
        while not stop_progress.wait(HEARTBEAT_SECONDS):
            elapsed = max(0.001, time.monotonic() - started)
            rate = state["done"] / elapsed if state["total"] else 0.0
            try:
                send_progress(job_id, mid, state["done"], state["total"], rate, list(log_tail))
            except Exception as exc:
                LOG(f"progress non envoyé : {exc}")

    th_progress = threading.Thread(target=progress_loop, daemon=True)
    th_progress.start()

    timed_out = False
    while proc.poll() is None:
        if time.monotonic() - started > GENERATE_KILL_TIMEOUT_SEC:
            timed_out = True
            LOG(f"generate.py dépasse {GENERATE_KILL_TIMEOUT_SEC}s : arrêt du sous-processus")
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except Exception:
                proc.terminate()
            try:
                proc.wait(timeout=15)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    proc.kill()
            break
        time.sleep(0.5)

    stop_progress.set()
    th_progress.join(timeout=2)
    th_reader.join(timeout=5)
    rc = proc.returncode if proc.returncode is not None else -9
    if timed_out:
        return rc, f"generate.py tué après {GENERATE_KILL_TIMEOUT_SEC} s"
    if rc != 0:
        tail = " | ".join(list(log_tail)[-8:])
        return rc, f"generate.py code {rc}: {tail[:900]}"
    return 0, None


def process_job(mid: str, job: dict) -> None:
    job_id = job["jobId"]
    started = time.monotonic()
    error: str | None = None
    video_duration_ms: int | None = None
    job_dir = JOBS_ROOT / (re.sub(r"[^A-Za-z0-9_.-]+", "_", job_id)[:80] + f"-{uuid.uuid4().hex[:6]}")
    try:
        LOG(f"travail {job_id} : téléchargement image/audio")
        job_dir.mkdir(parents=True, exist_ok=True)
        image_path = job_dir / "input_image.png"
        audio_path = job_dir / "input_audio.mp3"
        video_ext = Path(urllib.parse.urlparse(job["imageUrl"]).path).suffix.lower()
        if video_ext in (".jpg", ".jpeg", ".png", ".webp"):
            image_path = job_dir / f"input_image{video_ext}"
        audio_ext = Path(urllib.parse.urlparse(job["audioUrl"]).path).suffix.lower()
        if audio_ext in (".mp3", ".wav", ".m4a", ".ogg", ".opus"):
            audio_path = job_dir / f"input_audio{audio_ext}"
        download_file(job["imageUrl"], image_path)
        download_file(job["audioUrl"], audio_path)

        output_path = job_dir / "output.mp4"
        rc, err = run_generate(mid, job, image_path, audio_path, output_path)
        if rc != 0 or err:
            error = err or f"generate.py code {rc}"
        else:
            try:
                video_duration_ms = ffprobe_duration_ms(output_path)
            except Exception as exc:
                error = f"durée MP4 illisible : {exc}"
            if error is None:
                LOG(f"dépôt du MP4 pour {job_id}")
                upload_mp4_curl(job["uploadUrl"], output_path)
                LOG(f"MP4 déposé ({output_path.stat().st_size} octets)")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        LOG(f"travail {job_id} en erreur : {error}")
    finally:
        free_comfyui()
        duration_ms = int((time.monotonic() - started) * 1000)
        try:
            complete_job(job_id, mid, duration_ms, video_duration_ms, error)
            LOG(f"travail {job_id} terminé ({'échec' if error else 'ok'}, {duration_ms} ms)")
        except Exception as exc:
            LOG(f"complete impossible : {exc}")
        shutil.rmtree(job_dir, ignore_errors=True)


def main() -> int:
    if not BASE_URL:
        LOG("MASSCONTENT_BASE_URL absente")
        return 2
    if not WORKER_SECRET:
        LOG("WORKER_SECRET absent")
        return 2
    mid = machine_id()
    LOG(
        f"démarrage worker machine={mid} base={BASE_URL} "
        f"idle={IDLE_EXIT_SECONDS}s heartbeat={HEARTBEAT_SECONDS}s poll={POLL_EMPTY_SECONDS}s"
    )
    last_work = time.monotonic()
    while True:
        try:
            job = claim_job(mid)
        except Exception as exc:
            LOG(f"claim exception : {exc}")
            job = None
        if job is None:
            if time.monotonic() - last_work >= IDLE_EXIT_SECONDS:
                LOG(f"sans travail depuis {IDLE_EXIT_SECONDS}s : arrêt demandé")
                terminate(mid)
                return 0
            time.sleep(POLL_EMPTY_SECONDS)
            continue
        last_work = time.monotonic()
        try:
            process_job(mid, job)
        except Exception as exc:
            LOG(f"travail non géré : {exc}")
        last_work = time.monotonic()


if __name__ == "__main__":
    sys.exit(main())
