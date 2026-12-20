#!/usr/bin/env bash
# Point d'entrée de la machine : serveur HTTP de logs (8189, /workspace/logs uniquement),
# setup-prod.sh (modèles + ComfyUI sur 127.0.0.1:8188), puis boucle du worker.
set -euo pipefail

WORKSPACE="${WORKSPACE:-/workspace}"
LOG_DIR="${WORKSPACE}/logs"
SETUP_SCRIPT="${WORKSPACE}/scripts/setup-prod.sh"
VENV_PYTHON="${WORKSPACE}/venv/bin/python"
COMFYUI_URL="${COMFYUI_URL:-http://127.0.0.1:8188}"
LOG_HTTP_PORT="${LOG_HTTP_PORT:-8189}"
WORKER_SCRIPT="${WORKER_SCRIPT:-${WORKSPACE}/scripts/worker.py}"
WORKER_RESTART_DELAY="${WORKER_RESTART_DELAY:-5}"

mkdir -p "${LOG_DIR}"
exec > >(tee -a "${LOG_DIR}/boot.log") 2>&1

log() { printf '[%s] [boot] %s\n' "$(date -u +%FT%TZ)" "$*"; }

demander_arret_machine() {
  log "Demande d'arrêt de la machine au serveur"
  if [ -n "${MACHINE_SHUTDOWN_URL:-}" ]; then
    local auth=()
    if [ -n "${MACHINE_SHUTDOWN_TOKEN:-}" ]; then
      auth=(-H "Authorization: Bearer ${MACHINE_SHUTDOWN_TOKEN}")
    fi
    curl -fsS --max-time 10 -X POST "${MACHINE_SHUTDOWN_URL}" "${auth[@]}" || true
  elif [ -n "${SERVER_URL:-}" ] && [ -n "${MACHINE_ID:-}" ]; then
    local auth=()
    if [ -n "${SERVER_TOKEN:-}" ]; then
      auth=(-H "Authorization: Bearer ${SERVER_TOKEN}")
    fi
    curl -fsS --max-time 10 -X POST "${SERVER_URL%/}/machines/${MACHINE_ID}/shutdown" "${auth[@]}" || true
  else
    log "Aucun endpoint serveur configuré (MACHINE_SHUTDOWN_URL ou SERVER_URL+MACHINE_ID) : arrêt local"
    shutdown -h now || poweroff || true
  fi
}

demarrer_serveur_logs() {
  if curl -fsS --max-time 2 "http://127.0.0.1:${LOG_HTTP_PORT}/" >/dev/null 2>&1; then
    log "Serveur de logs déjà actif sur :${LOG_HTTP_PORT}"
    return 0
  fi
  log "Serveur HTTP de logs sur :${LOG_HTTP_PORT} (racine unique : ${LOG_DIR})"
  nohup python3 -m http.server "${LOG_HTTP_PORT}" --bind 0.0.0.0 --directory "${LOG_DIR}" \
    >> "${LOG_DIR}/log-server.log" 2>&1 &
  echo $! > "${LOG_DIR}/log-server.pid"
}

demarrer_serveur_logs

if ! "${SETUP_SCRIPT}"; then
  log "setup-prod.sh a échoué — ComfyUI ne peut pas démarrer"
  demander_arret_machine
  exit 1
fi

if ! curl -fsS --max-time 5 "${COMFYUI_URL}/system_stats" >/dev/null 2>&1; then
  log "ComfyUI ne répond pas sur ${COMFYUI_URL} — arrêt demandé"
  demander_arret_machine
  exit 1
fi

log "ComfyUI opérationnel ; démarrage de la boucle du worker"
while true; do
  if [ -f "${WORKER_SCRIPT}" ]; then
    log "Lancement du worker : ${WORKER_SCRIPT}"
    if ! "${VENV_PYTHON}" "${WORKER_SCRIPT}" >> "${LOG_DIR}/worker.log" 2>&1; then
      log "Le worker s'est arrêté avec un code non nul"
    fi
  else
    log "Worker introuvable (${WORKER_SCRIPT}) — scripts Python attendus au prompt suivant"
  fi
  log "Redémarrage du worker dans ${WORKER_RESTART_DELAY}s"
  sleep "${WORKER_RESTART_DELAY}"
done
