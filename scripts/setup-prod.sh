#!/usr/bin/env bash
# Installation idempotente de l'environnement InfiniteTalk/ComfyUI + téléchargement des modèles.
# IT_ENV_ONLY=1 : installe seulement l'environnement (utilisé par l'étage build Docker).
# Sans IT_ENV_ONLY : télécharge les modèles (33 Go, jamais dans l'image) puis démarre ComfyUI
# sur 127.0.0.1:8188 uniquement.
set -euo pipefail

IT_ENV_ONLY="${IT_ENV_ONLY:-0}"
WORKSPACE="${WORKSPACE:-/workspace}"
COMFYUI_DIR="${COMFYUI_DIR:-${WORKSPACE}/ComfyUI}"
VENV_DIR="${VENV_DIR:-${WORKSPACE}/venv}"
LOG_DIR="${WORKSPACE}/logs"
SETUP_DIR="${WORKSPACE}/.setup"
MODELS_DIR="${COMFYUI_DIR}/models"
PYTHON="${VENV_DIR}/bin/python"
PIP="${VENV_DIR}/bin/pip"

mkdir -p "${LOG_DIR}" "${SETUP_DIR}"
export PIP_NO_CACHE_DIR=1
export PIP_DISABLE_PIP_VERSION_CHECK=1

log() { printf '[%s] [setup-prod] %s\n' "$(date -u +%FT%TZ)" "$*" >&2; }

ensure_base_tools() {
  command -v git >/dev/null 2>&1 || { log "git absent"; exit 1; }
  command -v python3 >/dev/null 2>&1 || { log "python3 absent"; exit 1; }
}

ensure_venv() {
  if [ ! -x "${PYTHON}" ]; then
    log "Création du venv ${VENV_DIR} (--system-site-packages)"
    python3 -m venv --system-site-packages "${VENV_DIR}"
  else
    log "venv déjà présent : ${VENV_DIR}"
  fi
  if [ ! -f "${SETUP_DIR}/venv-tools.done" ]; then
    log "Installation des outils de build Python (pip, setuptools, wheel, packaging, ninja)"
    "${PYTHON}" -m pip install --upgrade pip setuptools wheel packaging ninja
    touch "${SETUP_DIR}/venv-tools.done"
  else
    log "Outils de build Python déjà présents"
  fi
}

install_requirements() {
  local requirements_file="$1"
  local stamp="$2"
  if [ ! -f "${requirements_file}" ]; then
    return 0
  fi
  if [ -f "${stamp}" ]; then
    log "requirements déjà installés (stamp) : ${requirements_file}"
    return 0
  fi
  log "Installation des requirements : ${requirements_file}"
  "${PIP}" install -r "${requirements_file}"
  touch "${stamp}"
}

ensure_comfyui() {
  if [ ! -f "${COMFYUI_DIR}/main.py" ]; then
    log "Clone de ComfyUI dans ${COMFYUI_DIR}"
    rm -rf "${COMFYUI_DIR}"
    git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git "${COMFYUI_DIR}"
  else
    log "ComfyUI déjà présent : ${COMFYUI_DIR}"
  fi
  install_requirements "${COMFYUI_DIR}/requirements.txt" "${SETUP_DIR}/comfyui-requirements.done"
}

ensure_node() {
  local name="$1"
  local url="$2"
  local dest="${COMFYUI_DIR}/custom_nodes/${name}"
  if [ ! -d "${dest}/.git" ]; then
    log "Clone du nœud ${name}"
    mkdir -p "${COMFYUI_DIR}/custom_nodes"
    git clone --depth 1 "${url}" "${dest}"
  else
    log "Nœud déjà présent : ${name}"
  fi
  local req=""
  if [ -f "${dest}/requirements.txt" ]; then
    req="${dest}/requirements.txt"
  elif [ -f "${dest}/requirements-no-cupy.txt" ]; then
    req="${dest}/requirements-no-cupy.txt"
  fi
  if [ -n "${req}" ]; then
    install_requirements "${req}" "${SETUP_DIR}/node-${name}.done"
  fi
}

ensure_nodes() {
  ensure_node "ComfyUI-WanVideoWrapper" "https://github.com/kijai/ComfyUI-WanVideoWrapper.git"
  ensure_node "ComfyUI-KJNodes" "https://github.com/kijai/ComfyUI-KJNodes.git"
  ensure_node "ComfyUI-VideoHelperSuite" "https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git"
  ensure_node "ComfyUI-Frame-Interpolation" "https://github.com/Fannovel16/ComfyUI-Frame-Interpolation.git"
}

ensure_sageattention() {
  if "${PYTHON}" -c "import sageattention" >/dev/null 2>&1; then
    log "SageAttention déjà importable"
    return 0
  fi
  local sage_dir="${WORKSPACE}/SageAttention"
  if [ ! -d "${sage_dir}/.git" ]; then
    log "Clone de SageAttention v2.2.0"
    git clone --depth 1 --branch v2.2.0 https://github.com/thu-ml/SageAttention.git "${sage_dir}"
  fi
  log "Compilation de SageAttention pour l'architecture 12.0 (Blackwell : RTX 5090 / RTX PRO)"
  (
    cd "${sage_dir}"
    TORCH_CUDA_ARCH_LIST="12.0" \
    MAX_JOBS="${MAX_JOBS:-2}" \
    "${PYTHON}" -m pip install --no-build-isolation --no-deps .
  )
  # Nettoyage des objets de compilation : allège l'image finale.
  rm -rf "${sage_dir}/build" "${sage_dir}"/*.egg-info
}

ensure_huggingface_hub() {
  if "${PYTHON}" - <<'PY' >/dev/null 2>&1
import hf_xet  # noqa: F401
from importlib.metadata import version
from packaging.version import Version
assert Version(version("huggingface_hub")) >= Version("0.32")
PY
  then
    log "huggingface_hub >= 0.32 avec hf_xet déjà présents"
    return 0
  fi
  log "Installation de huggingface_hub[cli,hf_xet] >= 0.32"
  "${PIP}" install --upgrade "huggingface_hub[cli,hf_xet]>=0.32"
}


ensure_transformers_v4() {
  if "${PYTHON}" - <<'PY' >/dev/null 2>&1
from importlib.metadata import version
from packaging.version import Version
v = Version(version("transformers"))
assert Version("4.50.3") <= v < Version("5")
PY
  then
    log "transformers v4 compatible MultiTalk déjà installé"
    return 0
  fi
  log "Installation de transformers >= 4.50.3, < 5 (hidden_states MultiTalk, transformers v5 cassé)"
  "${PIP}" install --upgrade "transformers>=4.50.3,<5"
}

verifier_imports_build() {
  "${PYTHON}" -c "import sageattention; print('sageattention OK')"
  "${PYTHON}" -c "import hf_xet; print('hf_xet OK')"
  "${PYTHON}" - <<'PY'
from importlib.metadata import version
from packaging.version import Version
assert Version("4.50.3") <= Version(version("transformers")) < Version("5"), version("transformers")
print("transformers v4 OK")
PY
}

# Un fichier est présent seulement sans .aria2 à côté ET au-dessus du plancher.
est_present() {
  local dest="$1"
  local min_bytes="$2"
  [ -f "${dest}" ] || return 1
  [ ! -e "${dest}.aria2" ] || return 1
  local taille
  taille="$(stat -c%s "${dest}")" || return 1
  [ "${taille}" -gt "${min_bytes}" ]
}

telecharger_hf() {
  local repo="$1"
  local remote="$2"
  local dest="$3"
  HF_REPO="${repo}" HF_FILE="${remote}" HF_DEST="${dest}" HF_TOKEN="${HF_TOKEN:-}" \
    "${PYTHON}" - <<'PY'
import os
import shutil
from huggingface_hub import hf_hub_download

token = os.environ.get("HF_TOKEN") or None
src = hf_hub_download(
    repo_id=os.environ["HF_REPO"],
    filename=os.environ["HF_FILE"],
    token=token,
)
dest = os.environ["HF_DEST"]
tmp = dest + ".part"
os.makedirs(os.path.dirname(dest), exist_ok=True)
shutil.copyfile(src, tmp)
os.replace(tmp, dest)
sidecar = dest + ".aria2"
if os.path.exists(sidecar):
    os.remove(sidecar)
print(f"HF fallback OK : {dest}")
PY
}

telecharger_modele() {
  local repo="$1"
  local remote="$2"
  local rel_dest="$3"
  local min_bytes="$4"
  local dest="${MODELS_DIR}/${rel_dest}"
  local dir
  local base
  dir="$(dirname "${dest}")"
  base="$(basename "${dest}")"

  if est_present "${dest}" "${min_bytes}"; then
    log "Modèle déjà présent : ${rel_dest}"
    return 0
  fi
  mkdir -p "${dir}"

  # Fichier incomplet sans sidecar aria2 : on repart proprement.
  if [ -f "${dest}" ] && [ ! -e "${dest}.aria2" ]; then
    rm -f "${dest}"
  fi

  local url="https://huggingface.co/${repo}/resolve/main/${remote}"
  if command -v aria2c >/dev/null 2>&1; then
    log "aria2c : ${rel_dest}"
    local auth=()
    if [ -n "${HF_TOKEN:-}" ]; then
      auth=(--header="Authorization: Bearer ${HF_TOKEN}")
    fi
    aria2c -x16 -s16 -c --dir="${dir}" --out="${base}" \
      --console-log-level=warn --summary-interval=0 "${auth[@]}" "${url}" || true
  else
    log "aria2c absent : repli huggingface_hub pour ${rel_dest}"
  fi

  if ! est_present "${dest}" "${min_bytes}"; then
    if [ -z "${HF_TOKEN:-}" ]; then
      log "ERREUR : téléchargement incomplet de ${rel_dest} et HF_TOKEN absent pour le repli huggingface_hub"
      return 1
    fi
    log "Repli huggingface_hub authentifié (HF_TOKEN) : ${rel_dest}"
    telecharger_hf "${repo}" "${remote}" "${dest}"
  fi

  if ! est_present "${dest}" "${min_bytes}"; then
    log "ERREUR : ${dest} toujours absent/incomplet après téléchargement"
    return 1
  fi
  log "Modèle prêt : ${rel_dest} ($(stat -c%s "${dest}") octets)"
}

telecharger_modeles() {
  log "Téléchargement des 7 modèles (33 Go) dans ${MODELS_DIR}"
  # Planchers : I2V 14 Go ; umt5 5 Go ; InfiniteTalk et clip_vision 1 Go ; autres 100 Mo.
  telecharger_modele "Kijai/WanVideo_comfy_fp8_scaled" \
    "I2V/Wan2_1-I2V-14B-720p_fp8_e4m3fn_scaled_KJ.safetensors" \
    "diffusion_models/Wan2_1-I2V-14B-720p_fp8_e4m3fn_scaled_KJ.safetensors" 14000000000
  telecharger_modele "Kijai/WanVideo_comfy_fp8_scaled" \
    "InfiniteTalk/Wan2_1-InfiniteTalk-Single_fp8_e4m3fn_scaled_KJ.safetensors" \
    "diffusion_models/InfiniteTalk/Wan2_1-InfiniteTalk-Single_fp8_e4m3fn_scaled_KJ.safetensors" 1000000000
  telecharger_modele "Kijai/wav2vec2_safetensors" \
    "wav2vec2-chinese-base_fp16.safetensors" \
    "wav2vec2/wav2vec2-chinese-base_fp16.safetensors" 100000000
  telecharger_modele "Kijai/WanVideo_comfy" \
    "umt5-xxl-enc-bf16.safetensors" \
    "text_encoders/umt5-xxl-enc-bf16.safetensors" 5000000000
  telecharger_modele "Kijai/WanVideo_comfy" \
    "Wan2_1_VAE_bf16.safetensors" \
    "vae/Wan2_1_VAE_bf16.safetensors" 100000000
  telecharger_modele "Comfy-Org/Wan_2.1_ComfyUI_repackaged" \
    "split_files/clip_vision/clip_vision_h.safetensors" \
    "clip_vision/clip_vision_h.safetensors" 1000000000
  telecharger_modele "Kijai/WanVideo_comfy" \
    "Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors" \
    "loras/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors" 100000000
}

demarrer_comfyui() {
  if curl -fsS --max-time 3 http://127.0.0.1:8188/system_stats >/dev/null 2>&1; then
    log "ComfyUI déjà démarré sur 127.0.0.1:8188"
    return 0
  fi
  log "Démarrage de ComfyUI sur 127.0.0.1:8188 (jamais exposé)"
  (
    cd "${COMFYUI_DIR}"
    nohup "${PYTHON}" "${COMFYUI_DIR}/main.py" --listen 127.0.0.1 --port 8188 \
      >> "${LOG_DIR}/comfyui.log" 2>&1 &
    echo $! > "${LOG_DIR}/comfyui.pid"
  )
  local pid
  pid="$(cat "${LOG_DIR}/comfyui.pid")"
  for _ in $(seq 1 180); do
    if curl -fsS --max-time 3 http://127.0.0.1:8188/system_stats >/dev/null 2>&1; then
      log "ComfyUI prêt (pid ${pid})"
      return 0
    fi
    if ! kill -0 "${pid}" >/dev/null 2>&1; then
      log "ComfyUI s'est arrêté pendant le démarrage (voir ${LOG_DIR}/comfyui.log)"
      return 1
    fi
    sleep 2
  done
  log "ComfyUI ne répond pas après 360 s"
  return 1
}

ensure_base_tools
ensure_venv
ensure_comfyui
ensure_nodes
ensure_sageattention
ensure_huggingface_hub
ensure_transformers_v4
verifier_imports_build

if [ "${IT_ENV_ONLY}" = "1" ]; then
  log "Mode IT_ENV_ONLY=1 : environnement prêt, ni modèles ni démarrage de ComfyUI"
  exit 0
fi

telecharger_modeles
demarrer_comfyui
log "setup-prod terminé"
