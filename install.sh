#!/usr/bin/env bash
# ==============================================================================
#  Photo Curator - automatic installation of the prerequisites (Linux / macOS)
# ==============================================================================
#  Usage:  ./install.sh [options]
#
#    --gpu auto|nvidia|amd|cpu   Target hardware for PyTorch (default: auto)
#    --index-url URL             Force the PyTorch index (e.g. .../whl/cu130)
#    --python PATH               Python interpreter to use (>= 3.11)
#    --venv DIR                  Environment folder (default: ./.venv)
#    --recreate                  Delete and recreate the environment
#    --tmp DIR                   Temporary folder for pip (default: ./.tmp-install)
#    --skip-models               Do not pre-download the AI model weights
#    -y, --yes                   Answer yes to questions (system packages)
#    -h, --help                  Show this help
#
#  Steps: Python >= 3.11 and git (offered through the package manager if
#  missing) -> virtual environment -> PyTorch matching the GPU -> pyiqa, CLIP,
#  facenet-pytorch -> check -> pre-download of the models (CLIP ViT-B/32,
#  CLIP-IQA+, FaceNet/MTCNN) so that the first run works offline.
# ==============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU="auto"
INDEX_URL=""
PYTHON=""
VENV="$ROOT/.venv"
RECREATE=0
MODELS=1
YES=0
TMP_INSTALL="$ROOT/.tmp-install"
ROCM_INDEX="rocm6.4"   # ROCm version of the PyTorch wheels for AMD (see README)

usage() { sed -n '5,20p' "$0" | sed 's/^# \{0,1\}//'; exit 0; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU="${2:?}"; shift 2 ;;
    --index-url) INDEX_URL="${2:?}"; shift 2 ;;
    --python) PYTHON="${2:?}"; shift 2 ;;
    --venv) VENV="$(realpath -m "${2:?}")"; shift 2 ;;
    --recreate) RECREATE=1; shift ;;
    --tmp) TMP_INSTALL="$(realpath -m "${2:?}")"; shift 2 ;;
    --skip-models) MODELS=0; shift ;;
    -y|--yes) YES=1; shift ;;
    -h|--help) usage ;;
    *) echo "Unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
done

if [[ -t 1 ]]; then B=$'\e[1m'; G=$'\e[32m'; Y=$'\e[33m'; R=$'\e[31m'; N=$'\e[0m'; else B=""; G=""; Y=""; R=""; N=""; fi
step()  { echo; echo "${B}==> $*${N}"; }
info()  { echo "    $*"; }
ok()    { echo "    ${G}✓${N} $*"; }
warn()  { echo "    ${Y}!${N} $*"; }
fail()  { echo "${R}ERROR:${N} $*" >&2; exit 1; }

ask() {  # ask "question" -> 0 if yes
  [[ $YES -eq 1 ]] && return 0
  [[ -t 0 ]] || return 1
  local r; read -r -p "    $1 [y/N] " r
  [[ "$r" =~ ^[yYoO] ]]
}

SYSTEM="$(uname -s)"

# ------------------------------------------------------------------------------
# 0. Temporary files on disk (not in /tmp)
# ------------------------------------------------------------------------------
# On some systems (SteamOS / Steam Deck, distributions with /tmp as tmpfs),
# /tmp is a RAM disk limited to a few GB: pip unpacks the PyTorch wheels there
# (> 1 GB, several GB once extracted) and fails with
# "OSError: [Errno 28] No space left on device". All temporary files and the
# pip cache are therefore redirected to a folder on the local disk.
mkdir -p "$TMP_INSTALL/tmp" "$TMP_INSTALL/pip-cache"
export TMPDIR="$TMP_INSTALL/tmp" TEMP="$TMP_INSTALL/tmp" TMP="$TMP_INSTALL/tmp"
export PIP_CACHE_DIR="$TMP_INSTALL/pip-cache"
clean_tmp() { rm -rf "$TMP_INSTALL"; }
trap clean_tmp EXIT

# ------------------------------------------------------------------------------
# 1. System packages: Python >= 3.11 and git
# ------------------------------------------------------------------------------
package_manager() {
  if command -v apt-get >/dev/null; then echo apt
  elif command -v dnf >/dev/null; then echo dnf
  elif command -v pacman >/dev/null; then echo pacman
  elif command -v zypper >/dev/null; then echo zypper
  elif command -v brew >/dev/null; then echo brew
  fi
}

install_system() {  # install_system python|git
  local what="$1" pm cmd
  pm="$(package_manager)"
  case "$pm:$what" in
    apt:python)    cmd="sudo apt-get update && sudo apt-get install -y python3 python3-venv python3-pip" ;;
    apt:git)       cmd="sudo apt-get install -y git" ;;
    dnf:python)    cmd="sudo dnf install -y python3 python3-pip" ;;
    dnf:git)       cmd="sudo dnf install -y git" ;;
    pacman:python) cmd="sudo pacman -S --needed --noconfirm python python-pip" ;;
    pacman:git)    cmd="sudo pacman -S --needed --noconfirm git" ;;
    zypper:python) cmd="sudo zypper install -y python3 python3-pip" ;;
    zypper:git)    cmd="sudo zypper install -y git" ;;
    brew:python)   cmd="brew install python@3.12" ;;
    brew:git)      cmd="brew install git" ;;
    *) fail "$what was not found and no known package manager was detected. Install it, then run this script again." ;;
  esac
  warn "$what is missing or too old. Suggested command:"
  info "  $cmd"
  ask "Run this command?" || fail "Install $what, then run this script again."
  bash -c "$cmd"
}

version_ok() {  # version_ok python -> 0 if >= 3.11
  "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null
}

find_python() {
  local c
  for c in python3.13 python3.12 python3.11 python3.14 python3 python; do
    if command -v "$c" >/dev/null && version_ok "$c"; then command -v "$c"; return 0; fi
  done
  return 1
}

step "Checking Python and git"
if [[ -n "$PYTHON" ]]; then
  version_ok "$PYTHON" || fail "$PYTHON is not a Python >= 3.11."
else
  PYTHON="$(find_python)" || { install_system python; PYTHON="$(find_python)" || fail "Python >= 3.11 not found after installation."; }
fi
PY_VERSION="$("$PYTHON" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
ok "Python $PY_VERSION ($PYTHON)"
FREE_MB="$(df -Pm "$TMP_INSTALL" | awk 'NR==2 {print $4}')"
info "Temporary files: $TMP_INSTALL (${FREE_MB} MB free)"
if (( FREE_MB < 8000 )); then
  warn "Less than 8 GB free on this disk: the PyTorch installation may fail."
fi

if ! "$PYTHON" -c 'import venv, ensurepip' 2>/dev/null; then
  if [[ "$(package_manager)" == apt ]]; then
    warn "The venv module is missing (package python${PY_VERSION}-venv)."
    ask "Run: sudo apt-get install -y python${PY_VERSION}-venv ?" \
      && sudo apt-get install -y "python${PY_VERSION}-venv" \
      || fail "Install python${PY_VERSION}-venv, then run this script again."
  else
    fail "Python's venv/ensurepip module is missing. Install it, then run this script again."
  fi
fi

command -v git >/dev/null || install_system git
ok "git $(git --version | awk '{print $3}')"

# ------------------------------------------------------------------------------
# 2. Virtual environment
# ------------------------------------------------------------------------------
step "Virtual environment: $VENV"
if [[ $RECREATE -eq 1 && -d "$VENV" ]]; then
  info "Deleting the existing environment..."
  rm -rf "$VENV"
fi
if [[ ! -x "$VENV/bin/python" ]]; then
  "$PYTHON" -m venv "$VENV"
  ok "Environment created"
else
  ok "Existing environment reused (--recreate to start from scratch)"
fi
VPY="$VENV/bin/python"
"$VPY" -m pip install --upgrade --quiet pip
ok "pip up to date"

# ------------------------------------------------------------------------------
# 3. PyTorch matching the hardware
# ------------------------------------------------------------------------------
step "PyTorch"
cuda_index() {  # picks the CUDA index from the version supported by the driver
  local v major minor
  v="$(nvidia-smi 2>/dev/null | grep -o 'CUDA Version: *[0-9]*\.[0-9]*' | grep -o '[0-9]*\.[0-9]*' || true)"
  [[ -z "$v" ]] && { echo cu126; return; }
  major="${v%%.*}"; minor="${v##*.}"
  if   (( major >= 13 )); then echo cu130
  elif (( major == 12 && minor >= 8 )); then echo cu128
  elif (( major == 12 && minor >= 6 )); then echo cu126
  else echo cu124
  fi
}

if [[ "$GPU" == auto ]]; then
  if [[ "$SYSTEM" == Darwin ]]; then GPU="mac"
  elif command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then GPU="nvidia"
  elif [[ -e /dev/kfd ]] || command -v rocminfo >/dev/null; then GPU="amd"
  else GPU="cpu"
  fi
  info "Detected hardware: $GPU"
fi

if [[ -z "$INDEX_URL" ]]; then
  case "$GPU" in
    nvidia) INDEX_URL="https://download.pytorch.org/whl/$(cuda_index)" ;;
    amd)    INDEX_URL="https://download.pytorch.org/whl/$ROCM_INDEX" ;;
    cpu)    INDEX_URL="https://download.pytorch.org/whl/cpu" ;;
    mac)    INDEX_URL="" ;;   # standard PyPI wheels (Apple MPS acceleration included)
    *) fail "--gpu must be auto, nvidia, amd or cpu (got: $GPU)" ;;
  esac
fi

if "$VPY" -c 'import torch, torchvision' 2>/dev/null; then
  ok "Already installed: torch $("$VPY" -c 'import torch; print(torch.__version__)') (--recreate to change variant)"
else
  info "Downloading torch + torchvision ${INDEX_URL:+from $INDEX_URL }(may exceed 1 GB)..."
  if [[ -n "$INDEX_URL" ]]; then
    "$VPY" -m pip install torch torchvision --index-url "$INDEX_URL"
  else
    "$VPY" -m pip install torch torchvision
  fi
  ok "torch $("$VPY" -c 'import torch; print(torch.__version__)')"
fi

# ------------------------------------------------------------------------------
# 4. AI and image libraries
# ------------------------------------------------------------------------------
step "AI libraries (pyiqa, CLIP, facenet-pytorch)"
# Pinned versions (pillow, numpy, pyiqa, tqdm, CLIP at a fixed commit).
"$VPY" -m pip install -r "$ROOT/requirements.txt"
# --no-deps: keeps facenet-pytorch from downgrading NumPy / torch.
"$VPY" -m pip install --no-deps -r "$ROOT/requirements-nodeps.txt"
ok "Libraries installed"

# ------------------------------------------------------------------------------
# 5. Check
# ------------------------------------------------------------------------------
step "Check"
"$VPY" - <<'EOF'
import torch, clip, pyiqa, numpy, PIL
from facenet_pytorch import MTCNN, InceptionResnetV1
gpu = torch.cuda.is_available()
mps = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
name = torch.cuda.get_device_name(0) if gpu else ("Apple MPS" if mps else "none (CPU)")
print(f"    torch {torch.__version__} | numpy {numpy.__version__} | GPU: {name}")
EOF
ok "All libraries import correctly"

# ------------------------------------------------------------------------------
# 6. Model pre-download
# ------------------------------------------------------------------------------
if [[ $MODELS -eq 1 ]]; then
  step "Pre-downloading the models (CLIP ViT-B/32, CLIP-IQA+, FaceNet)"
  "$VPY" - <<'EOF'
import clip, pyiqa
from facenet_pytorch import MTCNN, InceptionResnetV1
clip.load("ViT-B/32", device="cpu"); print("    ✓ CLIP ViT-B/32")
pyiqa.create_metric("clipiqa+", device="cpu"); print("    ✓ CLIP-IQA+")
MTCNN(device="cpu"); InceptionResnetV1(pretrained="vggface2"); print("    ✓ MTCNN + FaceNet (vggface2)")
EOF
fi

# ------------------------------------------------------------------------------
step "${G}Installation complete${N}"
REL_VPY="$VPY"; [[ "$VPY" == "$ROOT/"* ]] && REL_VPY="${VPY#"$ROOT/"}"
info "Graphical interface:  $REL_VPY interface.py"
info "Command line:         $REL_VPY photo_curator.py --config config.toml"
