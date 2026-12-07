#!/usr/bin/env bash
# ==============================================================================
#  Photo Curator - installation automatique des prérequis (Linux / macOS)
# ==============================================================================
#  Usage :  ./install.sh [options]
#
#    --gpu auto|nvidia|amd|cpu   Matériel cible pour PyTorch (défaut : auto)
#    --index-url URL             Forcer l'index PyTorch (ex: .../whl/cu130)
#    --python CHEMIN             Interpréteur Python à utiliser (>= 3.11)
#    --venv DOSSIER              Dossier de l'environnement (défaut : ./.venv)
#    --recreer                   Supprimer et recréer l'environnement
#    --tmp DOSSIER               Dossier temporaire pour pip (défaut : ./.tmp-install)
#    --sans-modeles              Ne pas pré-télécharger les poids des modèles IA
#    -y, --oui                   Répondre oui aux questions (paquets système)
#    -h, --help                  Afficher cette aide
#
#  Étapes : Python >= 3.11 et git (proposés via le gestionnaire de paquets si
#  absents) -> environnement virtuel -> PyTorch adapté au GPU -> pyiqa, CLIP,
#  facenet-pytorch -> vérification -> pré-téléchargement des modèles (CLIP
#  ViT-B/32, CLIP-IQA+, FaceNet/MTCNN) pour que la première exécution soit
#  utilisable hors ligne.
# ==============================================================================
set -euo pipefail

DOSSIER="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU="auto"
INDEX_URL=""
PYTHON=""
VENV="$DOSSIER/.venv"
RECREER=0
MODELES=1
OUI=0
TMP_INSTALL="$DOSSIER/.tmp-install"
ROCM_INDEX="rocm6.4"   # version ROCm des roues PyTorch pour AMD (cf. README)

usage() { sed -n '5,21p' "$0" | sed 's/^# \{0,1\}//'; exit 0; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU="${2:?}"; shift 2 ;;
    --index-url) INDEX_URL="${2:?}"; shift 2 ;;
    --python) PYTHON="${2:?}"; shift 2 ;;
    --venv) VENV="$(realpath -m "${2:?}")"; shift 2 ;;
    --recreer) RECREER=1; shift ;;
    --tmp) TMP_INSTALL="$(realpath -m "${2:?}")"; shift 2 ;;
    --sans-modeles) MODELES=0; shift ;;
    -y|--oui) OUI=1; shift ;;
    -h|--help) usage ;;
    *) echo "Option inconnue : $1 (voir --help)" >&2; exit 2 ;;
  esac
done

if [[ -t 1 ]]; then B=$'\e[1m'; V=$'\e[32m'; J=$'\e[33m'; R=$'\e[31m'; N=$'\e[0m'; else B=""; V=""; J=""; R=""; N=""; fi
etape() { echo; echo "${B}==> $*${N}"; }
info()  { echo "    $*"; }
ok()    { echo "    ${V}✓${N} $*"; }
avert() { echo "    ${J}!${N} $*"; }
echec() { echo "${R}ERREUR :${N} $*" >&2; exit 1; }

demander() {  # demander "question" -> 0 si oui
  [[ $OUI -eq 1 ]] && return 0
  [[ -t 0 ]] || return 1
  local r; read -r -p "    $1 [o/N] " r
  [[ "$r" =~ ^[oOyY] ]]
}

SYSTEME="$(uname -s)"

# ------------------------------------------------------------------------------
# 0. Fichiers temporaires sur le disque (et non dans /tmp)
# ------------------------------------------------------------------------------
# Sur certains systèmes (SteamOS / Steam Deck, distributions avec /tmp en tmpfs),
# /tmp est un disque en RAM limité à quelques Go : pip y décompresse les roues
# PyTorch (> 1 Go, plusieurs Go une fois extraites) et échoue avec
# « OSError: [Errno 28] No space left on device ». On redirige donc tous les
# fichiers temporaires et le cache pip vers un dossier sur le disque local.
mkdir -p "$TMP_INSTALL/tmp" "$TMP_INSTALL/pip-cache"
export TMPDIR="$TMP_INSTALL/tmp" TEMP="$TMP_INSTALL/tmp" TMP="$TMP_INSTALL/tmp"
export PIP_CACHE_DIR="$TMP_INSTALL/pip-cache"
nettoyer_tmp() { rm -rf "$TMP_INSTALL"; }
trap nettoyer_tmp EXIT

# ------------------------------------------------------------------------------
# 1. Paquets système : Python >= 3.11 et git
# ------------------------------------------------------------------------------
gestionnaire_paquets() {
  if command -v apt-get >/dev/null; then echo apt
  elif command -v dnf >/dev/null; then echo dnf
  elif command -v pacman >/dev/null; then echo pacman
  elif command -v zypper >/dev/null; then echo zypper
  elif command -v brew >/dev/null; then echo brew
  fi
}

installer_systeme() {  # installer_systeme python|git
  local quoi="$1" gp cmd
  gp="$(gestionnaire_paquets)"
  case "$gp:$quoi" in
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
    *) echec "$quoi est introuvable et aucun gestionnaire de paquets connu n'a été détecté. Installez-le puis relancez." ;;
  esac
  avert "$quoi est absent ou trop ancien. Commande proposée :"
  info "  $cmd"
  demander "Exécuter cette commande ?" || echec "Installez $quoi puis relancez ce script."
  bash -c "$cmd"
}

version_ok() {  # version_ok python -> 0 si >= 3.11
  "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null
}

trouver_python() {
  local c
  for c in python3.13 python3.12 python3.11 python3.14 python3 python; do
    if command -v "$c" >/dev/null && version_ok "$c"; then command -v "$c"; return 0; fi
  done
  return 1
}

etape "Vérification de Python et git"
if [[ -n "$PYTHON" ]]; then
  version_ok "$PYTHON" || echec "$PYTHON n'est pas un Python >= 3.11."
else
  PYTHON="$(trouver_python)" || { installer_systeme python; PYTHON="$(trouver_python)" || echec "Python >= 3.11 introuvable après installation."; }
fi
PY_VERSION="$("$PYTHON" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
ok "Python $PY_VERSION ($PYTHON)"
LIBRE_MO="$(df -Pm "$TMP_INSTALL" | awk 'NR==2 {print $4}')"
info "Fichiers temporaires : $TMP_INSTALL (${LIBRE_MO} Mo libres)"
if (( LIBRE_MO < 8000 )); then
  avert "Moins de 8 Go libres sur ce disque : l'installation de PyTorch risque d'échouer."
fi

if ! "$PYTHON" -c 'import venv, ensurepip' 2>/dev/null; then
  if [[ "$(gestionnaire_paquets)" == apt ]]; then
    avert "Le module venv est absent (paquet python${PY_VERSION}-venv)."
    demander "Exécuter : sudo apt-get install -y python${PY_VERSION}-venv ?" \
      && sudo apt-get install -y "python${PY_VERSION}-venv" \
      || echec "Installez python${PY_VERSION}-venv puis relancez."
  else
    echec "Le module venv/ensurepip de Python est absent. Installez-le puis relancez."
  fi
fi

command -v git >/dev/null || installer_systeme git
ok "git $(git --version | awk '{print $3}')"

# ------------------------------------------------------------------------------
# 2. Environnement virtuel
# ------------------------------------------------------------------------------
etape "Environnement virtuel : $VENV"
if [[ $RECREER -eq 1 && -d "$VENV" ]]; then
  info "Suppression de l'environnement existant..."
  rm -rf "$VENV"
fi
if [[ ! -x "$VENV/bin/python" ]]; then
  "$PYTHON" -m venv "$VENV"
  ok "Environnement créé"
else
  ok "Environnement existant réutilisé (--recreer pour repartir de zéro)"
fi
VPY="$VENV/bin/python"
"$VPY" -m pip install --upgrade --quiet pip
ok "pip à jour"

# ------------------------------------------------------------------------------
# 3. PyTorch adapté au matériel
# ------------------------------------------------------------------------------
etape "PyTorch"
index_cuda() {  # choisit l'index CUDA selon la version supportée par le pilote
  local v maj min
  v="$(nvidia-smi 2>/dev/null | grep -o 'CUDA Version: *[0-9]*\.[0-9]*' | grep -o '[0-9]*\.[0-9]*' || true)"
  [[ -z "$v" ]] && { echo cu126; return; }
  maj="${v%%.*}"; min="${v##*.}"
  if   (( maj >= 13 )); then echo cu130
  elif (( maj == 12 && min >= 8 )); then echo cu128
  elif (( maj == 12 && min >= 6 )); then echo cu126
  else echo cu124
  fi
}

if [[ "$GPU" == auto ]]; then
  if [[ "$SYSTEME" == Darwin ]]; then GPU="mac"
  elif command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then GPU="nvidia"
  elif [[ -e /dev/kfd ]] || command -v rocminfo >/dev/null; then GPU="amd"
  else GPU="cpu"
  fi
  info "Matériel détecté : $GPU"
fi

if [[ -z "$INDEX_URL" ]]; then
  case "$GPU" in
    nvidia) INDEX_URL="https://download.pytorch.org/whl/$(index_cuda)" ;;
    amd)    INDEX_URL="https://download.pytorch.org/whl/$ROCM_INDEX" ;;
    cpu)    INDEX_URL="https://download.pytorch.org/whl/cpu" ;;
    mac)    INDEX_URL="" ;;   # roues PyPI standard (accélération Apple MPS incluse)
    *) echec "--gpu doit valoir auto, nvidia, amd ou cpu (reçu : $GPU)" ;;
  esac
fi

if "$VPY" -c 'import torch, torchvision' 2>/dev/null; then
  ok "Déjà installé : torch $("$VPY" -c 'import torch; print(torch.__version__)') (--recreer pour changer de variante)"
else
  info "Téléchargement de torch + torchvision ${INDEX_URL:+depuis $INDEX_URL }(peut dépasser 1 Go)..."
  if [[ -n "$INDEX_URL" ]]; then
    "$VPY" -m pip install torch torchvision --index-url "$INDEX_URL"
  else
    "$VPY" -m pip install torch torchvision
  fi
  ok "torch $("$VPY" -c 'import torch; print(torch.__version__)')"
fi

# ------------------------------------------------------------------------------
# 4. Bibliothèques IA et image
# ------------------------------------------------------------------------------
etape "Bibliothèques IA (pyiqa, CLIP, facenet-pytorch)"
# Versions épinglées (pillow, numpy, pyiqa, tqdm, CLIP à un commit figé).
"$VPY" -m pip install -r "$DOSSIER/requirements.txt"
# --no-deps : évite que facenet-pytorch ne rétrograde NumPy / torch.
"$VPY" -m pip install --no-deps -r "$DOSSIER/requirements-nodeps.txt"
ok "Bibliothèques installées"

# ------------------------------------------------------------------------------
# 5. Vérification
# ------------------------------------------------------------------------------
etape "Vérification"
"$VPY" - <<'EOF'
import torch, clip, pyiqa, numpy, PIL
from facenet_pytorch import MTCNN, InceptionResnetV1
gpu = torch.cuda.is_available()
mps = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
nom = torch.cuda.get_device_name(0) if gpu else ("Apple MPS" if mps else "aucun (CPU)")
print(f"    torch {torch.__version__} | numpy {numpy.__version__} | GPU : {nom}")
EOF
ok "Toutes les bibliothèques s'importent correctement"

# ------------------------------------------------------------------------------
# 6. Pré-téléchargement des modèles
# ------------------------------------------------------------------------------
if [[ $MODELES -eq 1 ]]; then
  etape "Pré-téléchargement des modèles (CLIP ViT-B/32, CLIP-IQA+, FaceNet)"
  "$VPY" - <<'EOF'
import clip, pyiqa
from facenet_pytorch import MTCNN, InceptionResnetV1
clip.load("ViT-B/32", device="cpu"); print("    ✓ CLIP ViT-B/32")
pyiqa.create_metric("clipiqa+", device="cpu"); print("    ✓ CLIP-IQA+")
MTCNN(device="cpu"); InceptionResnetV1(pretrained="vggface2"); print("    ✓ MTCNN + FaceNet (vggface2)")
EOF
fi

# ------------------------------------------------------------------------------
etape "${V}Installation terminée${N}"
REL_VPY="$VPY"; [[ "$VPY" == "$DOSSIER/"* ]] && REL_VPY="${VPY#"$DOSSIER/"}"
info "Interface graphique :  $REL_VPY interface.py"
info "Ligne de commande   :  $REL_VPY photo_curator.py --config config.toml"
