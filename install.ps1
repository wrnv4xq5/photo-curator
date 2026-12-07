<#
==============================================================================
 Photo Curator - installation automatique des prérequis (Windows)
==============================================================================
 Usage (PowerShell, depuis le dossier du projet) :

   powershell -ExecutionPolicy Bypass -File .\install.ps1 [options]

   -Gpu auto|nvidia|cpu   Matériel cible pour PyTorch (défaut : auto)
   -IndexUrl URL          Forcer l'index PyTorch (ex: https://download.pytorch.org/whl/cu130)
   -Python CHEMIN         Interpréteur Python à utiliser (>= 3.11)
   -Venv DOSSIER          Dossier de l'environnement (défaut : .\.venv)
   -Recreer               Supprimer et recréer l'environnement
   -SansModeles           Ne pas pré-télécharger les poids des modèles IA
   -Oui                   Répondre oui aux questions (installation via winget)

 Étapes : Python >= 3.11 et Git (installés via winget si absents) ->
 environnement virtuel -> PyTorch adapté au GPU -> pyiqa, CLIP, facenet-pytorch
 -> vérification -> pré-téléchargement des modèles (CLIP ViT-B/32, CLIP-IQA+,
 FaceNet/MTCNN) pour que la première exécution soit utilisable hors ligne.

 Note : PyTorch ne propose pas de roues ROCm officielles pour Windows ; les
 GPU AMD utilisent donc la version CPU.
==============================================================================
#>
[CmdletBinding()]
param(
    [ValidateSet("auto", "nvidia", "cpu")] [string]$Gpu = "auto",
    [string]$IndexUrl = "",
    [string]$Python = "",
    [string]$Venv = "",
    [switch]$Recreer,
    [switch]$SansModeles,
    [switch]$Oui
)

$ErrorActionPreference = "Stop"
$Dossier = $PSScriptRoot
if (-not $Venv) { $Venv = Join-Path $Dossier ".venv" }
$env:PYTHONIOENCODING = "utf-8"
$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"

function Etape($m) { Write-Host ""; Write-Host "==> $m" -ForegroundColor Cyan }
function Info($m)  { Write-Host "    $m" }
function Ok($m)    { Write-Host "    [OK] $m" -ForegroundColor Green }
function Avert($m) { Write-Host "    [!] $m" -ForegroundColor Yellow }
function Echec($m) { Write-Host "ERREUR : $m" -ForegroundColor Red; exit 1 }

function Demander($question) {
    if ($Oui) { return $true }
    $r = Read-Host "    $question [o/N]"
    return ($r -match '^[oOyY]')
}

# Exécute une commande native et s'arrête si elle échoue.
function Executer {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { Echec "échec de : $Exe $($Arguments -join ' ') (code $LASTEXITCODE)" }
}

# Exécute une commande native silencieusement ; renvoie sa sortie ou $null en cas d'échec.
function Sonder {
    param([string]$Exe, [string[]]$Arguments)
    $ancien = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $sortie = & $Exe @Arguments 2>$null
        if ($LASTEXITCODE -eq 0) { return ($sortie | Out-String).Trim() }
    } catch { }
    finally { $ErrorActionPreference = $ancien }
    return $null
}

function Rafraichir-Path {
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" +
                [Environment]::GetEnvironmentVariable("Path", "User")
}

$CodeVersion = "import sys; print(sys.executable) if sys.version_info >= (3, 11) else sys.exit(1)"

function Trouver-Python {
    # 1. Lanceur py.exe (installations python.org)
    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($v in "3.13", "3.12", "3.11", "3.14") {
            $exe = Sonder "py" @("-$v", "-c", $CodeVersion)
            if ($exe) { return $exe }
        }
    }
    # 2. python.exe sur le PATH (en évitant l'alias du Microsoft Store)
    foreach ($c in Get-Command python, python3 -All -ErrorAction SilentlyContinue) {
        if ($c.Source -like "*WindowsApps*") { continue }
        $exe = Sonder $c.Source @("-c", $CodeVersion)
        if ($exe) { return $exe }
    }
    # 3. Emplacements d'installation par défaut
    foreach ($v in "313", "312", "311", "314") {
        foreach ($base in "$env:LOCALAPPDATA\Programs\Python", "$env:ProgramFiles") {
            $exe = Join-Path $base "Python$v\python.exe"
            if ((Test-Path $exe) -and (Sonder $exe @("-c", $CodeVersion))) { return $exe }
        }
    }
    return $null
}

function Installer-Winget($id, $nom) {
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        Echec "$nom est introuvable et winget n'est pas disponible. Installez $nom manuellement puis relancez."
    }
    Avert "$nom est absent. Commande proposée :"
    Info "  winget install -e --id $id"
    if (-not (Demander "Exécuter cette commande ?")) { Echec "Installez $nom puis relancez ce script." }
    Executer "winget" @("install", "-e", "--id", $id, "--accept-package-agreements", "--accept-source-agreements")
    Rafraichir-Path
}

# ------------------------------------------------------------------------------
# 1. Python >= 3.11 et Git
# ------------------------------------------------------------------------------
Etape "Vérification de Python et Git"
if ($Python) {
    $PyExe = Sonder $Python @("-c", $CodeVersion)
    if (-not $PyExe) { Echec "$Python n'est pas un Python >= 3.11." }
} else {
    $PyExe = Trouver-Python
    if (-not $PyExe) {
        Installer-Winget "Python.Python.3.12" "Python 3.12"
        $PyExe = Trouver-Python
        if (-not $PyExe) { Echec "Python installé mais introuvable : ouvrez un nouveau terminal puis relancez." }
    }
}
$PyVersion = Sonder $PyExe @("-c", "import sys; print('%d.%d.%d' % sys.version_info[:3])")
Ok "Python $PyVersion ($PyExe)"

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Installer-Winget "Git.Git" "Git"
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
        $gitDefaut = Join-Path $env:ProgramFiles "Git\cmd"
        if (Test-Path (Join-Path $gitDefaut "git.exe")) { $env:Path += ";$gitDefaut" }
        else { Echec "Git installé mais introuvable : ouvrez un nouveau terminal puis relancez." }
    }
}
Ok ((git --version) -join " ")

# ------------------------------------------------------------------------------
# 2. Environnement virtuel
# ------------------------------------------------------------------------------
Etape "Environnement virtuel : $Venv"
if ($Recreer -and (Test-Path $Venv)) {
    Info "Suppression de l'environnement existant..."
    Remove-Item -Recurse -Force $Venv
}
$VPy = Join-Path $Venv "Scripts\python.exe"
if (-not (Test-Path $VPy)) {
    Executer $PyExe @("-m", "venv", $Venv)
    Ok "Environnement créé"
} else {
    Ok "Environnement existant réutilisé (-Recreer pour repartir de zéro)"
}
Executer $VPy @("-m", "pip", "install", "--upgrade", "--quiet", "pip")
Ok "pip à jour"

# ------------------------------------------------------------------------------
# 3. PyTorch adapté au matériel
# ------------------------------------------------------------------------------
Etape "PyTorch"
function Index-Cuda {
    $smi = Sonder "nvidia-smi" @()
    if ($smi -and ($smi -match "CUDA Version:\s*(\d+)\.(\d+)")) {
        $maj = [int]$Matches[1]; $min = [int]$Matches[2]
        if ($maj -ge 13) { return "cu130" }
        if ($maj -eq 12 -and $min -ge 8) { return "cu128" }
        if ($maj -eq 12 -and $min -ge 6) { return "cu126" }
        return "cu124"
    }
    return "cu126"
}

if ($Gpu -eq "auto") {
    if (Sonder "nvidia-smi" @("-L")) {
        $Gpu = "nvidia"
    } else {
        $Gpu = "cpu"
        $cartes = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | ForEach-Object { $_.Name }
        if ($cartes -match "AMD|Radeon") { Avert "GPU AMD détecté : PyTorch n'a pas de version ROCm officielle sous Windows, la version CPU est utilisée." }
    }
    Info "Matériel retenu : $Gpu"
}
if (-not $IndexUrl) {
    if ($Gpu -eq "nvidia") { $IndexUrl = "https://download.pytorch.org/whl/$(Index-Cuda)" }
    else { $IndexUrl = "https://download.pytorch.org/whl/cpu" }
}

$TorchVersion = Sonder $VPy @("-c", "import torch, torchvision; print(torch.__version__)")
if ($TorchVersion) {
    Ok "Déjà installé : torch $TorchVersion (-Recreer pour changer de variante)"
} else {
    Info "Téléchargement de torch + torchvision depuis $IndexUrl (peut dépasser 2 Go)..."
    Executer $VPy @("-m", "pip", "install", "torch", "torchvision", "--index-url", $IndexUrl)
    Ok ("torch " + (Sonder $VPy @("-c", "import torch; print(torch.__version__)")))
}

# ------------------------------------------------------------------------------
# 4. Bibliothèques IA et image
# ------------------------------------------------------------------------------
Etape "Bibliothèques IA (pyiqa, CLIP, facenet-pytorch)"
# Versions épinglées (pillow, numpy, pyiqa, tqdm, CLIP à un commit figé).
Executer $VPy @("-m", "pip", "install", "-r", (Join-Path $Dossier "requirements.txt"))
# --no-deps : évite que facenet-pytorch ne rétrograde NumPy / torch.
Executer $VPy @("-m", "pip", "install", "--no-deps", "-r", (Join-Path $Dossier "requirements-nodeps.txt"))
Ok "Bibliothèques installées"

# ------------------------------------------------------------------------------
# 5. Vérification et 6. pré-téléchargement des modèles
# ------------------------------------------------------------------------------
function Executer-Python($code) {
    $tmp = Join-Path ([IO.Path]::GetTempPath()) ("photo_curator_" + [Guid]::NewGuid().ToString("N") + ".py")
    [IO.File]::WriteAllText($tmp, $code, (New-Object Text.UTF8Encoding $false))
    try { Executer $VPy @($tmp) } finally { Remove-Item $tmp -ErrorAction SilentlyContinue }
}

Etape "Vérification"
Executer-Python @'
import torch, clip, pyiqa, numpy, PIL
from facenet_pytorch import MTCNN, InceptionResnetV1
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "aucun (CPU)"
print(f"    torch {torch.__version__} | numpy {numpy.__version__} | GPU : {gpu}")
'@
Ok "Toutes les bibliothèques s'importent correctement"

if (-not $SansModeles) {
    Etape "Pré-téléchargement des modèles (CLIP ViT-B/32, CLIP-IQA+, FaceNet)"
    Executer-Python @'
import clip, pyiqa
from facenet_pytorch import MTCNN, InceptionResnetV1
clip.load("ViT-B/32", device="cpu"); print("    [OK] CLIP ViT-B/32")
pyiqa.create_metric("clipiqa+", device="cpu"); print("    [OK] CLIP-IQA+")
MTCNN(device="cpu"); InceptionResnetV1(pretrained="vggface2"); print("    [OK] MTCNN + FaceNet (vggface2)")
'@
}

# ------------------------------------------------------------------------------
Etape "Installation terminée"
$RelVPy = $VPy
if ($VPy.StartsWith($Dossier + "\")) { $RelVPy = "." + $VPy.Substring($Dossier.Length) }
Info "Interface graphique :  $RelVPy interface.py"
Info "Ligne de commande   :  $RelVPy photo_curator.py --config config.toml"
