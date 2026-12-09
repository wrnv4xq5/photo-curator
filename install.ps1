<#
==============================================================================
 Photo Curator - automatic installation of the prerequisites (Windows)
==============================================================================
 Usage (PowerShell, from the project folder):

   powershell -ExecutionPolicy Bypass -File .\install.ps1 [options]

   -Gpu auto|nvidia|cpu   Target hardware for PyTorch (default: auto)
   -IndexUrl URL          Force the PyTorch index (e.g. https://download.pytorch.org/whl/cu130)
   -Python PATH           Python interpreter to use (>= 3.11)
   -Venv DIR              Environment folder (default: .\.venv)
   -Recreate              Delete and recreate the environment
   -SkipModels            Do not pre-download the AI model weights
   -Yes                   Answer yes to questions (installation through winget)

 Steps: Python >= 3.11 and Git (installed through winget if missing) ->
 virtual environment -> PyTorch matching the GPU -> pyiqa, CLIP, facenet-pytorch
 -> check -> pre-download of the models (CLIP ViT-B/32, CLIP-IQA+,
 FaceNet/MTCNN) so that the first run works offline.

 Note: PyTorch has no official ROCm wheels for Windows, so AMD GPUs use the
 CPU version.
==============================================================================
#>
[CmdletBinding()]
param(
    [ValidateSet("auto", "nvidia", "cpu")] [string]$Gpu = "auto",
    [string]$IndexUrl = "",
    [string]$Python = "",
    [string]$Venv = "",
    [switch]$Recreate,
    [switch]$SkipModels,
    [switch]$Yes
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
if (-not $Venv) { $Venv = Join-Path $Root ".venv" }
$env:PYTHONIOENCODING = "utf-8"
$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"

function Step($m) { Write-Host ""; Write-Host "==> $m" -ForegroundColor Cyan }
function Info($m) { Write-Host "    $m" }
function Ok($m)   { Write-Host "    [OK] $m" -ForegroundColor Green }
function Warn($m) { Write-Host "    [!] $m" -ForegroundColor Yellow }
function Fail($m) { Write-Host "ERROR: $m" -ForegroundColor Red; exit 1 }

function Ask($question) {
    if ($Yes) { return $true }
    $r = Read-Host "    $question [y/N]"
    return ($r -match '^[yYoO]')
}

# Runs a native command and stops if it fails.
function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { Fail "failed: $Exe $($Arguments -join ' ') (code $LASTEXITCODE)" }
}

# Runs a native command silently; returns its output, or $null if it fails.
function Probe {
    param([string]$Exe, [string[]]$Arguments)
    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $output = & $Exe @Arguments 2>$null
        if ($LASTEXITCODE -eq 0) { return ($output | Out-String).Trim() }
    } catch { }
    finally { $ErrorActionPreference = $previous }
    return $null
}

function Update-Path {
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" +
                [Environment]::GetEnvironmentVariable("Path", "User")
}

$VersionCode = "import sys; print(sys.executable) if sys.version_info >= (3, 11) else sys.exit(1)"

function Find-Python {
    # 1. py.exe launcher (python.org installs)
    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($v in "3.13", "3.12", "3.11", "3.14") {
            $exe = Probe "py" @("-$v", "-c", $VersionCode)
            if ($exe) { return $exe }
        }
    }
    # 2. python.exe on the PATH (skipping the Microsoft Store alias)
    foreach ($c in Get-Command python, python3 -All -ErrorAction SilentlyContinue) {
        if ($c.Source -like "*WindowsApps*") { continue }
        $exe = Probe $c.Source @("-c", $VersionCode)
        if ($exe) { return $exe }
    }
    # 3. Default install locations
    foreach ($v in "313", "312", "311", "314") {
        foreach ($base in "$env:LOCALAPPDATA\Programs\Python", "$env:ProgramFiles") {
            $exe = Join-Path $base "Python$v\python.exe"
            if ((Test-Path $exe) -and (Probe $exe @("-c", $VersionCode))) { return $exe }
        }
    }
    return $null
}

function Install-Winget($id, $name) {
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        Fail "$name was not found and winget is not available. Install $name manually, then run this script again."
    }
    Warn "$name is missing. Suggested command:"
    Info "  winget install -e --id $id"
    if (-not (Ask "Run this command?")) { Fail "Install $name, then run this script again." }
    Invoke-Checked "winget" @("install", "-e", "--id", $id, "--accept-package-agreements", "--accept-source-agreements")
    Update-Path
}

# ------------------------------------------------------------------------------
# 1. Python >= 3.11 and Git
# ------------------------------------------------------------------------------
Step "Checking Python and Git"
if ($Python) {
    $PyExe = Probe $Python @("-c", $VersionCode)
    if (-not $PyExe) { Fail "$Python is not a Python >= 3.11." }
} else {
    $PyExe = Find-Python
    if (-not $PyExe) {
        Install-Winget "Python.Python.3.12" "Python 3.12"
        $PyExe = Find-Python
        if (-not $PyExe) { Fail "Python was installed but cannot be found: open a new terminal, then run this script again." }
    }
}
$PyVersion = Probe $PyExe @("-c", "import sys; print('%d.%d.%d' % sys.version_info[:3])")
Ok "Python $PyVersion ($PyExe)"

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Install-Winget "Git.Git" "Git"
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
        $gitDefault = Join-Path $env:ProgramFiles "Git\cmd"
        if (Test-Path (Join-Path $gitDefault "git.exe")) { $env:Path += ";$gitDefault" }
        else { Fail "Git was installed but cannot be found: open a new terminal, then run this script again." }
    }
}
Ok ((git --version) -join " ")

# ------------------------------------------------------------------------------
# 2. Virtual environment
# ------------------------------------------------------------------------------
Step "Virtual environment: $Venv"
if ($Recreate -and (Test-Path $Venv)) {
    Info "Deleting the existing environment..."
    Remove-Item -Recurse -Force $Venv
}
$VPy = Join-Path $Venv "Scripts\python.exe"
if (-not (Test-Path $VPy)) {
    Invoke-Checked $PyExe @("-m", "venv", $Venv)
    Ok "Environment created"
} else {
    Ok "Existing environment reused (-Recreate to start from scratch)"
}
Invoke-Checked $VPy @("-m", "pip", "install", "--upgrade", "--quiet", "pip")
Ok "pip up to date"

# ------------------------------------------------------------------------------
# 3. PyTorch matching the hardware
# ------------------------------------------------------------------------------
Step "PyTorch"
function Get-CudaIndex {
    $smi = Probe "nvidia-smi" @()
    if ($smi -and ($smi -match "CUDA Version:\s*(\d+)\.(\d+)")) {
        $major = [int]$Matches[1]; $minor = [int]$Matches[2]
        if ($major -ge 13) { return "cu130" }
        if ($major -eq 12 -and $minor -ge 8) { return "cu128" }
        if ($major -eq 12 -and $minor -ge 6) { return "cu126" }
        return "cu124"
    }
    return "cu126"
}

if ($Gpu -eq "auto") {
    if (Probe "nvidia-smi" @("-L")) {
        $Gpu = "nvidia"
    } else {
        $Gpu = "cpu"
        $cards = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | ForEach-Object { $_.Name }
        if ($cards -match "AMD|Radeon") { Warn "AMD GPU detected: PyTorch has no official ROCm build for Windows, the CPU version is used." }
    }
    Info "Selected hardware: $Gpu"
}
if (-not $IndexUrl) {
    if ($Gpu -eq "nvidia") { $IndexUrl = "https://download.pytorch.org/whl/$(Get-CudaIndex)" }
    else { $IndexUrl = "https://download.pytorch.org/whl/cpu" }
}

$TorchVersion = Probe $VPy @("-c", "import torch, torchvision; print(torch.__version__)")
if ($TorchVersion) {
    Ok "Already installed: torch $TorchVersion (-Recreate to change variant)"
} else {
    Info "Downloading torch + torchvision from $IndexUrl (may exceed 2 GB)..."
    Invoke-Checked $VPy @("-m", "pip", "install", "torch", "torchvision", "--index-url", $IndexUrl)
    Ok ("torch " + (Probe $VPy @("-c", "import torch; print(torch.__version__)")))
}

# ------------------------------------------------------------------------------
# 4. AI and image libraries
# ------------------------------------------------------------------------------
Step "AI libraries (pyiqa, CLIP, facenet-pytorch)"
# Pinned versions (pillow, numpy, pyiqa, tqdm, CLIP at a fixed commit).
Invoke-Checked $VPy @("-m", "pip", "install", "-r", (Join-Path $Root "requirements.txt"))
# --no-deps: keeps facenet-pytorch from downgrading NumPy / torch.
Invoke-Checked $VPy @("-m", "pip", "install", "--no-deps", "-r", (Join-Path $Root "requirements-nodeps.txt"))
Ok "Libraries installed"

# ------------------------------------------------------------------------------
# 5. Check and 6. model pre-download
# ------------------------------------------------------------------------------
function Invoke-PythonCode($code) {
    $tmp = Join-Path ([IO.Path]::GetTempPath()) ("photo_curator_" + [Guid]::NewGuid().ToString("N") + ".py")
    [IO.File]::WriteAllText($tmp, $code, (New-Object Text.UTF8Encoding $false))
    try { Invoke-Checked $VPy @($tmp) } finally { Remove-Item $tmp -ErrorAction SilentlyContinue }
}

Step "Check"
Invoke-PythonCode @'
import torch, clip, pyiqa, numpy, PIL
from facenet_pytorch import MTCNN, InceptionResnetV1
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)"
print(f"    torch {torch.__version__} | numpy {numpy.__version__} | GPU: {gpu}")
'@
Ok "All libraries import correctly"

if (-not $SkipModels) {
    Step "Pre-downloading the models (CLIP ViT-B/32, CLIP-IQA+, FaceNet)"
    Invoke-PythonCode @'
import clip, pyiqa
from facenet_pytorch import MTCNN, InceptionResnetV1
clip.load("ViT-B/32", device="cpu"); print("    [OK] CLIP ViT-B/32")
pyiqa.create_metric("clipiqa+", device="cpu"); print("    [OK] CLIP-IQA+")
MTCNN(device="cpu"); InceptionResnetV1(pretrained="vggface2"); print("    [OK] MTCNN + FaceNet (vggface2)")
'@
}

# ------------------------------------------------------------------------------
Step "Installation complete"
$RelVPy = $VPy
if ($VPy.StartsWith($Root + "\")) { $RelVPy = "." + $VPy.Substring($Root.Length) }
Info "Graphical interface:  $RelVPy interface.py"
Info "Command line:         $RelVPy photo_curator.py --config config.toml"
