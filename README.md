# AI Local Photo Album Curator (`photo_curator.py`)

A 100% local, GPU-accelerated Python script that automatically curates a cohesive photo album (e.g., 120–150 photos across a year) from a large personal photo library.

Instead of manually sorting through hundreds or thousands of candid shots, `photo_curator.py` evaluates every image locally using computer vision models and selects the sharpest, most expressive, and most diverse moments—without uploading a single photo to the cloud.

![The Photo Curator interface: profile settings with presets, sliders and live folder checks](docs/screenshots/interface.png)

> For a detailed list of every installed library and AI model (purpose, upstream GitHub / Hugging Face links, storage locations), see [TECHNICAL.md](TECHNICAL.md).

---

## Key Features

* **Fully config-driven (`config.toml`):** every parameter lives in a commented TOML file. One script, as many profiles as you want (`--config config_summer_holiday.toml`), with optional profile inheritance (`inherit_from = "config.toml"`).
* **Optional multi-person face recognition (`FaceNet`):** recognise 0, 1 or N people, each from 1–3 reference portraits. Each person is either **mandatory** (strict filter, `"any"` / `"all"` mode) or a simple **score bonus**, and recognised names are added to exported filenames. Can be switched off entirely for landscape/travel albums.
* **Element & scene detection (`CLIP`):** look for objects or environments (sea, mountains, forest, car, office…) from text descriptions, as a filter or a bonus — computed from cached embeddings, no extra GPU pass on images.
* **Subject-Specific Quality Checks:**
  * **Full-Resolution Face Sharpness:** Laplacian edge variance on the full-resolution face crop, to eliminate motion-blurred faces even when the background is sharp.
  * **Open Eyes & Frontality:** 5-point facial landmarks (`MTCNN`) penalise blinking or extreme side/back-of-head angles.
  * **Minimum Face Size:** tiny, unrecognisable background faces are ignored.
  * **Automatic weight redistribution:** when face recognition is off, or a photo has no face, the face weights are moved onto aesthetics and mood.
* **Global Aesthetic & Mood Scoring (`CLIP-IQA+` & `CLIP`):** lighting, composition and framing, plus configurable semantic prompts (joy, celebrations, outdoor play…).
* **Smart Event & Diversity Filtering:**
  * Groups shots into distinct **events** and picks the best shot per event first so a single party or outing doesn't monopolise the album.
  * Minimum time spacing and `CLIP` visual similarity thresholds prevent burst duplicates.
  * **Soft monthly pacing** (a guide, not a hard cap) and landscape/portrait balance for photo book printing.
* **Persistent JSON Cache (`scores_cache.json`):** all heavy inference is cached. Tweaking weights, thresholds, people or elements and re-running takes **under 1 second**. Caches produced by the previous `photo2.py` are reused as-is.
* **Contact sheet (`contact_sheet.html`):** every run writes an HTML page next to the exported photos, with a thumbnail of each pick, its score broken down (aesthetics, face sharpness, framing/eyes, mood × weights), its bonuses, monthly pacing adjustment, and *why* it was picked (best of its event, extra shot from an event, or portrait-ratio filler). The fastest way to tune thresholds.
* **Phone photos handled correctly:** the EXIF orientation tag is applied before any analysis (portrait/landscape, face detection, scores), and the capture date is read from `DateTimeOriginal`. Photos without EXIF data (WhatsApp, screenshots…) get the date written in their file name (`IMG-20240512-WA0001.jpg`, `PXL_20240512_153012345.jpg`, `Screenshot_2024-05-12-15-30-12.png`) rather than the file's modification date, which changes whenever photos are copied.
* **Your last word on the selection:** `always_include` forces photos into the album and `never_include` keeps them out (file names, paths or wildcards), straight from what you see on the contact sheet.
* **Fast first run:** each photo is decoded once, in background threads, while the previous batch runs through CLIP and CLIP-IQA+ as a GPU batch. A progress bar (or, in the interface, a progress line updated every 2 seconds) shows what is running (model loading, which is long on the first run while the weights download, then aesthetic score, CLIP and faces) with the elapsed and remaining time, so a long batch never looks stuck.

---

## Prerequisites

Before installing, verify that your system meets these requirements:

1. **Python 3.11 or newer** (3.12 / 3.13 recommended; installed automatically by the scripts if missing):
   * Linux: `python3 --version`
   * Windows: `python --version` (Download from [python.org](https://www.python.org/downloads/) and check **"Add python.exe to PATH"** during setup).
2. **Git** (installed automatically by the scripts if missing): required to install OpenAI's `CLIP` package directly from GitHub.
   * Linux: `git --version` (install via `sudo apt install git` or your distro's package manager).
   * Windows: Install [Git for Windows](https://git-scm.com/download/win).
3. **Hardware:**
   * **RAM:** At least 8 GB recommended (images are automatically downscaled to 768px/1024px in memory during AI inference).
   * **GPU (Optional):** Works on CPU, NVIDIA GPUs (CUDA), and AMD GPUs on Linux (ROCm).

---

## Installation

### Automatic installation (recommended)

One script per platform installs everything: it checks Python ≥ 3.11 and Git (and offers to install them through your package manager / `winget` if missing), creates `.venv`, picks the right PyTorch build for your GPU, installs `pyiqa`, `CLIP` and `facenet-pytorch`, verifies the imports, and pre-downloads the model weights (CLIP ViT-B/32, CLIP-IQA+, FaceNet) so the first run works offline.

* **Linux / macOS:**
  ```bash
  git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git && cd YOUR_REPO
  ./install.sh
  ```
* **Windows (PowerShell):**
  ```powershell
  git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git; cd YOUR_REPO
  powershell -ExecutionPolicy Bypass -File .\install.ps1
  ```
  *(No Git yet? Download the repository as a ZIP from GitHub, extract it, and run the same command: the script installs Git for you.)*

GPU detection is automatic: NVIDIA → CUDA build matching your driver (`cu124` / `cu126` / `cu128` / `cu130`), AMD on Linux → ROCm 6.4 build, otherwise CPU (PyTorch has no official ROCm build for Windows). The script can be re-run safely; it reuses what is already installed.

| Option (`install.sh` / `install.ps1`) | Effect |
| :--- | :--- |
| `--gpu nvidia\|amd\|cpu` / `-Gpu nvidia\|cpu` | Force the PyTorch build instead of auto-detection. |
| `--index-url URL` / `-IndexUrl URL` | Use a specific PyTorch wheel index (e.g. `https://download.pytorch.org/whl/rocm7.2`). |
| `--python PATH` / `-Python PATH` | Use a specific Python interpreter. |
| `--venv DIR` / `-Venv DIR` | Environment folder (default `.venv`). |
| `--recreate` / `-Recreate` | Delete and recreate the environment (e.g. to switch GPU build). |
| `--skip-models` / `-SkipModels` | Skip the model weights pre-download. |
| `-y`, `--yes` / `-Yes` | Answer yes to the system-package installation prompts. |

### Manual installation

#### Option A: Linux (NVIDIA, AMD ROCm, or CPU)

1. **Clone the repository and create a virtual environment:**
   ```bash
   git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
   cd YOUR_REPO
   python3 -m venv .venv
   ```

2. **Install PyTorch** (pick the command matching your hardware):
   * *NVIDIA GPU or CPU:*
     ```bash
     .venv/bin/pip install --upgrade pip
     .venv/bin/pip install torch torchvision
     ```
   * *AMD Radeon GPU (ROCm 6.4):*
     ```bash
     .venv/bin/pip install --upgrade pip
     .venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.4
     ```

3. **Install AI & Image Processing Libraries:**
   ```bash
   .venv/bin/pip install -r requirements.txt                     # pinned versions, CLIP at a fixed commit
   .venv/bin/pip install --no-deps -r requirements-nodeps.txt    # facenet-pytorch
   ```
   *(Note: `--no-deps` prevents `facenet-pytorch` from attempting to downgrade NumPy 2.x on Python 3.12+).*

4. **Verify your environment:**
   ```bash
   .venv/bin/python -c "import torch, clip, pyiqa; from facenet_pytorch import MTCNN, InceptionResnetV1; print('Setup OK | GPU:', torch.cuda.is_available())"
   ```

---

#### Option B: Windows (NVIDIA CUDA or CPU)

1. **Clone the repository and create a virtual environment in PowerShell:**
   ```powershell
   git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
   cd YOUR_REPO
   python -m venv .venv
   ```

2. **Install PyTorch:**
   * *NVIDIA GPU (CUDA 12.6 — use `cu128`/`cu130` for recent drivers or RTX 50 series):*
     ```powershell
     .venv\Scripts\python.exe -m pip install --upgrade pip
     .venv\Scripts\pip.exe install torch torchvision --index-url https://download.pytorch.org/whl/cu126
     ```
   * *CPU Only:*
     ```powershell
     .venv\Scripts\python.exe -m pip install --upgrade pip
     .venv\Scripts\pip.exe install torch torchvision
     ```

3. **Install AI & Image Processing Libraries:**
   ```powershell
   .venv\Scripts\pip.exe install -r requirements.txt
   .venv\Scripts\pip.exe install --no-deps -r requirements-nodeps.txt
   ```

4. **Verify your environment:**
   ```powershell
   .venv\Scripts\python.exe -c "import torch, clip, pyiqa; from facenet_pytorch import MTCNN, InceptionResnetV1; print('Setup OK | GPU:', torch.cuda.is_available())"
   ```

---

## Usage

```bash
python photo_curator.py                              # uses ./config.toml
python photo_curator.py --config config_summer_holiday.toml
python photo_curator.py -c person_a/config.toml --diagnostic
```

* `-c` / `--config`: TOML file to use (default: `config.toml` in the current directory).
* `--diagnostic`: prints how many photos were rejected by each filter, how often each person/element was found, and the CLIP similarity distribution (median / p90 / p99 / max) of each element — the fastest way to calibrate `threshold`.

**All relative paths in a config file are resolved from the folder that contains that config file**, not from the current directory. This makes it easy to keep one script and one config per album.

### Folder Structure

```text
YOUR_REPO/
├── .venv/                       # Shared virtual environment
├── photo_curator.py             # Single shared script
├── interface.py / .html         # Optional graphical interface
├── toml_common.py               # Profile loading shared by both (standard library only)
├── locales/                     # Interface texts (en.json, fr.json)
├── requirements*.txt            # Pinned Python dependencies (used by the install scripts)
├── tests/                       # pytest suite (no GPU or model needed)
├── config.toml                  # Default, fully commented config (template)
├── examples/                    # Ready-made profiles for common albums (see below)
├── docs/screenshots/            # Images used in this README
├── person_a/
│   ├── config.toml              # source = "." ; targets -> reference_faces
│   ├── reference_faces/         # 1 to 3 clear solo portraits of Person A (auto-excluded from scan)
│   ├── [your photos / subfolders]
│   ├── scores_cache.json        # Auto-generated cache
│   └── album_selection/         # Auto-generated curated output
├── person_b/
│   ├── config.toml
│   ├── reference_faces/
│   └── [your photos / subfolders]
└── holidays_2026/
    ├── config_holidays.toml     # faces off, scene detection on
    └── [your photos]
```

### Step-by-Step Execution

1. **Create an album folder** (e.g. `person_a/`) and put your photos in it (`.jpg`, `.jpeg`, `.png`, `.webp`; nested subfolders are supported).
2. **Copy `config.toml`** into `person_a/` and adjust it (or create a short profile that inherits from it, see below).
3. **Add reference portraits** (if face recognition is used): e.g. `person_a/reference_faces/` with **1 to 3 clear, front-facing solo photos**.
4. **Run the script:**
   * **Linux** (`systemd-inhibit` prevents sleep during the long first run):
     ```bash
     systemd-inhibit --what=sleep:idle .venv/bin/python photo_curator.py -c person_a/config.toml
     ```
   * **Windows:**
     ```powershell
     .venv\Scripts\python.exe photo_curator.py -c person_a\config.toml
     ```

Selected photos are copied (never moved or deleted) into the output folder and prefixed chronologically with diagnostic tags, e.g. `2026-07_pic03_0.812_sim74_sharp86_lea_with_tom_sea_IMG_1234.jpg`:

| Tag | Meaning |
| :--- | :--- |
| `2026-07_pic03` | Month and rank within the month |
| `0.812` | Final score (base score + bonuses) |
| `simXX` | Face similarity of the reference face (× 100) |
| `sharpXX` | Face sharpness (× 100) |
| person / element names | Every recognised person and detected element |
| `group` | 2+ faces above the minimum face size, and no bonus person recognised |

The output folder also contains **`contact_sheet.html`**, a contact sheet of the selection (open it in any browser; thumbnails link to the full photos). It is grouped by month and shows, for each photo, the score components with their weights, the bonuses, the monthly pacing adjustment applied when it was picked, recognised people/elements and the selection reason.

![Contact sheet of a holiday selection: thumbnails grouped by month, score breakdown, bonuses (sea, mountains, a car penalty) and the reason for each pick](docs/screenshots/contact-sheet.png)

*The contact sheet for [`examples/holiday_landscapes.toml`](examples/holiday_landscapes.toml), with the sea or the mountains required and cars penalised (illustrations, not real photos). Thumbnails are embedded in the page, so it opens in any browser, including sandboxed ones (Flatpak, Snap).*

### Forcing or excluding photos

After looking at the contact sheet, you can overrule the selection in the `[album]` section of the profile (or in the **Album** section of the interface, one photo per line):

```toml
[album]
always_include = ["IMG_1234.jpg", "2024/06/PXL_20240612_*"]   # always in the album
never_include = ["2023/IMG_0001.jpg", "Screenshot_*"]          # never in the album
```

Each entry is a file name or a path relative to the `source` folder (as printed at the bottom of each card of the contact sheet), with optional `*` / `?` wildcards; case does not matter. Forced photos skip every filter (required people / elements, face exclusion), appear in the contact sheet as *Listed in always_include*, and count towards `target_photo_count`; the other picks avoid near-duplicates of them. An entry that matches no photo is reported in the log.

> ⚠️ The output folder is **wiped and recreated** on every run. To make that safe, Photo Curator drops a `.photo_curator_output` marker file in it and **refuses to empty any non-empty folder without that marker** (an output folder from an older version, containing only `YYYY-MM_picNN_…` files and possibly `planche.html`, is still accepted). It also refuses an output folder that contains the source folder, the config, a reference folder or the cache. The folder gets its own `.gitignore` so selections are never committed by accident.

---

## Graphical Interface (`interface.py`)

A minimal local interface to edit profiles and run the curation **without touching the TOML files by hand**. It only uses the Python standard library (no extra install, works offline) and opens in your web browser.

```bash
python interface.py                       # opens http://127.0.0.1:<port>/ in your browser
python interface.py --port 8765 --no-browser
```

* **Language:** the interface is available in English and French. Switch with the **EN / FR** buttons in the header; the choice is remembered in the browser, and the first visit follows the browser's language. Profiles, logs and the contact sheet are always in English.
* **Layout:** one setting per row in a single column, with a section menu on the left (tabs on narrow screens) that highlights where you are and shows whether face recognition / element detection are on. Sections you switch off collapse to a one-line note.
* **Profiles:** pick any `.toml` from the project folder, edit every parameter, then **Save** (highlighted when there are unsaved changes) or **Save as…** to create a new profile next to the current one.
* **Presets and sliders:** settings with recommended values offer a one-click choice (*Lenient / Balanced / Strict / Custom*); **Custom** reveals a slider for fine-tuning, and the exact value can always be typed in the box next to the label. The four score weights are shown together under a stacked bar, with a button that brings their sum back to 1.
* **People and elements:** each one is a single summary line (name, required/bonus, threshold); click it to edit, one at a time.
* **Folder browser:** every path field has a **📁 Browse…** button that opens a built-in file explorer (shortcuts to the profile folder, home, Pictures, mounted drives; breadcrumb; type a path with ✎; create a folder). Paths are written relative to the profile when inside its folder, absolute otherwise. Under each path, a status line says how many photos the folder holds, or whether the folder / cache will be created.
* **Run bar:** the bar at the bottom holds **▶ Run** (saves first if needed), a live progress bar during photo analysis (what is running right now: loading a model, aesthetic score, CLIP, faces 5/16; elapsed time, then the time left once the first photos are done), the **Log** (log drawer, opened automatically on failure) and a **⋯** menu to open the selection or the contact sheet, choose the Python interpreter and toggle the diagnostic. After a successful run, a **View the contact sheet** button appears.
* **Python interpreter:** the interface itself runs on any Python ≥ 3.11, but the curation needs the interpreter that has torch / CLIP / pyiqa installed. A local `.venv` is detected automatically; **Test** checks that the chosen interpreter has all dependencies.
* Files written by the interface carry short comments; the first save over a hand-written file (or a profile using `inherit_from`, or one written with the French key names of earlier versions) asks for confirmation, because detailed comments and inheritance are replaced by the full configuration. Use **Save as…** to keep the original untouched.
* The server listens on `127.0.0.1` only and every API call requires a random per-session token.

| | |
| :---: | :---: |
| ![Score section: stacked bar of the four weights, sliders and presets](docs/screenshots/interface-score.png) | ![Face recognition: presets and the list of people, one summary line each](docs/screenshots/interface-people.png) |
| **Score weights** — a stacked bar shows each criterion's share; presets or a slider for every bonus. | **People** — one line per person (required / bonus); click to edit. |
| ![Built-in folder browser with shortcuts and breadcrumb](docs/screenshots/interface-browser.png) | ![A run in progress: progress bar with remaining time and the log drawer](docs/screenshots/interface-run.png) |
| **Folder browser** — pick folders instead of typing paths. | **Run** — progress, remaining time and the full log. |
| ![The interface in French with the dark theme](docs/screenshots/interface-fr-dark.png) | |
| **Français** — EN / FR switch; follows the system's dark theme. | |

---

## Configuration (`config.toml`)

`config.toml` is the reference: every parameter is commented with its role and recommended lenient / balanced / strict values. Overview of the sections:

| Section | Purpose |
| :--- | :--- |
| `[paths]` | Source folder, output folder, cache file. |
| `[scan]` | Extensions, ignored folder names (`.venv`, `.git`…), ignored suffixes (`.PORTRAIT.ORIGINAL.jpg`). |
| `[album]` | Album size (`target_photo_count`), soft monthly guide & penalty, quiet-month bonus, max portrait ratio, `always_include` / `never_include`. |
| `[diversity]` | Event grouping window, minimum spacing between shots, CLIP duplicate threshold. |
| `[score]` | The 4 quality weights (`weight_aesthetic`, `weight_face_sharpness`, `weight_framing_eyes`, `weight_mood`), group & Portrait-mode bonuses. |
| `[score.mood]` | Positive / negative CLIP prompts that define the "mood" criterion. |
| `[face_recognition]` | On/off switch, recognition threshold, min face size, `required_mode`, list of people (`targets`). |
| `[element_detection]` | On/off switch, `required_mode`, list of elements/scenes. |
| `[models]` | Device (`auto` = CUDA/ROCm, then Apple MPS, then CPU), CLIP model, IQA metric, inference image sizes, batch size (`batch_size`) and loader threads (`loader_threads`). |
| `[face_analysis]` | Internal constants of the sharpness / pose / eyes analysis. |

### Key thresholds

| Parameter | Lenient | Balanced | Strict |
| :--- | :--- | :--- | :--- |
| `face_recognition.recognition_threshold` | `0.52` | `0.60` | `0.68` |
| `face_recognition.min_face_size` | `0.002` | `0.004` | `0.01` |
| `element_detection.targets[].threshold` | `0.22` | `0.25` | `0.28` |
| `diversity.clip_similarity_threshold` | `0.90` | `0.85` | `0.80` |
| `diversity.min_gap_minutes` | `2` | `10` | `30` |
| `album.month_overload_penalty` | `0.02` | `0.045` | `0.08` |

### Score formula

```
score = weight_aesthetic      × CLIP-IQA+
      + weight_face_sharpness × face sharpness
      + weight_framing_eyes   × (0.65 × pose/eyes + 0.35 × face size)
      + weight_mood           × CLIP mood
      + Σ bonus (recognised people, detected elements, group, Portrait mode)
```

With no usable face (recognition off, or no face on the photo), `weight_face_sharpness + weight_framing_eyes` is redistributed onto `weight_aesthetic` and `weight_mood` in proportion to their weights (0.45 / 0.15 → 0.75 / 0.25 with defaults). The monthly guide adjustment is applied on top of that during selection.

---

## Configuration Examples

### Ready-made profiles

The [`examples/`](examples/) folder holds complete profiles for common albums. Each inherits from `config.toml` and only states what changes, with comments explaining why:

| Profile | Scenario |
| :--- | :--- |
| [`yearly_family_album.toml`](examples/yearly_family_album.toml) | ~135 photos over a year, one child required, a sibling as a bonus |
| [`couple_album.toml`](examples/couple_album.toml) | Two people, **both** on every photo |
| [`holiday_landscapes.toml`](examples/holiday_landscapes.toml) | One trip, no faces, the sea or the mountains required |
| [`wedding_day.toml`](examples/wedding_day.toml) | A single day: short events, sharp faces and group shots favoured |
| [`best_of_small_book.toml`](examples/best_of_small_book.toml) | 40 photos, only the very best, very little repetition |
| [`architecture_no_people.toml`](examples/architecture_no_people.toml) | Photos **without** anyone in them, buildings favoured |
| [`pet_album.toml`](examples/pet_album.toml) | The dog as the subject (element detection instead of faces) |
| [`phone_camera_roll.toml`](examples/phone_camera_roll.toml) | A phone backup: screenshots and messaging images kept out, documents penalised |

They all share `photos/` and `scores_cache.json` at the project root, so the photos are analysed once and every profile can then be tried in seconds. See [`examples/README.md`](examples/README.md) for the layout and how to adapt them.

The snippets below show the main building blocks.

### 1. One child, mandatory (equivalent to the old `photo2.py`)

```toml
[face_recognition]
enabled = true
recognition_threshold = 0.60

[[face_recognition.targets]]
name = "lea"
reference_dir = "reference_faces"
required = true
bonus = 0.0
```

### 2. One child mandatory + sibling bonus (replaces the old automatic sibling detection)

```toml
[[face_recognition.targets]]
name = "lea"
reference_dir = "reference_faces"
required = true
bonus = 0.0

[[face_recognition.targets]]
name = "with_tom"
reference_dir = "../person_b/reference_faces"
required = false
bonus = 0.12
```

### 3. Couple album: both people must be present

```toml
[face_recognition]
enabled = true
required_mode = "all"

[[face_recognition.targets]]
name = "alice"
reference_dir = "refs/alice"
required = true
bonus = 0.0

[[face_recognition.targets]]
name = "bob"
reference_dir = "refs/bob"
required = true
bonus = 0.0
```

### 4. Holiday profile inheriting the default config: no faces, landscapes only

`config_holidays.toml`:

```toml
inherit_from = "config.toml"   # everything else comes from config.toml

[paths]
output = "holiday_selection"

[album]
target_photo_count = 60
monthly_guide = 999            # a single trip: disable monthly pacing

[diversity]
min_gap_minutes = 3

[score.mood]
positive_prompts = ["a breathtaking landscape photo", "a beautiful travel photo with great light"]
negative_prompts = ["a blurry or badly framed snapshot"]

[face_recognition]
enabled = false                # face weights are redistributed automatically

[element_detection]
enabled = true
required_mode = "any"

[[element_detection.targets]]
name = "sea"
description = ["a photo of the sea", "a photo of a beach with waves"]
threshold = 0.25
required = true
bonus = 0.05

[[element_detection.targets]]
name = "mountains"
description = "a photo of mountains landscape"
threshold = 0.25
required = true
bonus = 0.05

[[element_detection.targets]]
name = "car"
description = "a photo of a car"
threshold = 0.26
required = false
bonus = -0.05                  # negative bonus = soft penalty
```

> Lists such as `[[element_detection.targets]]` are **replaced as a whole** when redefined in an inheriting profile; tables are merged key by key.

---

## Cache & Compatibility

* `scores_cache.json` holds one entry per photo (`timestamp`, `month`, `date_source`, `orientation`, `score`, `clip_emb`, `face_details`, `is_portrait`), keyed by the photo's path relative to the cache file's folder, so two photos with the same name in different folders never mix, and profiles sharing a cache share their entries. Embeddings are stored as compact base64 float16 (`"f16:…"`), about 4 KB per photo instead of 26 KB.
* Caches written by earlier versions are reused with no GPU re-inference: entries keyed by bare file name are moved to their path key (a name shared by several photos cannot be attributed, so those photos are analysed again), the `mois` key is renamed to `month`, float lists are still read, and the file is rewritten in the compact format on the next save. Older versions of the script cannot read the new format.
* An unreadable cache is never silently thrown away: it is renamed `scores_cache.json.bak` and a new one is built.
* Changing weights, thresholds, bonuses, people, elements, prompts or album settings never requires recomputation.
* Parameters marked **`[CACHE]`** in `config.toml` (`clip_model`, `aesthetic_metric`, inference sizes, `[face_analysis]` sharpness/pose constants) only affect photos that are not cached yet. If you change the CLIP model or IQA metric, point `[paths] cache` to a new file.
* With face recognition disabled, `face_details` is simply not computed for new photos; it will be computed the next time a profile enables face recognition.
* Entries now also store `orientation` (the EXIF orientation tag). When an older cache is first used, each photo's header is re-read (fast, no GPU): its capture date is refreshed (EXIF, then file name) (older versions read the file's *modification* date by mistake), and photos stored rotated (typical of phones) have their scores, embeddings and faces **recomputed once**, because older versions analysed them sideways. Upright photos keep their cached values.
* **Profiles from earlier versions** used French section and key names (`[chemins]`, `cible_photos_total`, `heriter_de`, `"au_moins_un"`…). They still load: the names are translated on read and a notice is printed. Saving such a profile from the interface rewrites it with the English names. The default folder names also changed (`reference_faces/` instead of `reference_visage/`, `album_selection/` instead of `selection_v2_album/`), but a profile that names its folders explicitly keeps them.
* Stopping a run with Ctrl+C, or with the interface's **Stop** button, saves the cache first; the next run resumes where it stopped.

---

## Development

The test suite needs no GPU and no model weights (inference is replaced by a fake engine):

```bash
.venv/bin/pip install pytest
.venv/bin/python -m pytest
```

It covers config loading and inheritance, output-folder protection, EXIF orientation/date handling and old-cache upgrade, batched cache completion (including isolating a failing photo), scoring, selection, export and the contact sheet, the interface's TOML round-trip, the translation of profiles from earlier versions, and the completeness of the English and French interface texts. Dependency versions are pinned in `requirements.txt` / `requirements-nodeps.txt`; when bumping them, re-run the tests and one real curation.
