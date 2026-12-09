# Technical Reference: Software, Libraries & AI Models

This document is for readers who want to know exactly what `install.sh` / `install.ps1` put on the machine, which AI models Photo Curator runs, and what each one is used for. For installation and usage, see [README.md](README.md).

Everything runs **locally**. Internet access is needed only during installation, to download packages and model weights. After that, the tool works offline.

---

## 1. Base software

| Software | Required version | Why it is needed | Link |
|---|---|---|---|
| **Python** | ≥ 3.11 | Runtime for every script. 3.11 is the minimum because `tomllib`, used to read `config.toml`, is part of the standard library from that version. | [python/cpython](https://github.com/python/cpython) |
| **venv / ensurepip** | bundled with Python | Creates an isolated environment in `./.venv` so nothing is installed system-wide. On Debian/Ubuntu it ships separately as `pythonX.Y-venv`. | [docs.python.org/3/library/venv](https://docs.python.org/3/library/venv.html) |
| **pip** | latest (upgraded by the script) | Installs all Python packages into the venv. | [pypa/pip](https://github.com/pypa/pip) |
| **Git** | any | Only needed to install OpenAI's `clip` package, which is not on PyPI and is installed straight from GitHub. | [git/git](https://github.com/git/git) |
| **System package manager** | `apt`, `dnf`, `pacman`, `zypper`, `brew`, `winget` | Proposes to install Python or Git if they are missing. It always asks first unless you pass `-y` / `-Oui`. | n/a |

### Install-time behaviour (Linux/macOS)

- **Temporary files:** pip's temporary files and download cache go to `./.tmp-install/` (or the folder given with `--tmp`), never to `/tmp`. On some systems, such as SteamOS, `/tmp` is a small RAM-backed tmpfs, and unpacking the PyTorch wheels there fails with `Errno 28`. The folder is deleted when the script exits.
- **GPU detection:**
  - `nvidia-smi` present → NVIDIA build. The CUDA wheel index is chosen from the driver's supported CUDA version: `cu124`, `cu126`, `cu128` or `cu130`.
  - `/dev/kfd` or `rocminfo` present → AMD ROCm build (`rocm6.4`).
  - Otherwise → CPU build.
  - macOS → standard PyPI wheels, which include Apple MPS support.

---

## 2. Python libraries

### 2.1 Directly installed

| Package | Role in Photo Curator | Link |
|---|---|---|
| **torch** (PyTorch) | Deep-learning runtime that every model below runs on, on CUDA, ROCm, MPS or CPU. Installed from `download.pytorch.org` with the right GPU variant. | [pytorch/pytorch](https://github.com/pytorch/pytorch) |
| **torchvision** | Image-to-tensor conversion (`to_tensor`) and image transforms used by CLIP and facenet-pytorch. Installed from the same index as torch so the versions match. | [pytorch/vision](https://github.com/pytorch/vision) |
| **Pillow** | Opening photos, RGB conversion, downscaling before inference (768 px for aesthetics, 1024 px for face detection), and cropping full-resolution faces. | [python-pillow/Pillow](https://github.com/python-pillow/Pillow) |
| **NumPy** | Embedding maths: cosine similarity, averaging reference portraits into a person "signature", the mood vector, and Laplacian sharpness. | [numpy/numpy](https://github.com/numpy/numpy) |
| **clip** (OpenAI) | Loads the CLIP model and its tokenizer. Installed from `git+https://github.com/openai/CLIP.git`. | [openai/CLIP](https://github.com/openai/CLIP) |
| **pyiqa** (IQA-PyTorch) | Image Quality Assessment toolbox. Provides the `clipiqa+` aesthetic metric. | [chaofengc/IQA-PyTorch](https://github.com/chaofengc/IQA-PyTorch) |
| **facenet-pytorch** | Face detection (MTCNN) and face embeddings (Inception-ResNet-v1). Installed with `--no-deps` (from `requirements-nodeps.txt`) so it cannot downgrade torch or NumPy. Its few dependencies (torch, torchvision, Pillow, NumPy, requests, tqdm) are already present. | [timesler/facenet-pytorch](https://github.com/timesler/facenet-pytorch) |
| **tqdm** | Progress bar of the first analysis pass, when run in a terminal (otherwise a plain progress line is printed every few seconds). | [tqdm/tqdm](https://github.com/tqdm/tqdm) |

Versions are pinned in `requirements.txt` (and `requirements-nodeps.txt` for facenet-pytorch); `clip` is pinned to a fixed commit of the GitHub repository. `torch` / `torchvision` are deliberately not pinned: the right build depends on the GPU wheel index (CUDA / ROCm / CPU), and each index carries different versions. Transitive dependencies (notably pyiqa's) are resolved by pip.

### 2.2 Pulled in as dependencies

These are installed automatically. They are not called directly by Photo Curator. The exact list depends on the package versions pip resolves.

- **From `clip`:** `ftfy` (text clean-up), `regex` (BPE tokenizer), `tqdm`, `packaging`.
- **From `pyiqa`:** a fairly large stack, including `opencv-python`, `scipy`, `scikit-image`, `timm`, `transformers`, `huggingface_hub`, `einops`, `pandas`, `PyYAML`, `requests` and others. These are only needed by some of its metrics, but pyiqa installs them all.

To see exactly what is installed and why:

```bash
.venv/bin/python -m pip list
.venv/bin/python -m pip install pipdeptree && .venv/bin/pipdeptree
```

### 2.3 Standard library only

- **`interface.py`:** the graphical interface is a small local web server built only on the standard library (`http.server`, `threading`, `subprocess`, `webbrowser`). It adds no extra dependency, and the page is the static `interface.html`. Its texts live in `locales/en.json` and `locales/fr.json` (English / French switch).
- **`toml_common.py`:** profile loading (`inherit_from` inheritance, translation of the French key names used by earlier versions, merging, path resolution) shared by `photo_curator.py` and `interface.py`. Standard library only, so the interface can run on a Python without NumPy / Pillow.
- **`concurrent.futures`:** a thread pool decodes the next batch of photos while the current batch is being analysed.
- **`tomllib`:** reads the configuration. `tomli` is only a fallback for Python < 3.11, which the install scripts do not allow.

---

## 3. AI models

Photo Curator uses **four pretrained models**. It does no training and no fine-tuning, and nothing is sent to a remote API.

| # | Model | Used for | Code / library | Original project | Weights |
|---|---|---|---|---|---|
| 1 | **CLIP ViT-B/32** (OpenAI) | Image embeddings for scene/element detection, the mood score and near-duplicate detection | [openai/CLIP](https://github.com/openai/CLIP) | Radford et al., 2021, *Learning Transferable Visual Models From Natural Language Supervision* | Downloaded by `clip.load()` from OpenAI's CDN. Also on Hugging Face as [openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32). |
| 2 | **CLIP-IQA+** | Global aesthetic / technical quality score | [chaofengc/IQA-PyTorch](https://github.com/chaofengc/IQA-PyTorch) (`pyiqa`) | [IceClear/CLIP-IQA](https://github.com/IceClear/CLIP-IQA): Wang, Chan & Loy, AAAI 2023, *Exploring CLIP for Assessing the Look and Feel of Images* | Learned-prompt weights downloaded by pyiqa from its release assets (mirror: [chaofengc/IQA-PyTorch-Weights](https://huggingface.co/chaofengc/IQA-PyTorch-Weights)), plus the OpenAI CLIP backbone it is built on |
| 3 | **MTCNN** | Face detection, bounding boxes and 5 facial landmarks | [timesler/facenet-pytorch](https://github.com/timesler/facenet-pytorch) | [kpzhang93/MTCNN_face_detection_alignment](https://github.com/kpzhang93/MTCNN_face_detection_alignment): Zhang et al., 2016 | Bundled inside the facenet-pytorch package; no download |
| 4 | **Inception-ResNet-v1 (FaceNet), trained on VGGFace2** | Face embeddings for recognising the people listed in `config.toml` | [timesler/facenet-pytorch](https://github.com/timesler/facenet-pytorch) | [davidsandberg/facenet](https://github.com/davidsandberg/facenet) (TensorFlow weights ported to PyTorch); Schroff et al., 2015, *FaceNet* | `20180402-114759-vggface2.pt`, downloaded from the facenet-pytorch GitHub releases |

### 3.1 How each model is used

#### Image pipeline (first pass)
- Each photo is **decoded once** (Pillow), **rotated according to its EXIF orientation tag** (`ImageOps.exif_transpose`), converted to RGB, then handed to every model that still needs it. Decoding runs in `loader_threads` background threads, one batch ahead.
- CLIP and CLIP-IQA+ run on **batches** of up to `batch_size` photos (CLIP-IQA+ batches photos whose downscaled size is identical, which is the common case for photos from the same camera). If a batch fails, it is retried photo by photo so a single bad file cannot block the others.
- The date comes from EXIF `DateTimeOriginal` (Exif sub-IFD), then `DateTime`, then a date written in the file name (`20240512_153012`, `2024-05-12-15-30-12`, `20240512` alone: the file's time is used if it is the same day, otherwise noon), then the file modification time. The source is stored in the cache as `date_source` (`exif`, `name`, `file`).
- `device = "auto"` picks CUDA (NVIDIA, or AMD through ROCm), then Apple MPS, then CPU.
- On AMD GPUs the script sets `MIOPEN_FIND_MODE=FAST` (unless it is already set in the environment). Without it, MIOpen tunes its kernels for every new image size / batch size pair it meets, which made first runs on photos of mixed sizes up to ~25x slower for the aesthetic score.

#### CLIP ViT-B/32 (setting `[models] clip_model`)
- Each photo is encoded **once** into a 512-dimension normalised embedding, which is stored as `clip_emb` in `scores_cache.json`.
- **Mood score:** the mood vector is the mean of the positive prompts minus the mean of the negative prompts (`[score.mood]`), compared to each photo embedding by cosine similarity.
- **Elements / scenes:** each text description, such as "the sea" or "a mountain", is encoded and compared to the cached image embeddings. The result is used as a filter or as a bonus. Because only the text side is encoded, this needs no new pass over the images.
- **Diversity:** two photos whose embeddings have a cosine similarity above `clip_similarity_threshold` (default 0.85) are treated as near-duplicates.
- Changing this model makes cached embeddings incompatible. Use a new cache file if you do.

#### CLIP-IQA+ (setting `[models] aesthetic_metric`)
- No-reference image quality assessment. It compares the image to learned "good photo" / "bad photo" prompts in CLIP space.
- It runs on the photo downscaled to `max_dim_eval` (768 px). The result is stored as `score` in the cache.
- It is the main contributor to the final score (`weight_aesthetic`).
- Any other pyiqa metric name can be set here; see the [pyiqa model list](https://github.com/chaofengc/IQA-PyTorch/blob/main/docs/ModelCard.md). Changing it requires a new cache.

#### MTCNN
- It always runs on **CPU** (`device="cpu"`) on the photo downscaled to `max_dim_face_detection` (1024 px). Detection runs once per photo: faces are cropped from the detected boxes (`MTCNN.extract`) instead of running detection a second time.
- It returns face boxes, which are used to ignore tiny background faces and to crop faces for the **full-resolution Laplacian sharpness** check.
- It also returns 5 landmarks (eyes, nose, mouth corners), which feed the **frontality and open-eyes** heuristic.

#### Inception-ResNet-v1 / VGGFace2
- It turns each detected face into a normalised 512-dimension embedding, stored in the cache.
- A person's **signature** is the mean embedding of the largest face in each of their 1 to 3 reference portraits (`reference_dir`).
- A face counts as that person when its cosine similarity to the signature exceeds the configured threshold.

### 3.2 Non-AI image analysis

These are implemented directly in `photo_curator.py` with NumPy and Pillow, with no model involved:

- Laplacian-variance sharpness on face crops.
- Pose / eye-openness scoring from MTCNN landmarks.
- Event grouping by timestamp, monthly pacing, and the landscape/portrait balance.

---

## 4. Where things are stored on disk

| What | Default location |
|---|---|
| Virtual environment (all packages) | `./.venv/` |
| Temporary install files (deleted when the script exits) | `./.tmp-install/` |
| CLIP weights | `~/.cache/clip/` |
| pyiqa / CLIP-IQA+ weights | `~/.cache/torch/hub/pyiqa/` (follows `TORCH_HOME`) |
| FaceNet VGGFace2 weights | `~/.cache/torch/checkpoints/` (follows `TORCH_HOME`) |
| MTCNN weights | inside the installed `facenet_pytorch` package |
| Inference results | `scores_cache.json` (path set in `[paths] cache`) |
| Selection and contact sheet | the output folder (`[paths] output`), with `contact_sheet.html`, the `.photo_curator_output` marker and a `.gitignore` |

The models together take a few hundred MB. The PyTorch GPU build is by far the largest item, at several GB once unpacked.

---

## 5. Licensing notes

Check each upstream project before any **commercial** use:

- **CLIP** and **facenet-pytorch** code is MIT-licensed. **PyTorch** is BSD-style.
- The **VGGFace2** dataset that the face-recognition weights were trained on was released for non-commercial research use.
- **pyiqa / IQA-PyTorch** and the individual IQA metric weights have their own licences; see their repositories.
