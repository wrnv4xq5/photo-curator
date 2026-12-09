#!/usr/bin/env python3
"""Photo Curator - automatic, 100 % local photo selection for an album.

All settings live in a TOML profile:

    python photo_curator.py --config config.toml
    python photo_curator.py -c holiday.toml --diagnostic

The cache (`scores_cache.json`) keeps every GPU computation. Its entries hold
`timestamp`, `month`, `score`, `clip_emb`, `face_details`, `is_portrait` and
`orientation`. Caches written by earlier versions (French `mois` key, no
`orientation`) are upgraded on the fly: photos rotated by an EXIF orientation
tag that were analysed before automatic straightening are recomputed once.
"""

from __future__ import annotations

import argparse
import base64
import fnmatch
import html
import io
import json
import math
import os
import re
import shutil
import signal
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

import numpy as np
from PIL import Image, ImageOps

from toml_common import OUTPUT_MARKER, ConfigError, read_toml, resolve_path

# Heavy libraries (torch, clip, pyiqa, facenet_pytorch) are imported on demand
# so that only what is actually needed gets loaded.

# AMD GPUs (ROCm): by default MIOpen tunes its kernels the first time it meets a
# new image size / batch size pair, which costs seconds each time. Photos come in
# many sizes, so a first run spent most of its time tuning (~2 s per photo for
# the aesthetic score instead of ~0.1 s). FAST mode skips the tuning, at the same
# speed in our measurements. Set before torch is imported; ignored off ROCm; an
# explicit MIOPEN_FIND_MODE in the environment wins.
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

REQUIRED_MODES = {"any", "all"}
# Mood reference used when no negative prompt is given.
NEUTRAL_PROMPTS = ["a photo", "a picture"]

# Exported file names: "YYYY-MM_picNN_...". Used to recognise an output folder
# created by an earlier version (without the marker file).
EXPORT_PATTERN = re.compile(r"^\d{4}-\d{2}_pic\d{2,}_")
SHEET_NAME = "contact_sheet.html"
LEGACY_SHEET_NAME = "planche.html"


# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================

class Table:
    """Typed access to a TOML table, with explicit error messages."""

    def __init__(self, data: dict, name: str):
        self._d = data
        self.name = name

    def _get(self, key: str, types: tuple[type, ...], default: Any = ...):
        if key not in self._d:
            if default is ...:
                raise ConfigError(f"Missing setting: [{self.name}] {key}")
            return default
        val = self._d[key]
        if isinstance(val, bool) and bool not in types:
            raise ConfigError(f"[{self.name}] {key}: invalid type ({val!r})")
        if not isinstance(val, types):
            expected = "/".join(t.__name__ for t in types)
            raise ConfigError(f"[{self.name}] {key}: {expected} expected, got {val!r}")
        return val

    def float(self, key, default=...) -> float:
        return float(self._get(key, (int, float), default))

    def int(self, key, default=...) -> int:
        return self._get(key, (int,), default)

    def bool(self, key, default=...) -> bool:
        return self._get(key, (bool,), default)

    def str(self, key, default=...) -> str:
        return self._get(key, (str,), default)

    def str_list(self, key, default=...) -> list[str]:
        val = self._get(key, (list, str), default)
        val = [val] if isinstance(val, str) else val
        if not all(isinstance(v, str) for v in val):
            raise ConfigError(f"[{self.name}] {key}: list of strings expected")
        return list(val)

    def mode(self, key) -> str:
        val = self.str(key, "any")
        if val not in REQUIRED_MODES:
            raise ConfigError(f"[{self.name}] {key}: 'any' or 'all' expected, got {val!r}")
        return val

    def sub(self, key: str) -> "Table":
        val = self._d.get(key, None)
        full = f"{self.name}.{key}" if self.name else key
        if val is None:
            raise ConfigError(f"Missing section: [{full}]")
        if not isinstance(val, dict):
            raise ConfigError(f"[{key}] must be a table")
        return Table(val, full)

    def tables(self, key: str) -> list["Table"]:
        val = self._d.get(key, [])
        if not isinstance(val, list) or not all(isinstance(v, dict) for v in val):
            raise ConfigError(f"[[{self.name}.{key}]] must be a list of tables")
        return [Table(v, f"{self.name}.{key}[{i}]") for i, v in enumerate(val)]


@dataclass
class PersonTarget:
    name: str
    reference_dir: Path
    required: bool
    bonus: float
    threshold: float
    signature: np.ndarray | None = None


@dataclass
class ElementTarget:
    name: str
    descriptions: list[str]
    threshold: float
    required: bool
    bonus: float
    vector: np.ndarray | None = None


@dataclass
class Config:
    file: Path
    # paths
    source: Path
    output: Path
    cache: Path
    # scan
    extensions: set[str]
    ignored_dirs: set[str]
    ignored_suffixes: list[str]
    # album
    target_photo_count: int
    monthly_guide: int
    month_overload_penalty: float
    sparse_month_bonus: float
    sparse_month_threshold: int
    max_portrait_ratio: float
    # diversity
    event_gap_hours: float
    min_gap_minutes: float
    clip_similarity_threshold: float
    # score
    weight_aesthetic: float
    weight_face_sharpness: float
    weight_framing_eyes: float
    weight_mood: float
    group_bonus: float
    portrait_mode_bonus: float
    portrait_mode_marker: str
    positive_prompts: list[str]
    negative_prompts: list[str]
    mood_offset: float
    mood_amplitude: float
    # faces
    faces_enabled: bool
    recognition_threshold: float
    min_face_size: float
    faces_required_mode: str
    people: list[PersonTarget]
    exclude_faces: bool
    # elements
    elements_enabled: bool
    elements_required_mode: str
    elements: list[ElementTarget]
    # models
    device: str
    clip_model: str
    aesthetic_metric: str
    max_dim_aesthetic: int
    max_dim_face_detection: int
    cache_save_every: int
    batch_size: int = 16
    loader_threads: int = 4
    # face analysis
    analysis: dict[str, float] = field(default_factory=dict)
    # album: photos forced in / kept out (file names, paths relative to the source, or patterns)
    always_include: list[str] = field(default_factory=list)
    never_include: list[str] = field(default_factory=list)


FACE_ANALYSIS_KEYS = {
    "sharpness_crop_size": int, "laplacian_variance_ref": float, "min_crop_px": int,
    "frontality_factor": float, "eye_std_ref": float, "eye_patch_radius": float,
    "weight_frontality": float, "weight_eyes_open": float,
    "weight_pose_framing": float, "weight_size_framing": float, "reference_size": float,
}


def load_config(path: Path) -> Config:
    root = Table(read_toml(path), "")
    base = Path(path).resolve().parent

    def abs_path(p: str) -> Path:
        return resolve_path(base, p)

    pa = root.sub("paths")
    sc = root.sub("scan")
    al = root.sub("album")
    di = root.sub("diversity")
    so = root.sub("score")
    mo_ = so.sub("mood")
    fr = root.sub("face_recognition")
    ed = root.sub("element_detection")
    md = root.sub("models")
    fa = root.sub("face_analysis")

    recognition_threshold = fr.float("recognition_threshold")
    people = []
    for t in fr.tables("targets"):
        people.append(PersonTarget(
            name=t.str("name"),
            reference_dir=abs_path(t.str("reference_dir")),
            required=t.bool("required", False),
            bonus=t.float("bonus", 0.0),
            threshold=t.float("threshold", recognition_threshold),
        ))

    elements = []
    for t in ed.tables("targets"):
        descriptions = t.str_list("description")
        if not descriptions:
            raise ConfigError(f"[{t.name}] empty description")
        elements.append(ElementTarget(
            name=t.str("name"),
            descriptions=descriptions,
            threshold=t.float("threshold"),
            required=t.bool("required", False),
            bonus=t.float("bonus", 0.0),
        ))

    names = [p.name for p in people] + [e.name for e in elements]
    duplicates = {n for n in names if names.count(n) > 1}
    if duplicates:
        raise ConfigError(f"Duplicate target names: {', '.join(sorted(duplicates))}")

    analysis = {}
    for key, typ in FACE_ANALYSIS_KEYS.items():
        analysis[key] = fa.int(key) if typ is int else fa.float(key)

    cfg = Config(
        file=Path(path).resolve(),
        source=abs_path(pa.str("source")),
        output=abs_path(pa.str("output")),
        cache=abs_path(pa.str("cache")),
        extensions={e.lower() if e.startswith(".") else f".{e.lower()}" for e in sc.str_list("extensions")},
        ignored_dirs=set(sc.str_list("ignored_dirs", [])),
        ignored_suffixes=sc.str_list("ignored_suffixes", []),
        target_photo_count=al.int("target_photo_count"),
        monthly_guide=al.int("monthly_guide"),
        month_overload_penalty=al.float("month_overload_penalty"),
        sparse_month_bonus=al.float("sparse_month_bonus"),
        sparse_month_threshold=al.int("sparse_month_threshold"),
        max_portrait_ratio=al.float("max_portrait_ratio"),
        event_gap_hours=di.float("event_gap_hours"),
        min_gap_minutes=di.float("min_gap_minutes"),
        clip_similarity_threshold=di.float("clip_similarity_threshold"),
        weight_aesthetic=so.float("weight_aesthetic"),
        weight_face_sharpness=so.float("weight_face_sharpness"),
        weight_framing_eyes=so.float("weight_framing_eyes"),
        weight_mood=so.float("weight_mood"),
        group_bonus=so.float("group_bonus"),
        portrait_mode_bonus=so.float("portrait_mode_bonus"),
        portrait_mode_marker=so.str("portrait_mode_marker"),
        positive_prompts=mo_.str_list("positive_prompts"),
        negative_prompts=mo_.str_list("negative_prompts", []),
        mood_offset=mo_.float("offset"),
        mood_amplitude=mo_.float("amplitude"),
        faces_enabled=fr.bool("enabled"),
        recognition_threshold=recognition_threshold,
        min_face_size=fr.float("min_face_size"),
        faces_required_mode=fr.mode("required_mode"),
        exclude_faces=fr.bool("exclude_faces", False),
        people=people,
        elements_enabled=ed.bool("enabled"),
        elements_required_mode=ed.mode("required_mode"),
        elements=elements,
        device=md.str("device"),
        clip_model=md.str("clip_model"),
        aesthetic_metric=md.str("aesthetic_metric"),
        max_dim_aesthetic=md.int("max_dim_aesthetic"),
        max_dim_face_detection=md.int("max_dim_face_detection"),
        cache_save_every=max(1, md.int("cache_save_every")),
        batch_size=max(1, md.int("batch_size", 16)),
        loader_threads=max(1, md.int("loader_threads", 4)),
        analysis=analysis,
        always_include=al.str_list("always_include", []),
        never_include=al.str_list("never_include", []),
    )
    validate_config(cfg)
    return cfg


def _is_within(path: Path, folder: Path) -> bool:
    """True if `path` is `folder` or lies inside it."""
    return path == folder or folder in path.parents


def validate_config(cfg: Config):
    if cfg.target_photo_count <= 0:
        raise ConfigError("[album] target_photo_count must be > 0")
    if not 0.0 <= cfg.max_portrait_ratio <= 1.0:
        raise ConfigError("[album] max_portrait_ratio must be between 0 and 1")
    if cfg.mood_amplitude <= 0:
        raise ConfigError("[score.mood] amplitude must be > 0")
    if not cfg.positive_prompts:
        raise ConfigError("[score.mood] positive_prompts cannot be empty")
    if not cfg.source.is_dir():
        raise ConfigError(f"[paths] source not found: {cfg.source}")
    # The output folder is deleted on every run: safety checks.
    if _is_within(cfg.source, cfg.output) or _is_within(cfg.file, cfg.output):
        raise ConfigError(f"[paths] output ({cfg.output}) must not contain the source or the configuration")
    if _is_within(cfg.cache, cfg.output):
        raise ConfigError(f"[paths] the cache ({cfg.cache}) must not be inside the output folder")
    for p in cfg.people:
        if _is_within(p.reference_dir, cfg.output):
            raise ConfigError(f"[paths] output must not contain the reference_dir of '{p.name}'")
    check_output_dir(cfg.output)

    both = set(cfg.always_include) & set(cfg.never_include)
    if both:
        raise ConfigError(f"[album] listed in both always_include and never_include: {', '.join(sorted(both))}")

    if cfg.faces_enabled and cfg.exclude_faces:
        required = [p.name for p in cfg.people if p.required]
        if required:
            raise ConfigError("[face_recognition] exclude_faces cannot be combined with required people "
                              f"({', '.join(required)})")

    total = cfg.weight_aesthetic + cfg.weight_face_sharpness + cfg.weight_framing_eyes + cfg.weight_mood
    if abs(total - 1.0) > 0.05:
        print(f"Warning: the [score] weights add up to {total:.2f} (≈1.0 recommended).")


def check_output_dir(output: Path):
    """Refuse to empty a folder that Photo Curator did not create.

    Accepted: a missing or empty folder, a folder holding the marker file, and
    (compatibility) a folder that only holds files exported by an earlier
    version (`YYYY-MM_picNN_...` and its contact sheet).
    """
    if not output.exists():
        return
    if not output.is_dir():
        raise ConfigError(f"[paths] output ({output}) exists and is not a folder")
    if (output / OUTPUT_MARKER).is_file():
        return
    content = list(output.iterdir())
    if all(f.is_file() and (EXPORT_PATTERN.match(f.name) or f.name in (SHEET_NAME, LEGACY_SHEET_NAME))
           for f in content):
        return
    raise ConfigError(
        f"[paths] output ({output}) exists, is not empty and was not created by Photo Curator "
        f"({OUTPUT_MARKER} file missing). This folder would be emptied: pick another one "
        f"or empty it yourself.")


# ==============================================================================
# 2. CACHE
# ==============================================================================

# Embeddings are stored as base64 float16 ("f16:..."): ~6x smaller than a JSON
# list of floats, with a precision (~1e-4) well below what the scores need.
F16_PREFIX = "f16:"


def _encode_vector(v) -> str:
    return F16_PREFIX + base64.b64encode(np.asarray(v, dtype="<f2").tobytes()).decode("ascii")


def _decode_vector(v):
    if isinstance(v, str) and v.startswith(F16_PREFIX):
        return np.frombuffer(base64.b64decode(v[len(F16_PREFIX):]), dtype="<f2").astype(np.float32).tolist()
    return v  # plain list (caches from earlier versions)


def _map_vectors(entry: dict, fn) -> dict:
    out = dict(entry)
    if "clip_emb" in out:
        out["clip_emb"] = fn(out["clip_emb"])
    if isinstance(out.get("face_details"), list):
        out["face_details"] = [dict(f, emb=fn(f["emb"])) if "emb" in f else f for f in out["face_details"]]
    return out


def load_cache(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("not a JSON object")
    except Exception as e:
        backup = path.with_suffix(path.suffix + ".bak")
        path.replace(backup)
        print(f"Warning: unreadable cache ({e}). It was kept as {backup.name} and a new one will be built.")
        return {}
    cache = {}
    for key, entry in raw.items():
        if not isinstance(entry, dict):
            continue
        if "mois" in entry:  # caches from earlier versions
            entry.setdefault("month", entry["mois"])
            del entry["mois"]
        cache[key] = _map_vectors(entry, _decode_vector)
    return cache


def save_cache(path: Path, cache: dict):
    data = {k: _map_vectors(e, _encode_vector) for k, e in cache.items()}
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)


def cache_key(path: Path, cfg: Config) -> str:
    """Cache key of a photo: its path relative to the cache file's folder.

    Profiles sharing a cache see the same key for the same photo, and two
    photos with the same name in different folders get their own entries.
    """
    try:
        return Path(os.path.relpath(path, cfg.cache.parent)).as_posix()
    except ValueError:  # Windows: another drive
        return path.as_posix()


def migrate_cache_keys(cache: dict, images: list[Path], cfg: Config) -> int:
    """Move entries keyed by bare file name (earlier versions) to their path key.

    A name shared by several photos cannot be attributed: that entry is
    dropped and the photos are analysed again. Returns the number of moved entries.
    """
    by_name: dict[str, list[Path]] = defaultdict(list)
    for img in images:
        by_name[img.name].append(img)
    moved = 0
    for name, paths in by_name.items():
        if name not in cache or "/" in name:
            continue
        keys = [cache_key(p, cfg) for p in paths]
        if name in keys:  # the photo sits right next to the cache: the key is already right
            continue
        entry = cache.pop(name)
        if len(paths) == 1 and keys[0] not in cache:
            cache[keys[0]] = entry
            moved += 1
    return moved


# ==============================================================================
# 3. IMAGE READING AND PROGRESS
# ==============================================================================

TAG_ORIENTATION = 0x0112
TAG_DATE = 306                 # DateTime (IFD0): modification date
TAG_DATE_ORIGINAL = 36867      # DateTimeOriginal (Exif sub-IFD): capture date
IFD_EXIF = 0x8769
ROTATED_ORIENTATIONS = {5, 6, 7, 8}   # width and height swapped
# Values computed on pixels: wrong if the image was not straightened.
ORIENTATION_DEPENDENT_KEYS = ("score", "clip_emb", "face_details", "is_portrait")


def open_image(img_path: Path) -> Image.Image:
    """Fully decoded RGB image, straightened according to its EXIF orientation."""
    with Image.open(img_path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


# Dates written in file names by phones and apps: PXL_20240512_153012345.jpg,
# IMG_20240512_153012.jpg, Screenshot_2024-05-12-15-30-12.png, IMG-20240512-WA0001.jpg…
_NAME_DATETIME = re.compile(r"(?<!\d)((?:19|20)\d{2})[-_.]?(\d{2})[-_.]?(\d{2})[-_ T.]?(\d{2})[-_.:]?(\d{2})[-_.:]?(\d{2})")
_NAME_DATE = re.compile(r"(?<!\d)((?:19|20)\d{2})[-_.]?(\d{2})[-_.]?(\d{2})(?!\d)")


def date_from_name(name: str) -> tuple[datetime, bool] | None:
    """(date, has_time) found in a file name, or None."""
    for regex, has_time in ((_NAME_DATETIME, True), (_NAME_DATE, False)):
        for m in regex.finditer(name):
            try:
                dt = datetime(*map(int, m.groups()))
            except ValueError:
                continue
            if dt.year <= datetime.now().year + 1:
                return dt, has_time
    return None


def read_metadata(img_path: Path) -> tuple[datetime, int, bool, str]:
    """(capture date, EXIF orientation, is_portrait, date source) without decoding pixels.

    Date source: "exif", then "name" (date written in the file name), then
    "file" (modification date: unreliable once photos have been copied).
    """
    dt, orientation, source = None, 1, "exif"
    with Image.open(img_path) as img:
        w, h = img.size
        try:
            exif = img.getexif()
            orientation = int(exif.get(TAG_ORIENTATION, 1) or 1)
            date_str = exif.get_ifd(IFD_EXIF).get(TAG_DATE_ORIGINAL) or exif.get(TAG_DATE)
            if date_str:
                dt = datetime.strptime(str(date_str).strip("\x00 ")[:19], "%Y:%m:%d %H:%M:%S")
        except Exception:
            pass
    if orientation in ROTATED_ORIENTATIONS:
        w, h = h, w
    if dt is None:
        mtime = datetime.fromtimestamp(img_path.stat().st_mtime)
        found = date_from_name(img_path.stem)
        if found is None:
            dt, source = mtime, "file"
        else:
            dt, has_time = found
            source = "name"
            if not has_time:  # date only: keep the file's time if it is the same day, else noon
                dt = mtime if mtime.date() == dt.date() else dt.replace(hour=12)
    return dt, orientation, h > w, source


def _duration(s: float) -> str:
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}" if s >= 3600 else f"{s // 60}min{s % 60:02d}"


class Progress:
    """tqdm bar in a terminal; "[n/total] ... left" lines otherwise (interface log).

    A background heartbeat keeps the display alive between photos (model
    loading, long batches): the bar's elapsed time keeps running, and without a
    terminal a line is printed every `interval_s` seconds with the current
    activity ("loading models", "faces 5/16"…).
    """

    def __init__(self, total: int, title: str, interval_s: float = 2.0, heartbeat_s: float = 0.5,
                 chunk: int = 1):
        self.total, self.n, self.title = total, 0, title
        self.start = self.last = self.last_advance = time.monotonic()
        self.work_start: float | None = None  # first photo analysed: the ETA ignores model loading
        self.chunk = max(1, chunk)            # photos that may finish together (a batch)
        self.interval = interval_s
        self.activity = ""
        self._lock = threading.RLock()
        self._bar = None
        if sys.stdout.isatty():
            try:
                from tqdm import tqdm
                self._bar = tqdm(total=total, desc=title, unit="photo", dynamic_ncols=True)
            except ImportError:
                pass
        if self._bar is None:
            print(f"{title}: {total} photo(s) to process", flush=True)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._beat, args=(heartbeat_s,), daemon=True, name="progress")
        self._thread.start()

    def _beat(self, every: float):
        while not self._stop.wait(every):
            with self._lock:
                if self._bar is not None:
                    self._bar.refresh()
                elif time.monotonic() - self.last >= self.interval:
                    self._line()

    def _line(self):
        now = self.last = time.monotonic()
        parts = [f"[{self.n}/{self.total}] {100 * self.n / max(1, self.total):3.0f} %",
                 f"elapsed {_duration(now - self.start)}"]
        left = self.time_left(now)
        if left is not None and self.n < self.total:
            parts.append(f"~{_duration(left)} left")
        if self.activity and self.n < self.total:
            parts.append(self.activity)
        print(" | ".join(parts), flush=True)

    def time_left(self, now: float) -> float | None:
        """Seconds left, from the pace of the photos already finished.

        Between two finished photos the estimate counts down instead of growing
        (the work in progress is not "lost" time), but never below what the
        photos after the current batch will take.
        """
        if not self.n or self.work_start is None:
            return None
        per_photo = max(0.0, self.last_advance - self.work_start) / self.n
        remaining = self.total - self.n
        counting_down = per_photo * remaining - (now - self.last_advance)
        return max(counting_down, per_photo * max(0, remaining - self.chunk))

    def status(self, activity: str):
        """What is being done right now (shown next to the bar / in the progress lines)."""
        with self._lock:
            if activity != "loading models" and self.work_start is None:
                self.work_start = time.monotonic()
            self.activity = activity
            if self._bar is not None:
                self._bar.set_postfix_str(activity, refresh=False)

    def advance(self, k: int = 1):
        if k <= 0:
            return
        with self._lock:
            self.n += k
            self.last_advance = time.monotonic()
            if self._bar is not None:
                self._bar.update(k)
            elif self.n >= self.total or time.monotonic() - self.last >= self.interval:
                self._line()

    def write(self, message: str):
        with self._lock:
            if self._bar is not None:
                self._bar.write(message)
            else:
                print(message, flush=True)

    def close(self):
        if self._stop.is_set():
            return
        self._stop.set()
        self._thread.join()
        if self._bar is not None:
            self._bar.close()


# ==============================================================================
# 4. IMAGE ANALYSIS (inference, results cached)
# ==============================================================================

def face_crop_sharpness(img_full: Image.Image, box_norm: list[float], a: dict) -> float:
    w, h = img_full.size
    x1 = max(0, int(box_norm[0] * w))
    y1 = max(0, int(box_norm[1] * h))
    x2 = min(w, int(box_norm[2] * w))
    y2 = min(h, int(box_norm[3] * h))
    if (x2 - x1) < a["min_crop_px"] or (y2 - y1) < a["min_crop_px"]:
        return 0.0

    t = a["sharpness_crop_size"]
    crop = img_full.crop((x1, y1, x2, y2)).convert("L").resize((t, t), Image.Resampling.BILINEAR)
    arr = np.asarray(crop, dtype=np.float32)
    lap = (
        arr[:-2, 1:-1] + arr[2:, 1:-1] + arr[1:-1, :-2] + arr[1:-1, 2:]
        - 4.0 * arr[1:-1, 1:-1]
    )
    var = float(np.var(lap))
    return min(1.0, math.log1p(var) / math.log1p(a["laplacian_variance_ref"]))


def pose_and_eyes_quality(img_full: Image.Image, landmarks_norm: list[list[float]], a: dict,
                          gray: Image.Image | None = None) -> float:
    if not landmarks_norm or len(landmarks_norm) < 5:
        return 0.5

    le, re_, nose, _lm, _rm = landmarks_norm
    eye_dist = math.hypot(re_[0] - le[0], re_[1] - le[1])
    if eye_dist < 1e-5:
        return 0.0

    eye_mid_x = (le[0] + re_[0]) / 2.0
    yaw_offset = abs(nose[0] - eye_mid_x) / eye_dist
    frontality = max(0.0, 1.0 - (yaw_offset * a["frontality_factor"]))

    w, h = img_full.size
    patch_r = max(4, int(eye_dist * w * a["eye_patch_radius"]))
    eye_scores = []
    gray = gray if gray is not None else img_full.convert("L")
    for ex_n, ey_n in (le, re_):
        ex, ey = int(ex_n * w), int(ey_n * h)
        patch = gray.crop((max(0, ex - patch_r), max(0, ey - patch_r // 2), min(w, ex + patch_r), min(h, ey + patch_r // 2)))
        if patch.size[0] >= 4 and patch.size[1] >= 4:
            std_eye = float(np.std(np.asarray(patch, dtype=np.float32)))
            eye_scores.append(min(1.0, std_eye / a["eye_std_ref"]))

    eyes_open = sum(eye_scores) / len(eye_scores) if eye_scores else 0.5
    return a["weight_frontality"] * frontality + a["weight_eyes_open"] * eyes_open


def pick_device(torch, requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():           # NVIDIA CUDA and AMD ROCm
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():  # Apple Silicon
        return "mps"
    return "cpu"


class Engine:
    """Loads the models lazily and exposes the (batched) inferences."""

    def __init__(self, cfg: Config):
        import torch

        self.cfg = cfg
        self.torch = torch
        self.device = pick_device(torch, cfg.device)
        self._clip = None
        self._iqa = None
        self._faces = None
        self.report: Callable[[str], None] = lambda m: print(m, flush=True)

    def _loading(self, name: str, load: Callable[[], Any]):
        """Load a model, saying so: the first time, weights are downloaded (several minutes)."""
        self.report(f"Loading {name}…")
        t = time.monotonic()
        model = load()
        self.report(f"  {name} ready ({time.monotonic() - t:.1f} s)")
        return model

    def preload(self, aesthetic: bool, clip: bool, faces: bool):
        """Load the models a run needs before the first batch, so it does not look stuck."""
        if clip:
            _ = self.clip
        if aesthetic:
            _ = self.iqa
        if faces:
            _ = self.faces

    # --- CLIP -----------------------------------------------------------------
    @property
    def clip(self):
        if self._clip is None:
            import clip

            def load():
                model, preprocess = clip.load(self.cfg.clip_model, device=self.device)
                if self.device != "cuda":
                    model = model.float()  # half precision is CUDA-only (clip only converts for "cpu")
                return clip, model.eval(), preprocess
            self._clip = self._loading(f"CLIP {self.cfg.clip_model}", load)
        return self._clip

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Normalised mean of the CLIP text embeddings."""
        import torch.nn.functional as F
        clip_mod, model, _ = self.clip
        with self.torch.no_grad():
            feat = model.encode_text(clip_mod.tokenize(texts).to(self.device)).float()
            feat = F.normalize(feat, dim=-1).mean(dim=0)
        return feat.cpu().numpy().astype(np.float32)

    def image_embeddings(self, imgs: list[Image.Image]) -> list[list[float]]:
        import torch.nn.functional as F
        _, model, preprocess = self.clip
        batch = self.torch.stack([preprocess(img) for img in imgs]).to(self.device)
        with self.torch.no_grad():
            feat = F.normalize(model.encode_image(batch).float(), dim=-1)
        return feat.cpu().tolist()

    # --- Aesthetics -----------------------------------------------------------
    @property
    def iqa(self):
        if self._iqa is None:
            import pyiqa
            self._iqa = self._loading(f"aesthetic model {self.cfg.aesthetic_metric}",
                                      lambda: pyiqa.create_metric(self.cfg.aesthetic_metric, device=self.device))
        return self._iqa

    def aesthetic_scores(self, imgs: list[Image.Image]) -> list[float]:
        """pyiqa score; images with the same reduced size go through the GPU together."""
        from torchvision.transforms.functional import to_tensor
        iqa = self.iqa
        d = self.cfg.max_dim_aesthetic
        tensors = []
        for img in imgs:
            small = img.copy()
            small.thumbnail((d, d), Image.Resampling.BILINEAR)
            tensors.append(to_tensor(small))
        groups: dict[tuple, list[int]] = defaultdict(list)
        for i, t in enumerate(tensors):
            groups[tuple(t.shape)].append(i)
        scores = [0.0] * len(imgs)
        with self.torch.no_grad():
            for indices in groups.values():
                batch = self.torch.stack([tensors[i] for i in indices]).to(self.device)
                for i, s in zip(indices, iqa(batch).flatten().cpu().tolist()):
                    scores[i] = float(s)
        return scores

    # --- Faces ----------------------------------------------------------------
    @property
    def faces(self):
        if self._faces is None:
            from facenet_pytorch import MTCNN, InceptionResnetV1
            # MTCNN stays on CPU: it works on a reduced image (fast), and its
            # implementation is unreliable on MPS / some ROCm versions.
            self._faces = self._loading("face models (MTCNN + FaceNet)", lambda: (
                MTCNN(keep_all=True, device="cpu"),
                InceptionResnetV1(pretrained="vggface2").eval().to(self.device)))
        return self._faces

    def analyze_faces(self, img_rgb: Image.Image) -> list[dict]:
        import torch.nn.functional as F
        mtcnn, resnet = self.faces
        a = self.cfg.analysis

        img_det = img_rgb.copy()
        d = self.cfg.max_dim_face_detection
        img_det.thumbnail((d, d), Image.Resampling.BILINEAR)
        w_det, h_det = img_det.size

        boxes, _probs, landmarks = mtcnn.detect(img_det, landmarks=True)
        if boxes is None or len(boxes) == 0:
            return []

        # Crop the faces from the boxes already detected (no second detection).
        faces_tensors = mtcnn.extract(img_det, boxes, None)
        if faces_tensors is None:
            return []

        with self.torch.no_grad():
            embs = F.normalize(resnet(faces_tensors.to(self.device)), dim=-1).cpu().tolist()

        gray = img_rgb.convert("L")
        details = []
        for i in range(min(len(boxes), len(embs))):
            box = boxes[i]
            box_norm = [float(box[0] / w_det), float(box[1] / h_det), float(box[2] / w_det), float(box[3] / h_det)]
            area_ratio = max(0.0, (box_norm[2] - box_norm[0]) * (box_norm[3] - box_norm[1]))

            lm_norm = []
            if landmarks is not None and i < len(landmarks) and landmarks[i] is not None:
                lm_norm = [[float(pt[0] / w_det), float(pt[1] / h_det)] for pt in landmarks[i]]

            details.append({
                "emb": [round(x, 4) for x in embs[i]],
                "area": round(area_ratio, 5),
                "sharp": round(face_crop_sharpness(img_rgb, box_norm, a), 4),
                "pose_eyes": round(pose_and_eyes_quality(img_rgb, lm_norm, a, gray), 4),
            })
        return details

    def person_signature(self, folder: Path) -> np.ndarray | None:
        if not folder.is_dir():
            return None
        refs = sorted(f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in self.cfg.extensions)
        embs = []
        for ref in refs:
            try:
                details = self.analyze_faces(open_image(ref))
            except Exception as e:
                print(f"  Unreadable reference {ref.name}: {e}")
                continue
            if details:
                embs.append(np.asarray(max(details, key=lambda d: d["area"])["emb"], dtype=np.float32))
        if not embs:
            return None
        return normalize(np.mean(embs, axis=0))


def normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 0 else v.astype(np.float32)


# ==============================================================================
# 5. SCAN & CACHE UPDATE
# ==============================================================================

def list_images(cfg: Config) -> list[Path]:
    excluded = [cfg.output] + [p.reference_dir for p in cfg.people]
    images = []
    for f in cfg.source.rglob("*"):
        if not f.is_file() or f.suffix.lower() not in cfg.extensions:
            continue
        if any(ex == par for ex in excluded for par in f.parents):
            continue
        if cfg.ignored_dirs.intersection(f.relative_to(cfg.source).parts[:-1]):
            continue
        if any(f.name.endswith(s) for s in cfg.ignored_suffixes):
            continue
        images.append(f)
    return sorted(images)


def entry_complete(entry: dict, cfg: Config) -> bool:
    needed = ["timestamp", "month", "score", "clip_emb", "is_portrait", "orientation"]
    if cfg.faces_enabled:
        needed.append("face_details")
    return all(k in entry for k in needed)


def fill_metadata(img_path: Path, entry: dict) -> None:
    """Date, orientation and format (header read only, no GPU).

    An entry without `orientation` is new or comes from a version that did not
    straighten images and misread the EXIF date: the date is read again and, if
    the photo is rotated, its pixel-based values are dropped so they get
    recomputed on the straightened image.
    """
    dt, orientation, portrait, source = read_metadata(img_path)
    old_version = "orientation" not in entry
    if old_version or "timestamp" not in entry or "date_source" not in entry:
        entry["timestamp"] = dt.isoformat()
        entry["month"] = dt.strftime("%Y-%m")
        entry["date_source"] = source
    if "month" not in entry:
        entry["month"] = datetime.fromisoformat(entry["timestamp"]).strftime("%Y-%m")
    if old_version and orientation != 1:
        for key in ORIENTATION_DEPENDENT_KEYS:
            entry.pop(key, None)
    entry["orientation"] = orientation
    entry["is_portrait"] = portrait


def _robust_compute(name: str, items: list, compute_batch: Callable[[list], list], report) -> list:
    """Compute a batch in one go; on failure, fall back to one image at a time to isolate the culprit."""
    try:
        return compute_batch([img for _p, _e, img in items])
    except Exception as e:
        if len(items) > 1:
            report(f"{name}: the batch of {len(items)} photos failed ({str(e).splitlines()[0][:120] if str(e) else type(e).__name__}), "
                   f"retrying photo by photo (slower; lower batch_size if this repeats)")
        results = []
        for p, _e, img in items:
            try:
                results.append(compute_batch([img])[0])
            except Exception as e:
                report(f"Error ({name}) on {p.name}: {e}")
                results.append(None)
        return results


def process_batch(loaded: list[tuple[Path, dict, Image.Image]], engine: Engine, cfg: Config, report,
                  status: Callable[[str], None] = lambda _a: None,
                  done: Callable[[int], None] = lambda _k: None) -> None:
    """Fill in place the entries of a batch of already decoded images.

    The aesthetic score and CLIP run on the whole batch; faces run photo by
    photo, last. `status` is told what is running ("CLIP", "faces 3/16") and
    `done(k)` when k photos are finished, so the progress counter moves photo
    by photo during the face step instead of jumping at the end of the batch.
    """
    steps = [
        ("aesthetic score", lambda e: "score" not in e, engine.aesthetic_scores,
         lambda e, r: e.__setitem__("score", round(r, 5))),
        ("CLIP", lambda e: "clip_emb" not in e, engine.image_embeddings,
         lambda e, r: e.__setitem__("clip_emb", [round(x, 4) for x in r])),
    ]
    for name, needed, compute, store in steps:
        selection = [c for c in loaded if needed(c[1])]
        if not selection:
            continue
        status(name)
        for (_p, entry, _img), result in zip(selection, _robust_compute(name, selection, compute, report)):
            if result is not None:
                store(entry, result)

    # Faces disabled: `face_details` is not written, it will be computed if
    # recognition is turned back on later.
    faces = [c for c in loaded if "face_details" not in c[1]] if cfg.faces_enabled else []
    done(len(loaded) - len(faces))
    for i, (p, entry, img) in enumerate(faces, start=1):
        status(f"faces {i}/{len(faces)}")
        try:
            entry["face_details"] = engine.analyze_faces(img)
        except Exception as e:
            report(f"Error (faces) on {p.name}: {e}")
        done(1)


def fill_cache(images: list[Path], cache: dict, cfg: Config, get_engine: Callable[[], Engine]) -> None:
    """Compute only the missing cache keys of each image.

    Images are decoded once, by threads that prepare the next batch while the
    current one goes through the models.
    """
    to_compute: list[tuple[Path, dict]] = []
    metadata_changed = migrate_cache_keys(cache, images, cfg) > 0
    for img_path in images:
        key = cache_key(img_path, cfg)
        entry = cache.get(key, {})
        if not all(k in entry for k in ("timestamp", "month", "orientation", "date_source")):
            try:
                fill_metadata(img_path, entry)
            except Exception as e:
                print(f"Error on {img_path.name}: {e}")
                continue
            cache[key] = entry
            metadata_changed = True
        if not entry_complete(entry, cfg):
            to_compute.append((img_path, entry))

    if not to_compute:
        if metadata_changed:
            save_cache(cfg.cache, cache)
        return

    engine = get_engine()
    t = cfg.batch_size
    batches = [to_compute[i:i + t] for i in range(0, len(to_compute), t)]
    prog = Progress(len(to_compute), "Analysing photos", chunk=t)
    since_save = 0
    previous_report = getattr(engine, "report", None)
    try:
        if hasattr(engine, "preload"):
            engine.report = prog.write
            prog.status("loading models")
            entries = [e for _p, e in to_compute]
            engine.preload(aesthetic=any("score" not in e for e in entries),
                           clip=any("clip_emb" not in e for e in entries),
                           faces=cfg.faces_enabled and any("face_details" not in e for e in entries))
        with ThreadPoolExecutor(max_workers=cfg.loader_threads, thread_name_prefix="loader") as pool:
            def submit(batch):
                return [pool.submit(open_image, p) for p, _e in batch]

            pending = submit(batches[0])
            for i, batch in enumerate(batches):
                futures = pending
                pending = submit(batches[i + 1]) if i + 1 < len(batches) else []
                loaded = []
                prog.status("reading photos")
                for (p, entry), fut in zip(batch, futures):
                    try:
                        loaded.append((p, entry, fut.result()))
                    except Exception as e:
                        prog.write(f"Error on {p.name}: {e}")
                finished = [0]

                def done(k):
                    finished[0] += k
                    prog.advance(k)
                if loaded:
                    process_batch(loaded, engine, cfg, prog.write, prog.status, done)
                del loaded
                prog.advance(len(batch) - finished[0])  # unreadable photos count as processed
                since_save += len(batch)
                if since_save >= cfg.cache_save_every:
                    save_cache(cfg.cache, cache)
                    since_save = 0
    except KeyboardInterrupt:
        prog.close()
        save_cache(cfg.cache, cache)
        print("\nInterrupted: cache saved, the next run will resume from here.")
        raise
    finally:
        prog.close()
        if previous_report is not None:
            engine.report = previous_report
    save_cache(cfg.cache, cache)


# ==============================================================================
# 6. SCORING
# ==============================================================================

@dataclass
class Candidate:
    path: Path
    month: str
    score: float
    dt: datetime
    emb: np.ndarray
    is_portrait: bool
    tags: str
    rel: str = ""         # path relative to the source folder
    forced: bool = False  # listed in always_include
    # Details for the contact sheet
    components: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    event: int = 0
    event_size: int = 0
    month_adjustment: float = 0.0


def required_filter(found: dict[str, bool], required: list[str], mode: str) -> bool:
    if not required:
        return True
    results = [found[n] for n in required]
    return all(results) if mode == "all" else any(results)


def effective_weights(cfg: Config, has_face: bool) -> tuple[float, float, float, float]:
    """(aesthetic, face sharpness, framing/eyes, mood) - redistributed when there is no face."""
    wa, ws, wf, wm = cfg.weight_aesthetic, cfg.weight_face_sharpness, cfg.weight_framing_eyes, cfg.weight_mood
    if has_face:
        return wa, ws, wf, wm
    to_share = ws + wf
    base = wa + wm
    if base > 0:
        return wa + to_share * wa / base, 0.0, 0.0, wm + to_share * wm / base
    return wa + to_share / 2, 0.0, 0.0, wm + to_share / 2


def clean_tag(name: str) -> str:
    return re.sub(r"[^\w\-]+", "-", name).strip("-") or "x"


REJECT_ELEMENTS = "required elements missing"
REJECT_FACES = "faces present (exclusion)"
REJECT_PEOPLE = "required people missing"
REJECT_LISTED = "listed in never_include"


class Scorer:
    def __init__(self, cfg: Config, mood_vector: np.ndarray):
        self.cfg = cfg
        self.v_mood = mood_vector
        self.people = [p for p in cfg.people if p.signature is not None] if cfg.faces_enabled else []
        self.elements = cfg.elements if cfg.elements_enabled else []
        self.required_people = [p.name for p in self.people if p.required]
        self.required_elements = [e.name for e in self.elements if e.required]
        self.people_stats = defaultdict(int)
        self.element_stats = defaultdict(int)
        self.element_sims: dict[str, list[float]] = defaultdict(list)
        self.rejections = defaultdict(int)

    def evaluate(self, img_path: Path, entry: dict, force: bool = False) -> Candidate | None:
        """Score a photo; None if a filter rejects it (`force`: filters are not applied)."""
        cfg, a = self.cfg, self.cfg.analysis
        emb = np.asarray(entry["clip_emb"], dtype=np.float32)
        tags: list[str] = []
        bonus: list[tuple[str, float]] = []

        # --- Elements / scenes (CLIP) ---
        elements_found = {}
        for el in self.elements:
            sim = float(np.dot(emb, el.vector))
            self.element_sims[el.name].append(sim)
            elements_found[el.name] = sim >= el.threshold
        if not force and not required_filter(elements_found, self.required_elements, cfg.elements_required_mode):
            self.rejections[REJECT_ELEMENTS] += 1
            return None

        # --- Faces ---
        details = entry.get("face_details", []) if cfg.faces_enabled else []
        # Faces large enough to count (tiny background faces are ignored).
        significant = [d for d in details if d["area"] >= cfg.min_face_size]
        if not force and cfg.exclude_faces and significant:
            self.rejections[REJECT_FACES] += 1
            return None
        people_found: dict[str, bool] = {}
        face_per_person: dict[str, tuple[float, dict]] = {}
        for p in self.people:
            best, sim_max = None, 0.0
            for face in details:
                sim = float(np.dot(np.asarray(face["emb"], dtype=np.float32), p.signature))
                if sim > sim_max:
                    sim_max, best = sim, face
            ok = best is not None and sim_max >= p.threshold and best["area"] >= cfg.min_face_size
            people_found[p.name] = ok
            face_per_person[p.name] = (sim_max, best)

        if not force and not required_filter(people_found, self.required_people, cfg.faces_required_mode):
            self.rejections[REJECT_PEOPLE] += 1
            return None

        # Reference face for quality: best recognised face among required
        # people, then among the others, otherwise the largest face.
        ref_face, ref_sim = None, None
        for group in ([p for p in self.people if p.required], [p for p in self.people if not p.required]):
            recognised = [face_per_person[p.name] for p in group if people_found[p.name]]
            if recognised:
                ref_sim, ref_face = max(recognised, key=lambda t: t[0])
                break
        if ref_face is None and details:
            ref_face = max(details, key=lambda d: d["area"])
            if self.people:
                ref_sim = max(s for s, _ in face_per_person.values())

        # --- Base score ---
        wa, ws, wf, wm = effective_weights(cfg, ref_face is not None)
        sharpness = framing_eyes = 0.0
        if ref_face is not None:
            sharpness = ref_face["sharp"]
            size = min(1.0, math.log1p(ref_face["area"] * 100) / math.log1p(a["reference_size"]))
            framing_eyes = a["weight_pose_framing"] * ref_face["pose_eyes"] + a["weight_size_framing"] * size

        affinity = float(np.dot(emb, self.v_mood))
        mood_score = max(0.0, min(1.0, (affinity + cfg.mood_offset) / cfg.mood_amplitude))

        score = wa * entry["score"] + ws * sharpness + wf * framing_eyes + wm * mood_score

        # --- Tags & bonuses ---
        if ref_sim is not None:
            tags.append(f"sim{int(ref_sim * 100):02d}")
        if ref_face is not None:
            tags.append(f"sharp{int(sharpness * 100):02d}")

        people_recognised, elements_detected = [], []
        secondary_person_bonus = False
        for p in self.people:
            if people_found[p.name]:
                self.people_stats[p.name] += 1
                people_recognised.append(p.name)
                if p.bonus:
                    bonus.append((p.name, p.bonus))
                tags.append(clean_tag(p.name))
                if not p.required:
                    secondary_person_bonus = True
        if not secondary_person_bonus and len(significant) >= 2:
            bonus.append(("group photo", cfg.group_bonus))
            tags.append("group")

        for el in self.elements:
            if elements_found[el.name]:
                self.element_stats[el.name] += 1
                elements_detected.append(el.name)
                if el.bonus:
                    bonus.append((el.name, el.bonus))
                tags.append(clean_tag(el.name))

        if cfg.portrait_mode_marker and cfg.portrait_mode_marker.upper() in img_path.name.upper():
            bonus.append(("Portrait mode", cfg.portrait_mode_bonus))

        total_bonus = sum(v for _n, v in bonus)
        return Candidate(
            path=img_path,
            month=entry["month"],
            score=score + total_bonus,
            dt=datetime.fromisoformat(entry["timestamp"]),
            emb=emb,
            is_portrait=bool(entry["is_portrait"]),
            tags="_".join(tags),
            components={
                "aesthetic": (float(entry["score"]), wa),
                "sharpness": (sharpness, ws) if ref_face is not None else None,
                "framing": (framing_eyes, wf) if ref_face is not None else None,
                "mood": (mood_score, wm),
                "base": score,
                "bonus": bonus,
                "face_count": len(significant),
                "similarity": ref_sim,
                "people": people_recognised,
                "elements": elements_detected,
            },
        )


# ==============================================================================
# 7. SELECTION (events, burst filter, duplicate filter, monthly guide, ratio)
# ==============================================================================

REASON_BEST_OF_EVENT = "Best photo of its event"
REASON_EXTRA = "Another photo from an event already represented"
REASON_FILLER = "Filler (portrait limit lifted)"
REASON_FORCED = "Listed in always_include"


def score_with_monthly_guide(c: Candidate, month_count: dict[str, int], cfg: Config) -> float:
    n = month_count[c.month]
    adjustment = 0.0
    if n < cfg.sparse_month_threshold:
        adjustment += cfg.sparse_month_bonus
    elif n >= cfg.monthly_guide:
        adjustment -= cfg.month_overload_penalty * ((n - cfg.monthly_guide) + 1)
    return c.score + adjustment


def select(candidates: list[Candidate], cfg: Config) -> list[Candidate]:
    chrono = sorted(candidates, key=lambda c: c.dt)
    events: list[list[Candidate]] = []
    for c in chrono:
        if not events or (c.dt - events[-1][-1].dt).total_seconds() > cfg.event_gap_hours * 3600:
            events.append([c])
        else:
            events[-1].append(c)

    best_of_events, reserve = [], []
    for n, ev in enumerate(events, start=1):
        for c in ev:
            c.event, c.event_size = n, len(ev)
        ranked = sorted(ev, key=lambda c: c.score, reverse=True)
        best_of_events.append(ranked[0])
        reserve.extend(ranked[1:])

    selection: list[Candidate] = []
    ids: set[int] = set()
    month_count: dict[str, int] = defaultdict(int)
    portraits = 0
    max_portraits = math.ceil(cfg.target_photo_count * cfg.max_portrait_ratio)
    gap_s = cfg.min_gap_minutes * 60

    def from_pool(pool: list[Candidate], respect_ratio: bool, reason: str):
        nonlocal portraits
        remaining = [c for c in pool if id(c) not in ids]
        while remaining and len(selection) < cfg.target_photo_count:
            remaining.sort(key=lambda c: score_with_monthly_guide(c, month_count, cfg), reverse=True)
            chosen = None
            for i, cand in enumerate(remaining):
                if respect_ratio and cand.is_portrait and portraits >= max_portraits:
                    continue
                if any(abs((cand.dt - s.dt).total_seconds()) < gap_s for s in selection):
                    continue
                if any(float(np.dot(cand.emb, s.emb)) >= cfg.clip_similarity_threshold for s in selection):
                    continue
                chosen = remaining.pop(i)
                break
            if chosen is None:
                break
            chosen.reason = reason
            chosen.month_adjustment = score_with_monthly_guide(chosen, month_count, cfg) - chosen.score
            selection.append(chosen)
            ids.add(id(chosen))
            month_count[chosen.month] += 1
            if chosen.is_portrait:
                portraits += 1

    # Photos listed in always_include come first, whatever the target and the filters;
    # the other picks then avoid duplicating them.
    for c in sorted((c for c in chrono if c.forced), key=lambda c: c.score, reverse=True):
        c.reason = REASON_FORCED
        selection.append(c)
        ids.add(id(c))
        month_count[c.month] += 1
        portraits += c.is_portrait
    from_pool(best_of_events, respect_ratio=True, reason=REASON_BEST_OF_EVENT)
    if len(selection) < cfg.target_photo_count:
        from_pool(reserve, respect_ratio=True, reason=REASON_EXTRA)
    if len(selection) < cfg.target_photo_count:
        from_pool(best_of_events + reserve, respect_ratio=False, reason=REASON_FILLER)
    return sorted(selection, key=lambda c: c.dt)


# ==============================================================================
# 8. EXPORT & CONTACT SHEET
# ==============================================================================

def export(selection: list[Candidate], cfg: Config) -> list[tuple[Candidate, str]]:
    check_output_dir(cfg.output)
    if cfg.output.exists():
        shutil.rmtree(cfg.output)
    cfg.output.mkdir(parents=True, exist_ok=True)
    (cfg.output / OUTPUT_MARKER).write_text(
        "Folder generated by Photo Curator: it is emptied and recreated on every run.\n"
        f"Configuration: {cfg.file}\n", encoding="utf-8")
    # The folder holds personal photos: never versioned, whatever its name.
    (cfg.output / ".gitignore").write_text("*\n", encoding="utf-8")

    by_month: dict[str, list[Candidate]] = defaultdict(list)
    for c in selection:
        by_month[c.month].append(c)

    exported = []
    for month in sorted(by_month):
        for rank, c in enumerate(by_month[month], start=1):
            parts = [month, f"pic{rank:02d}", f"{c.score:.3f}"] + ([c.tags] if c.tags else []) + [c.path.name]
            name = "_".join(parts)
            shutil.copy2(c.path, cfg.output / name)
            exported.append((c, name))
        print(f"-> {month}: {len(by_month[month])} photo(s)")

    total = len(exported)
    portraits = sum(c.is_portrait for c in selection)
    print(f"\nDone! {total} photos copied to {cfg.output} "
          f"({portraits} portrait / {total - portraits} landscape)")
    return exported


MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]

SHEET_STYLE = """
:root{--bg:#f6f5f2;--card:#fff;--text:#1d1d1b;--muted:#6b6a66;--line:#e3e1dc;--track:#d9d6cf;
--accent:#2f6f5e;--bonus:#e7f1ec;--malus:#f7e6e3;--malus-text:#9a3b2c}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--card:#22211f;--text:#ecebe7;--muted:#a3a19b;
--line:#34332f;--track:#3b3a36;--accent:#7cc4ad;--bonus:#1f3a31;--malus:#43241f;--malus-text:#f0a595}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
header,main{max-width:1500px;margin:0 auto;padding:0 16px}
header{padding-top:28px;padding-bottom:8px}
h1{margin:0 0 4px;font-size:24px}
.meta{color:var(--muted);margin:0}
details.legend{margin:14px 0 0;color:var(--muted)}
details.legend summary{cursor:pointer}
h2{font-size:17px;margin:32px 0 12px;padding-bottom:6px;border-bottom:1px solid var(--line)}
h2 small{color:var(--muted);font-weight:normal}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:14px}
figure{margin:0;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden;display:flex;flex-direction:column}
figure a.img{display:block;background:var(--track);aspect-ratio:4/3;overflow:hidden}
figure img{width:100%;height:100%;object-fit:contain;display:block}
figcaption{padding:10px 12px 12px;display:flex;flex-direction:column;gap:6px}
.row{display:flex;justify-content:space-between;align-items:baseline;gap:8px}
.score{font-size:20px;font-weight:600;font-variant-numeric:tabular-nums}
.date{color:var(--muted);font-size:12px}
.reason{font-size:12px}
.comp{display:grid;grid-template-columns:88px 1fr 70px;gap:2px 8px;align-items:center;font-size:12px;color:var(--muted)}
.comp .val{text-align:right;font-variant-numeric:tabular-nums}
.gauge{height:6px;background:var(--track);border-radius:3px;overflow:hidden}
.gauge i{display:block;height:100%;background:var(--accent)}
.chips{display:flex;flex-wrap:wrap;gap:4px}
.chip{font-size:11px;padding:1px 7px;border-radius:9px;background:var(--bonus)}
.chip.malus{background:var(--malus);color:var(--malus-text)}
.chip.neutral{background:var(--track)}
.file{font-size:11px;color:var(--muted);overflow-wrap:anywhere}
footer{max-width:1500px;margin:40px auto;padding:0 16px;color:var(--muted);font-size:12px}
"""


def _chip(text: str, value: float | None = None, cls: str = "") -> str:
    if value is not None:
        cls = cls or ("malus" if value < 0 else "")
        text = f"{text} {value:+.3f}"
    return f'<span class="chip {cls}">{html.escape(text)}</span>'


THUMB_SIZE = 480  # px, longest side of the thumbnails embedded in the contact sheet


def sheet_thumbnail(path: Path) -> str | None:
    """Small JPEG embedded as a data: URI, or None if the photo cannot be read.

    Embedding keeps the sheet self-contained: sandboxed browsers (Flatpak, Snap)
    that are handed only the HTML file cannot read the photos next to it.
    """
    try:
        with Image.open(path) as img:
            img.draft("RGB", (THUMB_SIZE, THUMB_SIZE))  # fast JPEG downscale while decoding
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((THUMB_SIZE, THUMB_SIZE))
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=78, optimize=True)
    except Exception:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _sheet_card(c: Candidate, name: str, rank: int, thumb: str | None = None) -> str:
    comp = c.components
    comp_rows = []
    for key, label in (("aesthetic", "Aesthetics"), ("sharpness", "Face sharpness"),
                       ("framing", "Framing / eyes"), ("mood", "Mood")):
        v = comp.get(key)
        if v is None:
            continue
        val, weight = v
        comp_rows.append(
            f'<span>{label}</span><span class="gauge"><i style="width:{max(0.0, min(1.0, val)) * 100:.0f}%"></i></span>'
            f'<span class="val">{val:.2f} × {weight:.2f}</span>')

    chips = [_chip(n, v) for n, v in comp.get("bonus", [])]
    if c.month_adjustment:
        chips.append(_chip("monthly pacing", c.month_adjustment))
    bonus_names = dict(comp.get("bonus", []))
    chips += [_chip(p, cls="neutral") for p in comp.get("people", []) if p not in bonus_names]
    chips += [_chip(e, cls="neutral") for e in comp.get("elements", []) if e not in bonus_names]
    if comp.get("face_count"):
        chips.append(_chip(f"{comp['face_count']} face(s)", cls="neutral"))
    if comp.get("similarity") is not None:
        chips.append(_chip(f"likeness {comp['similarity']:.2f}", cls="neutral"))
    chips.append(_chip("portrait" if c.is_portrait else "landscape", cls="neutral"))

    src = quote(name)
    date = f"{MONTHS[c.dt.month - 1]} {c.dt.day}, {c.dt.year} · {c.dt:%H:%M}"
    event = f"event #{c.event} ({c.event_size} photo{'s' if c.event_size > 1 else ''})"
    return f"""<figure>
<a class="img" href="{src}" target="_blank" rel="noopener"><img src="{thumb or src}" alt="{html.escape(c.path.name)}" loading="lazy" decoding="async"></a>
<figcaption>
<div class="row"><span class="score">{c.score:.3f}</span><span class="date">pic{rank:02d} · {html.escape(date)}</span></div>
<div class="reason">{html.escape(c.reason)} <span class="date">· {html.escape(event)}</span></div>
<div class="comp">{''.join(comp_rows)}</div>
<div class="chips">{''.join(chips)}</div>
<div class="file">{html.escape(c.rel or c.path.name)}</div>
</figcaption>
</figure>"""


def write_contact_sheet(exported: list[tuple[Candidate, str]], cfg: Config, n_candidates: int, n_images: int) -> Path:
    """Write the contact sheet into the output folder: thumbnails, detailed score and reason for each pick."""
    by_month: dict[str, list[tuple[Candidate, str]]] = defaultdict(list)
    for c, name in exported:
        by_month[c.month].append((c, name))

    sections = []
    for month in sorted(by_month):
        year, m = month.split("-")
        cards = "\n".join(_sheet_card(c, name, rank, sheet_thumbnail(cfg.output / name))
                          for rank, (c, name) in enumerate(by_month[month], start=1))
        n = len(by_month[month])
        sections.append(f'<h2>{MONTHS[int(m) - 1]} {year} <small>· {n} photo{"s" if n > 1 else ""}'
                        f'</small></h2>\n<div class="grid">\n{cards}\n</div>')

    total = len(exported)
    portraits = sum(c.is_portrait for c, _ in exported)
    meta = (f"{total} photos out of {n_candidates} candidates ({n_images} analysed) · "
            f"{portraits} portrait / {total - portraits} landscape · profile {cfg.file.name}")
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Contact sheet</title>
<style>{SHEET_STYLE}</style>
</head>
<body>
<header>
<h1>Contact sheet</h1>
<p class="meta">{html.escape(meta)}</p>
<details class="legend"><summary>Reading the score</summary>
<p>Score = sum of the components (value × weight) + bonuses. The face component weights are moved onto
aesthetics and mood when the photo has no face. "Monthly pacing" is the adjustment applied when the photo was
picked (sparse-month bonus or overload penalty); it is not included in the score shown.
Click a thumbnail to open the photo.</p></details>
</header>
<main>
{chr(10).join(sections)}
</main>
<footer>Generated by Photo Curator on {datetime.now():%Y-%m-%d at %H:%M}.</footer>
</body>
</html>
"""
    path = cfg.output / SHEET_NAME
    path.write_text(page, encoding="utf-8")
    return path


# ==============================================================================
# 9. ORCHESTRATION
# ==============================================================================

def prepare_targets(cfg: Config, engine: Engine) -> bool:
    """Compute the face signatures and the elements' text vectors."""
    if cfg.faces_enabled:
        for p in cfg.people:
            p.signature = engine.person_signature(p.reference_dir)
            if p.signature is None:
                msg = f"no usable face in {p.reference_dir}"
                if p.required:
                    print(f"ERROR: required person '{p.name}': {msg}.")
                    return False
                print(f"Warning: '{p.name}' ignored ({msg}).")
            else:
                status = "required" if p.required else f"bonus {p.bonus:+g}"
                print(f"Person loaded: {p.name} ({status}, threshold {p.threshold})")
    elif cfg.exclude_faces:
        print("Info: face recognition is off, face exclusion is ignored.")
    elif any(p.required for p in cfg.people):
        print("Info: face recognition is off, required people are ignored.")

    if cfg.elements_enabled:
        for el in cfg.elements:
            el.vector = normalize(engine.encode_texts(el.descriptions))
            status = "required" if el.required else f"bonus {el.bonus:+g}"
            print(f"Element loaded: {el.name} ({status}, threshold {el.threshold})")
    return True


def mood_vector(cfg: Config, engine: Engine) -> np.ndarray:
    pos = engine.encode_texts(cfg.positive_prompts)
    # `offset`/`amplitude` are calibrated for a DIFFERENCE positive - negative
    # (affinity close to 0). Without negative prompts, the raw CLIP similarity
    # (~0.18 for every photo) would saturate the score at 1.0 everywhere: a
    # neutral reference is subtracted instead to keep the affinity centred.
    neg = cfg.negative_prompts or NEUTRAL_PROMPTS
    return normalize(pos - engine.encode_texts(neg))


def print_diagnostic(scorer: Scorer, n_images: int):
    print("\n--- Diagnostic ---")
    for reason, n in scorer.rejections.items():
        print(f"Rejected ({reason}): {n}")
    for p in scorer.people:
        print(f"Person '{p.name}' recognised on {scorer.people_stats[p.name]} candidate(s)")
    for el in scorer.elements:
        sims = np.asarray(scorer.element_sims[el.name] or [0.0])
        p50, p90, p99 = np.percentile(sims, [50, 90, 99])
        print(f"Element '{el.name}' (threshold {el.threshold}): median similarity {p50:.3f}, "
              f"p90 {p90:.3f}, p99 {p99:.3f}, max {sims.max():.3f} | "
              f"detected on {scorer.element_stats[el.name]} candidate(s)")
    print(f"Photos analysed: {n_images}")


def listed(rel: str, patterns: list[str]) -> list[str]:
    """Patterns of a list (always_include / never_include) that match a photo.

    A pattern is a file name or a path relative to the source folder, with
    optional wildcards (* ?), case-insensitive: "IMG_1234.jpg", "2024/06/*".
    """
    rel = rel.lower()
    name = rel.rsplit("/", 1)[-1]
    return [p for p in patterns
            if fnmatch.fnmatchcase(rel, p.replace("\\", "/").lower()) or fnmatch.fnmatchcase(name, p.lower())]


def _interrupt(_signum, _frame):
    raise KeyboardInterrupt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Automatic photo selection for an album, driven by a TOML profile.")
    parser.add_argument("-c", "--config", default="config.toml", type=Path,
                        help="TOML configuration file (default: config.toml)")
    parser.add_argument("--diagnostic", action="store_true",
                        help="print detection statistics (useful to tune thresholds)")
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        print(f"Invalid configuration: {e}", file=sys.stderr)
        return 2

    # The interface's Stop button sends SIGTERM (CTRL_BREAK on Windows): handled
    # like Ctrl+C, so the cache is saved before leaving.
    signal.signal(signal.SIGTERM, _interrupt)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _interrupt)
    try:
        return _run(cfg, args.diagnostic)
    except KeyboardInterrupt:
        print("Interrupted.")
        return 130


def _run(cfg: Config, diagnostic: bool) -> int:
    print(f"Configuration: {cfg.file}")
    images = list_images(cfg)
    if not images:
        print(f"No image found in {cfg.source}.")
        return 1

    engine = Engine(cfg)
    print(f"Device: {engine.device} | {len(images)} image(s) found"
          f" | faces: {'yes' if cfg.faces_enabled else 'no'}"
          f" | elements: {'yes' if cfg.elements_enabled else 'no'}")

    if not prepare_targets(cfg, engine):
        return 1

    cache = load_cache(cfg.cache)
    fill_cache(images, cache, cfg, lambda: engine)

    scorer = Scorer(cfg, mood_vector(cfg, engine))
    candidates = []
    used: set[str] = set()
    n_forced = n_banned = 0
    for img_path in images:
        rel = img_path.relative_to(cfg.source).as_posix()
        banned = listed(rel, cfg.never_include)
        if banned:
            used.update(banned)
            n_banned += 1
            scorer.rejections[REJECT_LISTED] += 1
            continue
        forced = listed(rel, cfg.always_include)
        used.update(forced)
        entry = cache.get(cache_key(img_path, cfg))
        if not entry or not entry_complete(entry, cfg):
            if forced:
                print(f"Warning: {rel} (always_include) could not be analysed, it is left out.")
            continue
        try:
            c = scorer.evaluate(img_path, entry, force=bool(forced))
        except Exception as e:
            print(f"Error on {img_path.name}: {e}")
            continue
        if c is not None:
            c.rel, c.forced = rel, bool(forced)
            n_forced += c.forced
            candidates.append(c)

    for pattern in cfg.always_include + cfg.never_include:
        if pattern not in used:
            print(f"Warning: '{pattern}' (always_include / never_include) matches no photo.")
    if cfg.always_include or cfg.never_include:
        print(f"Always included: {n_forced} | never included: {n_banned}")
    if n_forced > cfg.target_photo_count:
        print(f"Warning: {n_forced} photos in always_include, more than target_photo_count "
              f"({cfg.target_photo_count}): they are all kept, nothing else is picked.")

    print(f"\nValid candidates: {len(candidates)}/{len(images)}")
    if diagnostic:
        print_diagnostic(scorer, len(images))

    selection = select(candidates, cfg)
    try:
        exported = export(selection, cfg)
    except ConfigError as e:
        print(f"Invalid configuration: {e}", file=sys.stderr)
        return 2
    sheet = write_contact_sheet(exported, cfg, len(candidates), len(images))
    print(f"Contact sheet: {sheet}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
