"""Shared fixtures: temporary profiles inheriting from the repository's config.toml."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import photo_curator as pc

ROOT = Path(__file__).resolve().parent.parent
REPO_CONFIG = ROOT / "config.toml"


@pytest.fixture
def profile(tmp_path):
    """Writes a profile that inherits from config.toml; returns a function (extra text) -> path."""
    (tmp_path / "photos").mkdir()

    def write(extra: str = "", name: str = "profile.toml") -> Path:
        path = tmp_path / name
        path.write_text(
            f'inherit_from = "{REPO_CONFIG.as_posix()}"\n'
            '[paths]\nsource = "photos"\noutput = "album"\ncache = "cache.json"\n'
            + extra, encoding="utf-8")
        return path

    return write


@pytest.fixture
def cfg(profile):
    return pc.load_config(profile())


def save_jpeg(path: Path, size=(60, 40), orientation: int = 1,
              date_original: str | None = None, date_modified: str | None = None, color=(200, 80, 40)):
    exif = Image.Exif()
    if orientation != 1:
        exif[pc.TAG_ORIENTATION] = orientation
    if date_modified:
        exif[pc.TAG_DATE] = date_modified
    if date_original:
        exif.get_ifd(pc.IFD_EXIF)[pc.TAG_DATE_ORIGINAL] = date_original
    Image.new("RGB", size, color).save(path, exif=exif)
    return path


def vector(*components: float) -> np.ndarray:
    v = np.zeros(8, dtype=np.float32)
    v[:len(components)] = components
    return pc.normalize(v)


def candidate(name: str, score: float, dt: datetime, emb=None, portrait=False) -> pc.Candidate:
    return pc.Candidate(path=Path(name), month=dt.strftime("%Y-%m"), score=score, dt=dt,
                        emb=emb if emb is not None else vector(1.0), is_portrait=portrait, tags="")


@pytest.fixture
def make_candidates():
    """Candidates with orthogonal embeddings (never CLIP duplicates), one day apart."""
    def make(scores: list[float], start=datetime(2024, 1, 1, 12), step=timedelta(days=1), portraits=None):
        res = []
        for i, s in enumerate(scores):
            emb = np.zeros(len(scores) + 1, dtype=np.float32)
            emb[i] = 1.0
            res.append(candidate(f"img{i:03d}.jpg", s, start + i * step, emb,
                                 portrait=bool(portraits and portraits[i])))
        return res
    return make
