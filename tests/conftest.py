"""Fixtures communes : profils temporaires héritant du config.toml du dépôt."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import photo_curator as pc

RACINE = Path(__file__).resolve().parent.parent
CONFIG_DEPOT = RACINE / "config.toml"


@pytest.fixture
def profil(tmp_path):
    """Écrit un profil qui hérite de config.toml ; renvoie une fonction (texte supplémentaire) -> chemin."""
    (tmp_path / "photos").mkdir()

    def ecrire(supplement: str = "", nom: str = "profil.toml") -> Path:
        chemin = tmp_path / nom
        chemin.write_text(
            f'heriter_de = "{CONFIG_DEPOT.as_posix()}"\n'
            '[chemins]\nsource = "photos"\nsortie = "album"\ncache = "cache.json"\n'
            + supplement, encoding="utf-8")
        return chemin

    return ecrire


@pytest.fixture
def cfg(profil):
    return pc.charger_config(profil())


def sauver_jpeg(chemin: Path, taille=(60, 40), orientation: int = 1,
                date_originale: str | None = None, date_modif: str | None = None, couleur=(200, 80, 40)):
    exif = Image.Exif()
    if orientation != 1:
        exif[pc.TAG_ORIENTATION] = orientation
    if date_modif:
        exif[pc.TAG_DATE] = date_modif
    if date_originale:
        exif.get_ifd(pc.IFD_EXIF)[pc.TAG_DATE_ORIGINALE] = date_originale
    Image.new("RGB", taille, couleur).save(chemin, exif=exif)
    return chemin


def vecteur(*composantes: float) -> np.ndarray:
    v = np.zeros(8, dtype=np.float32)
    v[:len(composantes)] = composantes
    return pc.normaliser(v)


def candidat(nom: str, score: float, dt: datetime, emb=None, portrait=False) -> pc.Candidat:
    return pc.Candidat(path=Path(nom), mois=dt.strftime("%Y-%m"), score=score, dt=dt,
                       emb=emb if emb is not None else vecteur(1.0), is_portrait=portrait, tags="")


@pytest.fixture
def fabrique_candidats():
    """Candidats aux embeddings orthogonaux (jamais doublons CLIP), espacés d'un jour."""
    def fabriquer(scores: list[float], debut=datetime(2024, 1, 1, 12), pas=timedelta(days=1), portraits=None):
        res = []
        for i, s in enumerate(scores):
            emb = np.zeros(len(scores) + 1, dtype=np.float32)
            emb[i] = 1.0
            res.append(candidat(f"img{i:03d}.jpg", s, debut + i * pas, emb,
                                portrait=bool(portraits and portraits[i])))
        return res
    return fabriquer
