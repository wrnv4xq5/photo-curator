#!/usr/bin/env python3
"""Photo Curator - sélection automatique et 100 % locale de photos pour un album.

Toute la configuration est externalisée dans un fichier TOML :

    python photo_curator.py --config config.toml
    python photo_curator.py -c config_vacances.toml --diagnostic

Le cache `scores_cache.json` (clés `timestamp`, `mois`, `score`, `clip_emb`,
`face_details`, `is_portrait`) reste compatible avec l'ancien script : les
calculs GPU déjà faits sont réutilisés tels quels. La clé `orientation`
s'y ajoute : les photos pivotées (tag EXIF d'orientation) analysées avant le
redressement automatique sont recalculées une seule fois.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import shutil
import sys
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

from toml_commun import MARQUEUR_SORTIE, ErreurConfig, lire_toml, resoudre_chemin

# Les bibliothèques lourdes (torch, clip, pyiqa, facenet_pytorch) sont importées
# à la demande pour ne charger que ce qui est réellement nécessaire.

MODES_OBLIGATOIRES = {"au_moins_un", "tous"}
# Référence pour l'ambiance quand aucun prompt négatif n'est fourni.
PROMPTS_NEUTRES = ["a photo", "a picture"]

# Noms des fichiers exportés : "AAAA-MM_picNN_...". Sert à reconnaître un dossier
# de sortie créé par une version antérieure (sans fichier marqueur).
MOTIF_EXPORT = re.compile(r"^\d{4}-\d{2}_pic\d{2,}_")
NOM_PLANCHE = "planche.html"


# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================

class Section:
    """Accès typé à une table TOML avec messages d'erreur explicites."""

    def __init__(self, donnees: dict, nom: str):
        self._d = donnees
        self._nom = nom

    def _get(self, cle: str, types: tuple[type, ...], defaut: Any = ...):
        if cle not in self._d:
            if defaut is ...:
                raise ErreurConfig(f"Paramètre manquant : [{self._nom}] {cle}")
            return defaut
        val = self._d[cle]
        if isinstance(val, bool) and bool not in types:
            raise ErreurConfig(f"[{self._nom}] {cle} : type invalide ({val!r})")
        if not isinstance(val, types):
            attendu = "/".join(t.__name__ for t in types)
            raise ErreurConfig(f"[{self._nom}] {cle} : {attendu} attendu, reçu {val!r}")
        return val

    def float(self, cle, defaut=...) -> float:
        return float(self._get(cle, (int, float), defaut))

    def int(self, cle, defaut=...) -> int:
        return self._get(cle, (int,), defaut)

    def bool(self, cle, defaut=...) -> bool:
        return self._get(cle, (bool,), defaut)

    def str(self, cle, defaut=...) -> str:
        return self._get(cle, (str,), defaut)

    def liste_str(self, cle, defaut=...) -> list[str]:
        val = self._get(cle, (list, str), defaut)
        val = [val] if isinstance(val, str) else val
        if not all(isinstance(v, str) for v in val):
            raise ErreurConfig(f"[{self._nom}] {cle} : liste de chaînes attendue")
        return list(val)

    def mode(self, cle) -> str:
        val = self.str(cle, "au_moins_un")
        if val not in MODES_OBLIGATOIRES:
            raise ErreurConfig(f"[{self._nom}] {cle} : 'au_moins_un' ou 'tous' attendu, reçu {val!r}")
        return val

    def sous(self, cle: str) -> "Section":
        val = self._d.get(cle, None)
        if val is None:
            raise ErreurConfig(f"Section manquante : [{self._nom}.{cle}]" if self._nom else f"Section manquante : [{cle}]")
        if not isinstance(val, dict):
            raise ErreurConfig(f"[{cle}] doit être une table")
        return Section(val, f"{self._nom}.{cle}" if self._nom else cle)

    def tables(self, cle: str) -> list["Section"]:
        val = self._d.get(cle, [])
        if not isinstance(val, list) or not all(isinstance(v, dict) for v in val):
            raise ErreurConfig(f"[[{self._nom}.{cle}]] doit être une liste de tables")
        return [Section(v, f"{self._nom}.{cle}[{i}]") for i, v in enumerate(val)]


@dataclass
class CiblePersonne:
    nom: str
    dossier_modeles: Path
    obligatoire: bool
    bonus: float
    seuil: float
    signature: np.ndarray | None = None


@dataclass
class CibleElement:
    nom: str
    descriptions: list[str]
    seuil: float
    obligatoire: bool
    bonus: float
    vecteur: np.ndarray | None = None


@dataclass
class Config:
    fichier: Path
    # chemins
    source: Path
    sortie: Path
    cache: Path
    # scan
    extensions: set[str]
    dossiers_ignores: set[str]
    suffixes_ignores: list[str]
    # album
    cible_photos_total: int
    guide_par_mois: int
    penalite_surcharge_mois: float
    bonus_mois_creux: float
    seuil_mois_creux: int
    max_ratio_portrait: float
    # diversité
    seuil_evenement_heures: float
    ecart_minutes_min: float
    seuil_similarite_clip: float
    # score
    poids_esthetique: float
    poids_nettete_visage: float
    poids_cadrage_yeux: float
    poids_ambiance: float
    bonus_groupe: float
    bonus_mode_portrait: float
    marqueur_mode_portrait: str
    prompts_positifs: list[str]
    prompts_negatifs: list[str]
    ambiance_decalage: float
    ambiance_amplitude: float
    # visages
    visages_actifs: bool
    seuil_reconnaissance: float
    taille_min_visage: float
    mode_visages: str
    personnes: list[CiblePersonne]
    exclure_visages: bool
    # éléments
    elements_actifs: bool
    mode_elements: str
    elements: list[CibleElement]
    # modèles
    device: str
    clip_modele: str
    metrique_esthetique: str
    max_dim_eval: int
    max_dim_detection_visages: int
    sauvegarde_cache_toutes_les: int
    taille_lot: int = 16
    threads_chargement: int = 4
    # analyse visage
    analyse: dict[str, float] = field(default_factory=dict)


CLES_ANALYSE = {
    "taille_crop_nettete": int, "variance_laplacien_ref": float, "taille_min_crop_px": int,
    "facteur_frontalite": float, "ecart_type_yeux_ref": float, "rayon_patch_yeux": float,
    "poids_frontalite": float, "poids_yeux_ouverts": float,
    "poids_pose_cadrage": float, "poids_taille_cadrage": float, "taille_reference": float,
}


def charger_config(chemin: Path) -> Config:
    racine = Section(lire_toml(chemin), "")
    base = Path(chemin).resolve().parent

    def chemin_abs(p: str) -> Path:
        return resoudre_chemin(base, p)

    ch = racine.sous("chemins")
    sc = racine.sous("scan")
    al = racine.sous("album")
    di = racine.sous("diversite")
    so = racine.sous("score")
    amb = so.sous("ambiance")
    rv = racine.sous("reconnaissance_visages")
    de = racine.sous("detection_elements")
    mo = racine.sous("modeles")
    av = racine.sous("analyse_visage")

    seuil_reco = rv.float("seuil_reconnaissance")
    personnes = []
    for t in rv.tables("cibles"):
        personnes.append(CiblePersonne(
            nom=t.str("nom"),
            dossier_modeles=chemin_abs(t.str("dossier_modeles")),
            obligatoire=t.bool("obligatoire", False),
            bonus=t.float("bonus", 0.0),
            seuil=t.float("seuil", seuil_reco),
        ))

    elements = []
    for t in de.tables("cibles"):
        descriptions = t.liste_str("description")
        if not descriptions:
            raise ErreurConfig(f"[{t._nom}] description vide")
        elements.append(CibleElement(
            nom=t.str("nom"),
            descriptions=descriptions,
            seuil=t.float("seuil"),
            obligatoire=t.bool("obligatoire", False),
            bonus=t.float("bonus", 0.0),
        ))

    noms = [p.nom for p in personnes] + [e.nom for e in elements]
    doublons = {n for n in noms if noms.count(n) > 1}
    if doublons:
        raise ErreurConfig(f"Noms de cibles en double : {', '.join(sorted(doublons))}")

    analyse = {}
    for cle, typ in CLES_ANALYSE.items():
        analyse[cle] = av.int(cle) if typ is int else av.float(cle)

    cfg = Config(
        fichier=Path(chemin).resolve(),
        source=chemin_abs(ch.str("source")),
        sortie=chemin_abs(ch.str("sortie")),
        cache=chemin_abs(ch.str("cache")),
        extensions={e.lower() if e.startswith(".") else f".{e.lower()}" for e in sc.liste_str("extensions")},
        dossiers_ignores=set(sc.liste_str("dossiers_ignores", [])),
        suffixes_ignores=sc.liste_str("suffixes_ignores", []),
        cible_photos_total=al.int("cible_photos_total"),
        guide_par_mois=al.int("guide_par_mois"),
        penalite_surcharge_mois=al.float("penalite_surcharge_mois"),
        bonus_mois_creux=al.float("bonus_mois_creux"),
        seuil_mois_creux=al.int("seuil_mois_creux"),
        max_ratio_portrait=al.float("max_ratio_portrait"),
        seuil_evenement_heures=di.float("seuil_evenement_heures"),
        ecart_minutes_min=di.float("ecart_minutes_min"),
        seuil_similarite_clip=di.float("seuil_similarite_clip"),
        poids_esthetique=so.float("poids_esthetique"),
        poids_nettete_visage=so.float("poids_nettete_visage"),
        poids_cadrage_yeux=so.float("poids_cadrage_yeux"),
        poids_ambiance=so.float("poids_ambiance"),
        bonus_groupe=so.float("bonus_groupe"),
        bonus_mode_portrait=so.float("bonus_mode_portrait"),
        marqueur_mode_portrait=so.str("marqueur_mode_portrait"),
        prompts_positifs=amb.liste_str("prompts_positifs"),
        prompts_negatifs=amb.liste_str("prompts_negatifs", []),
        ambiance_decalage=amb.float("decalage"),
        ambiance_amplitude=amb.float("amplitude"),
        visages_actifs=rv.bool("activer"),
        seuil_reconnaissance=seuil_reco,
        taille_min_visage=rv.float("taille_min_visage"),
        mode_visages=rv.mode("mode_obligatoires"),
        exclure_visages=rv.bool("exclure_visages", False),
        personnes=personnes,
        elements_actifs=de.bool("activer"),
        mode_elements=de.mode("mode_obligatoires"),
        elements=elements,
        device=mo.str("device"),
        clip_modele=mo.str("clip_modele"),
        metrique_esthetique=mo.str("metrique_esthetique"),
        max_dim_eval=mo.int("max_dim_eval"),
        max_dim_detection_visages=mo.int("max_dim_detection_visages"),
        sauvegarde_cache_toutes_les=max(1, mo.int("sauvegarde_cache_toutes_les")),
        taille_lot=max(1, mo.int("taille_lot", 16)),
        threads_chargement=max(1, mo.int("threads_chargement", 4)),
        analyse=analyse,
    )
    valider_config(cfg)
    return cfg


def _dans(chemin: Path, dossier: Path) -> bool:
    """Vrai si `chemin` est `dossier` ou se trouve à l'intérieur."""
    return chemin == dossier or dossier in chemin.parents


def valider_config(cfg: Config):
    if cfg.cible_photos_total <= 0:
        raise ErreurConfig("[album] cible_photos_total doit être > 0")
    if not 0.0 <= cfg.max_ratio_portrait <= 1.0:
        raise ErreurConfig("[album] max_ratio_portrait doit être entre 0 et 1")
    if cfg.ambiance_amplitude <= 0:
        raise ErreurConfig("[score.ambiance] amplitude doit être > 0")
    if not cfg.prompts_positifs:
        raise ErreurConfig("[score.ambiance] prompts_positifs ne peut pas être vide")
    if not cfg.source.is_dir():
        raise ErreurConfig(f"[chemins] source introuvable : {cfg.source}")
    # Le dossier de sortie est supprimé à chaque exécution : garde-fous.
    if _dans(cfg.source, cfg.sortie) or _dans(cfg.fichier, cfg.sortie):
        raise ErreurConfig(f"[chemins] sortie ({cfg.sortie}) ne doit pas contenir la source ni la configuration")
    if _dans(cfg.cache, cfg.sortie):
        raise ErreurConfig(f"[chemins] le cache ({cfg.cache}) ne doit pas être dans le dossier de sortie")
    for p in cfg.personnes:
        if _dans(p.dossier_modeles, cfg.sortie):
            raise ErreurConfig(f"[chemins] sortie ne doit pas contenir le dossier_modeles de '{p.nom}'")
    verifier_sortie(cfg.sortie)

    if cfg.visages_actifs and cfg.exclure_visages:
        oblig = [p.nom for p in cfg.personnes if p.obligatoire]
        if oblig:
            raise ErreurConfig("[reconnaissance_visages] exclure_visages est incompatible avec des personnes "
                               f"obligatoires ({', '.join(oblig)})")

    total = cfg.poids_esthetique + cfg.poids_nettete_visage + cfg.poids_cadrage_yeux + cfg.poids_ambiance
    if abs(total - 1.0) > 0.05:
        print(f"Avertissement : la somme des poids [score] vaut {total:.2f} (≈1.0 recommandé).")


def verifier_sortie(sortie: Path):
    """Refuse de vider un dossier qui n'a pas été créé par Photo Curator.

    Sont acceptés : un dossier absent ou vide, un dossier contenant le fichier
    marqueur, et (compatibilité) un dossier ne contenant que des fichiers
    exportés par une version précédente (`AAAA-MM_picNN_...`).
    """
    if not sortie.exists():
        return
    if not sortie.is_dir():
        raise ErreurConfig(f"[chemins] sortie ({sortie}) existe et n'est pas un dossier")
    if (sortie / MARQUEUR_SORTIE).is_file():
        return
    contenu = list(sortie.iterdir())
    if all(f.is_file() and (MOTIF_EXPORT.match(f.name) or f.name == NOM_PLANCHE) for f in contenu):
        return
    raise ErreurConfig(
        f"[chemins] sortie ({sortie}) existe, n'est pas vide et n'a pas été créé par Photo Curator "
        f"(fichier {MARQUEUR_SORTIE} absent). Ce dossier serait vidé : choisissez-en un autre "
        f"ou videz-le vous-même.")


# ==============================================================================
# 2. CACHE (format identique à l'ancien script, + clé `orientation`)
# ==============================================================================

def charger_cache(chemin: Path) -> dict:
    if chemin.exists():
        try:
            return json.loads(chemin.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"Avertissement : cache illisible ({e}), il sera recréé.")
    return {}


def sauvegarder_cache(chemin: Path, cache: dict):
    tmp = chemin.with_suffix(chemin.suffix + ".tmp")
    tmp.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(chemin)


# ==============================================================================
# 3. LECTURE DES IMAGES ET PROGRESSION
# ==============================================================================

TAG_ORIENTATION = 0x0112
TAG_DATE = 306                 # DateTime (IFD0) : date de modification
TAG_DATE_ORIGINALE = 36867     # DateTimeOriginal (sous-IFD Exif) : prise de vue
IFD_EXIF = 0x8769
ORIENTATIONS_PIVOTEES = {5, 6, 7, 8}   # largeur et hauteur échangées
# Valeurs calculées sur les pixels : faussées si l'image n'était pas redressée.
CLES_DEPENDANT_ORIENTATION = ("score", "clip_emb", "face_details", "is_portrait")


def ouvrir_image(img_path: Path) -> Image.Image:
    """Image entièrement décodée en RGB, redressée selon son orientation EXIF."""
    with Image.open(img_path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def lire_metadonnees(img_path: Path) -> tuple[datetime, int, bool]:
    """(date de prise de vue, orientation EXIF, est_portrait) sans décoder les pixels."""
    dt, orientation = None, 1
    with Image.open(img_path) as img:
        w, h = img.size
        try:
            exif = img.getexif()
            orientation = int(exif.get(TAG_ORIENTATION, 1) or 1)
            date_str = exif.get_ifd(IFD_EXIF).get(TAG_DATE_ORIGINALE) or exif.get(TAG_DATE)
            if date_str:
                dt = datetime.strptime(str(date_str).strip("\x00 ")[:19], "%Y:%m:%d %H:%M:%S")
        except Exception:
            pass
    if orientation in ORIENTATIONS_PIVOTEES:
        w, h = h, w
    if dt is None:
        dt = datetime.fromtimestamp(img_path.stat().st_mtime)
    return dt, orientation, h > w


def _duree(s: float) -> str:
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}" if s >= 3600 else f"{s // 60}min{s % 60:02d}"


class Progression:
    """Barre tqdm dans un terminal ; lignes « [n/total] … reste ~ » sinon (journal de l'interface)."""

    def __init__(self, total: int, titre: str, intervalle_s: float = 5.0):
        self.total, self.n, self.titre = total, 0, titre
        self.debut = self.dernier = time.monotonic()
        self.intervalle = intervalle_s
        self._barre = None
        if sys.stdout.isatty():
            try:
                from tqdm import tqdm
                self._barre = tqdm(total=total, desc=titre, unit="photo", dynamic_ncols=True)
            except ImportError:
                pass
        if self._barre is None:
            print(f"{titre} : {total} photo(s) à traiter", flush=True)

    def avancer(self, k: int = 1):
        self.n += k
        if self._barre is not None:
            self._barre.update(k)
            return
        maintenant = time.monotonic()
        if self.n >= self.total or maintenant - self.dernier >= self.intervalle:
            self.dernier = maintenant
            ecoule = maintenant - self.debut
            reste = ecoule / self.n * (self.total - self.n) if self.n else 0.0
            print(f"[{self.n}/{self.total}] {100 * self.n / max(1, self.total):3.0f} % | "
                  f"écoulé {_duree(ecoule)} | reste ~{_duree(reste)}", flush=True)

    def ecrire(self, message: str):
        if self._barre is not None:
            self._barre.write(message)
        else:
            print(message, flush=True)

    def fermer(self):
        if self._barre is not None:
            self._barre.close()


# ==============================================================================
# 4. ANALYSE D'IMAGE (inférence, résultats mis en cache)
# ==============================================================================

def calculer_nettete_crop(img_full: Image.Image, box_norm: list[float], a: dict) -> float:
    w, h = img_full.size
    x1 = max(0, int(box_norm[0] * w))
    y1 = max(0, int(box_norm[1] * h))
    x2 = min(w, int(box_norm[2] * w))
    y2 = min(h, int(box_norm[3] * h))
    if (x2 - x1) < a["taille_min_crop_px"] or (y2 - y1) < a["taille_min_crop_px"]:
        return 0.0

    t = a["taille_crop_nettete"]
    crop = img_full.crop((x1, y1, x2, y2)).convert("L").resize((t, t), Image.Resampling.BILINEAR)
    arr = np.asarray(crop, dtype=np.float32)
    lap = (
        arr[:-2, 1:-1] + arr[2:, 1:-1] + arr[1:-1, :-2] + arr[1:-1, 2:]
        - 4.0 * arr[1:-1, 1:-1]
    )
    var = float(np.var(lap))
    return min(1.0, math.log1p(var) / math.log1p(a["variance_laplacien_ref"]))


def estimer_qualite_pose_et_yeux(img_full: Image.Image, landmarks_norm: list[list[float]], a: dict,
                                 gray: Image.Image | None = None) -> float:
    if not landmarks_norm or len(landmarks_norm) < 5:
        return 0.5

    le, re_, nose, _lm, _rm = landmarks_norm
    eye_dist = math.hypot(re_[0] - le[0], re_[1] - le[1])
    if eye_dist < 1e-5:
        return 0.0

    eye_mid_x = (le[0] + re_[0]) / 2.0
    yaw_offset = abs(nose[0] - eye_mid_x) / eye_dist
    frontality = max(0.0, 1.0 - (yaw_offset * a["facteur_frontalite"]))

    w, h = img_full.size
    patch_r = max(4, int(eye_dist * w * a["rayon_patch_yeux"]))
    eye_scores = []
    gray = gray if gray is not None else img_full.convert("L")
    for ex_n, ey_n in (le, re_):
        ex, ey = int(ex_n * w), int(ey_n * h)
        patch = gray.crop((max(0, ex - patch_r), max(0, ey - patch_r // 2), min(w, ex + patch_r), min(h, ey + patch_r // 2)))
        if patch.size[0] >= 4 and patch.size[1] >= 4:
            std_eye = float(np.std(np.asarray(patch, dtype=np.float32)))
            eye_scores.append(min(1.0, std_eye / a["ecart_type_yeux_ref"]))

    eyes_open = sum(eye_scores) / len(eye_scores) if eye_scores else 0.5
    return a["poids_frontalite"] * frontality + a["poids_yeux_ouverts"] * eyes_open


def choisir_device(torch, demande: str) -> str:
    if demande != "auto":
        return demande
    if torch.cuda.is_available():           # NVIDIA CUDA et AMD ROCm
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():  # Apple Silicon
        return "mps"
    return "cpu"


class Moteur:
    """Charge paresseusement les modèles et expose les inférences (par lots)."""

    def __init__(self, cfg: Config):
        import torch

        self.cfg = cfg
        self.torch = torch
        self.device = choisir_device(torch, cfg.device)
        self._clip = None
        self._iqa = None
        self._visages = None

    # --- CLIP -----------------------------------------------------------------
    @property
    def clip(self):
        if self._clip is None:
            import clip
            model, preprocess = clip.load(self.cfg.clip_modele, device=self.device)
            if self.device != "cuda":
                model = model.float()  # demi-précision réservée à CUDA (clip ne convertit que pour "cpu")
            model.eval()
            self._clip = (clip, model, preprocess)
        return self._clip

    def encoder_textes(self, textes: list[str]) -> np.ndarray:
        """Moyenne normalisée des embeddings texte CLIP."""
        import torch.nn.functional as F
        clip_mod, model, _ = self.clip
        with self.torch.no_grad():
            feat = model.encode_text(clip_mod.tokenize(textes).to(self.device)).float()
            feat = F.normalize(feat, dim=-1).mean(dim=0)
        return feat.cpu().numpy().astype(np.float32)

    def embeddings_images(self, imgs: list[Image.Image]) -> list[list[float]]:
        import torch.nn.functional as F
        _, model, preprocess = self.clip
        lot = self.torch.stack([preprocess(img) for img in imgs]).to(self.device)
        with self.torch.no_grad():
            feat = F.normalize(model.encode_image(lot).float(), dim=-1)
        return feat.cpu().tolist()

    # --- Esthétique -----------------------------------------------------------
    def scores_esthetiques(self, imgs: list[Image.Image]) -> list[float]:
        """Score pyiqa ; les images de même taille réduite passent ensemble sur le GPU."""
        from torchvision.transforms.functional import to_tensor
        if self._iqa is None:
            import pyiqa
            self._iqa = pyiqa.create_metric(self.cfg.metrique_esthetique, device=self.device)
        d = self.cfg.max_dim_eval
        tenseurs = []
        for img in imgs:
            reduite = img.copy()
            reduite.thumbnail((d, d), Image.Resampling.BILINEAR)
            tenseurs.append(to_tensor(reduite))
        groupes: dict[tuple, list[int]] = defaultdict(list)
        for i, t in enumerate(tenseurs):
            groupes[tuple(t.shape)].append(i)
        scores = [0.0] * len(imgs)
        with self.torch.no_grad():
            for indices in groupes.values():
                lot = self.torch.stack([tenseurs[i] for i in indices]).to(self.device)
                for i, s in zip(indices, self._iqa(lot).flatten().cpu().tolist()):
                    scores[i] = float(s)
        return scores

    # --- Visages --------------------------------------------------------------
    @property
    def visages(self):
        if self._visages is None:
            from facenet_pytorch import MTCNN, InceptionResnetV1
            # MTCNN reste sur CPU : il travaille sur une image réduite (rapide), et
            # son implémentation est peu fiable sur MPS / certaines versions ROCm.
            mtcnn = MTCNN(keep_all=True, device="cpu")
            resnet = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)
            self._visages = (mtcnn, resnet)
        return self._visages

    def analyser_visages(self, img_rgb: Image.Image) -> list[dict]:
        import torch.nn.functional as F
        mtcnn, resnet = self.visages
        a = self.cfg.analyse

        img_det = img_rgb.copy()
        d = self.cfg.max_dim_detection_visages
        img_det.thumbnail((d, d), Image.Resampling.BILINEAR)
        w_det, h_det = img_det.size

        boxes, _probs, landmarks = mtcnn.detect(img_det, landmarks=True)
        if boxes is None or len(boxes) == 0:
            return []

        # Découpe des visages à partir des boîtes déjà détectées (pas de 2e détection).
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
                "sharp": round(calculer_nettete_crop(img_rgb, box_norm, a), 4),
                "pose_eyes": round(estimer_qualite_pose_et_yeux(img_rgb, lm_norm, a, gray), 4),
            })
        return details

    def signature_personne(self, dossier: Path) -> np.ndarray | None:
        if not dossier.is_dir():
            return None
        refs = sorted(f for f in dossier.iterdir() if f.is_file() and f.suffix.lower() in self.cfg.extensions)
        embs = []
        for ref in refs:
            try:
                details = self.analyser_visages(ouvrir_image(ref))
            except Exception as e:
                print(f"  Référence illisible {ref.name} : {e}")
                continue
            if details:
                embs.append(np.asarray(max(details, key=lambda d: d["area"])["emb"], dtype=np.float32))
        if not embs:
            return None
        return normaliser(np.mean(embs, axis=0))


def normaliser(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 0 else v.astype(np.float32)


# ==============================================================================
# 5. SCAN & MISE À JOUR DU CACHE
# ==============================================================================

def lister_images(cfg: Config) -> list[Path]:
    exclus = [cfg.sortie] + [p.dossier_modeles for p in cfg.personnes]
    images = []
    for f in cfg.source.rglob("*"):
        if not f.is_file() or f.suffix.lower() not in cfg.extensions:
            continue
        if any(ex == par for ex in exclus for par in f.parents):
            continue
        if cfg.dossiers_ignores.intersection(f.relative_to(cfg.source).parts[:-1]):
            continue
        if any(f.name.endswith(s) for s in cfg.suffixes_ignores):
            continue
        images.append(f)
    return sorted(images)


def entree_complete(entry: dict, cfg: Config) -> bool:
    besoins = ["timestamp", "mois", "score", "clip_emb", "is_portrait", "orientation"]
    if cfg.visages_actifs:
        besoins.append("face_details")
    return all(k in entry for k in besoins)


def completer_metadonnees(img_path: Path, entry: dict) -> None:
    """Date, orientation et format (lecture d'en-tête uniquement, sans GPU).

    Une entrée sans `orientation` est nouvelle ou vient d'une version qui ne
    redressait pas les images et lisait mal la date EXIF : la date est relue et,
    si la photo est pivotée, ses valeurs calculées sur les pixels sont effacées
    pour être recalculées sur l'image redressée.
    """
    dt, orientation, portrait = lire_metadonnees(img_path)
    ancienne_version = "orientation" not in entry
    if ancienne_version or "timestamp" not in entry:
        entry["timestamp"] = dt.isoformat()
    if ancienne_version or "mois" not in entry:
        entry["mois"] = datetime.fromisoformat(entry["timestamp"]).strftime("%Y-%m")
    if ancienne_version and orientation != 1:
        for cle in CLES_DEPENDANT_ORIENTATION:
            entry.pop(cle, None)
    entry["orientation"] = orientation
    entry["is_portrait"] = portrait


def _calcul_robuste(nom: str, elements: list, calcul_lot: Callable[[list], list], signaler) -> list:
    """Calcule un lot d'un coup ; en cas d'échec, repli image par image pour isoler la fautive."""
    try:
        return calcul_lot([img for _p, _e, img in elements])
    except Exception:
        resultats = []
        for p, _e, img in elements:
            try:
                resultats.append(calcul_lot([img])[0])
            except Exception as e:
                signaler(f"Erreur ({nom}) sur {p.name} : {e}")
                resultats.append(None)
        return resultats


def traiter_lot(charges: list[tuple[Path, dict, Image.Image]], moteur: Moteur, cfg: Config, signaler) -> None:
    """Complète en place les entrées d'un lot d'images déjà décodées."""
    etapes = [
        ("score esthétique", lambda e: "score" not in e, moteur.scores_esthetiques,
         lambda e, r: e.__setitem__("score", round(r, 5))),
        ("CLIP", lambda e: "clip_emb" not in e, moteur.embeddings_images,
         lambda e, r: e.__setitem__("clip_emb", [round(x, 4) for x in r])),
    ]
    if cfg.visages_actifs:
        # Visages désactivés : `face_details` n'est pas écrit, il sera calculé
        # si la reconnaissance est réactivée plus tard.
        etapes.append(("visages", lambda e: "face_details" not in e,
                       lambda imgs: [moteur.analyser_visages(img) for img in imgs],
                       lambda e, r: e.__setitem__("face_details", r)))
    for nom, besoin, calcul, enregistrer in etapes:
        selection = [c for c in charges if besoin(c[1])]
        if not selection:
            continue
        for (_p, entry, _img), resultat in zip(selection, _calcul_robuste(nom, selection, calcul, signaler)):
            if resultat is not None:
                enregistrer(entry, resultat)


def completer_cache(images: list[Path], cache: dict, cfg: Config, obtenir_moteur: Callable[[], Moteur]) -> None:
    """Calcule uniquement les clés manquantes du cache pour chaque image.

    Les images sont décodées une seule fois, par des threads qui préparent le lot
    suivant pendant que le lot courant passe dans les modèles.
    """
    a_calculer: list[tuple[Path, dict]] = []
    meta_modifiees = False
    for img_path in images:
        entry = cache.get(img_path.name, {})
        if not all(k in entry for k in ("timestamp", "mois", "orientation")):
            try:
                completer_metadonnees(img_path, entry)
            except Exception as e:
                print(f"Erreur sur {img_path.name} : {e}")
                continue
            cache[img_path.name] = entry
            meta_modifiees = True
        if not entree_complete(entry, cfg):
            a_calculer.append((img_path, entry))

    if not a_calculer:
        if meta_modifiees:
            sauvegarder_cache(cfg.cache, cache)
        return

    moteur = obtenir_moteur()
    t = cfg.taille_lot
    lots = [a_calculer[i:i + t] for i in range(0, len(a_calculer), t)]
    prog = Progression(len(a_calculer), "Analyse des photos")
    depuis_sauvegarde = 0
    try:
        with ThreadPoolExecutor(max_workers=cfg.threads_chargement, thread_name_prefix="chargement") as pool:
            def soumettre(lot):
                return [pool.submit(ouvrir_image, p) for p, _e in lot]

            en_attente = soumettre(lots[0])
            for i, lot in enumerate(lots):
                futurs = en_attente
                en_attente = soumettre(lots[i + 1]) if i + 1 < len(lots) else []
                charges = []
                for (p, entry), fut in zip(lot, futurs):
                    try:
                        charges.append((p, entry, fut.result()))
                    except Exception as e:
                        prog.ecrire(f"Erreur sur {p.name} : {e}")
                if charges:
                    traiter_lot(charges, moteur, cfg, prog.ecrire)
                del charges
                prog.avancer(len(lot))
                depuis_sauvegarde += len(lot)
                if depuis_sauvegarde >= cfg.sauvegarde_cache_toutes_les:
                    sauvegarder_cache(cfg.cache, cache)
                    depuis_sauvegarde = 0
    except KeyboardInterrupt:
        prog.fermer()
        sauvegarder_cache(cfg.cache, cache)
        print("\nInterrompu : cache sauvegardé, la prochaine exécution reprendra ici.")
        raise
    prog.fermer()
    sauvegarder_cache(cfg.cache, cache)


# ==============================================================================
# 6. SCORE
# ==============================================================================

@dataclass
class Candidat:
    path: Path
    mois: str
    score: float
    dt: datetime
    emb: np.ndarray
    is_portrait: bool
    tags: str
    # Détail pour la planche contact
    composantes: dict[str, Any] = field(default_factory=dict)
    raison: str = ""
    evenement: int = 0
    taille_evenement: int = 0
    ajustement_mois: float = 0.0


def filtre_obligatoire(trouves: dict[str, bool], obligatoires: list[str], mode: str) -> bool:
    if not obligatoires:
        return True
    resultats = [trouves[n] for n in obligatoires]
    return all(resultats) if mode == "tous" else any(resultats)


def poids_effectifs(cfg: Config, avec_visage: bool) -> tuple[float, float, float, float]:
    """(esthétique, netteté visage, cadrage yeux, ambiance) - redistribue si pas de visage."""
    pe, pn, pc, pa = cfg.poids_esthetique, cfg.poids_nettete_visage, cfg.poids_cadrage_yeux, cfg.poids_ambiance
    if avec_visage:
        return pe, pn, pc, pa
    a_redistribuer = pn + pc
    base = pe + pa
    if base > 0:
        return pe + a_redistribuer * pe / base, 0.0, 0.0, pa + a_redistribuer * pa / base
    return pe + a_redistribuer / 2, 0.0, 0.0, pa + a_redistribuer / 2


def nettoyer_tag(nom: str) -> str:
    return re.sub(r"[^\w\-]+", "-", nom).strip("-") or "x"


class Evaluateur:
    def __init__(self, cfg: Config, vecteur_ambiance: np.ndarray):
        self.cfg = cfg
        self.v_ambiance = vecteur_ambiance
        self.personnes = [p for p in cfg.personnes if p.signature is not None] if cfg.visages_actifs else []
        self.elements = cfg.elements if cfg.elements_actifs else []
        self.oblig_personnes = [p.nom for p in self.personnes if p.obligatoire]
        self.oblig_elements = [e.nom for e in self.elements if e.obligatoire]
        self.stats_personnes = defaultdict(int)
        self.stats_elements = defaultdict(int)
        self.sims_elements: dict[str, list[float]] = defaultdict(list)
        self.rejets = defaultdict(int)

    def evaluer(self, img_path: Path, entry: dict) -> Candidat | None:
        cfg, a = self.cfg, self.cfg.analyse
        emb = np.asarray(entry["clip_emb"], dtype=np.float32)
        tags: list[str] = []
        bonus: list[tuple[str, float]] = []

        # --- Éléments / scènes (CLIP) ---
        elements_trouves = {}
        for el in self.elements:
            sim = float(np.dot(emb, el.vecteur))
            self.sims_elements[el.nom].append(sim)
            elements_trouves[el.nom] = sim >= el.seuil
        if not filtre_obligatoire(elements_trouves, self.oblig_elements, cfg.mode_elements):
            self.rejets["éléments obligatoires absents"] += 1
            return None

        # --- Visages ---
        details = entry.get("face_details", []) if cfg.visages_actifs else []
        if cfg.exclure_visages and any(d["area"] >= cfg.taille_min_visage for d in details):
            self.rejets["visages présents (exclusion)"] += 1
            return None
        personnes_trouvees: dict[str, bool] = {}
        visages_par_personne: dict[str, tuple[float, dict]] = {}
        for p in self.personnes:
            meilleur, sim_max = None, 0.0
            for face in details:
                sim = float(np.dot(np.asarray(face["emb"], dtype=np.float32), p.signature))
                if sim > sim_max:
                    sim_max, meilleur = sim, face
            ok = meilleur is not None and sim_max >= p.seuil and meilleur["area"] >= cfg.taille_min_visage
            personnes_trouvees[p.nom] = ok
            visages_par_personne[p.nom] = (sim_max, meilleur)

        if not filtre_obligatoire(personnes_trouvees, self.oblig_personnes, cfg.mode_visages):
            self.rejets["personnes obligatoires absentes"] += 1
            return None

        # Visage de référence pour la qualité : meilleur visage reconnu parmi les
        # personnes obligatoires, puis parmi les autres, sinon le plus grand visage.
        visage_ref, sim_ref = None, None
        for groupe in ([p for p in self.personnes if p.obligatoire], [p for p in self.personnes if not p.obligatoire]):
            reconnus = [visages_par_personne[p.nom] for p in groupe if personnes_trouvees[p.nom]]
            if reconnus:
                sim_ref, visage_ref = max(reconnus, key=lambda t: t[0])
                break
        if visage_ref is None and details:
            visage_ref = max(details, key=lambda d: d["area"])
            if self.personnes:
                sim_ref = max(s for s, _ in visages_par_personne.values())

        # --- Score de base ---
        pe, pn, pc, pa = poids_effectifs(cfg, visage_ref is not None)
        nettete = cadrage_yeux = 0.0
        if visage_ref is not None:
            nettete = visage_ref["sharp"]
            taille = min(1.0, math.log1p(visage_ref["area"] * 100) / math.log1p(a["taille_reference"]))
            cadrage_yeux = a["poids_pose_cadrage"] * visage_ref["pose_eyes"] + a["poids_taille_cadrage"] * taille

        affinite = float(np.dot(emb, self.v_ambiance))
        score_ambiance = max(0.0, min(1.0, (affinite + cfg.ambiance_decalage) / cfg.ambiance_amplitude))

        score = pe * entry["score"] + pn * nettete + pc * cadrage_yeux + pa * score_ambiance

        # --- Tags & bonus ---
        if sim_ref is not None:
            tags.append(f"sim{int(sim_ref * 100):02d}")
        if visage_ref is not None:
            tags.append(f"net{int(nettete * 100):02d}")

        personnes_reconnues, elements_detectes = [], []
        bonus_personne_secondaire = False
        for p in self.personnes:
            if personnes_trouvees[p.nom]:
                self.stats_personnes[p.nom] += 1
                personnes_reconnues.append(p.nom)
                if p.bonus:
                    bonus.append((p.nom, p.bonus))
                tags.append(nettoyer_tag(p.nom))
                if not p.obligatoire:
                    bonus_personne_secondaire = True
        if not bonus_personne_secondaire and len(details) >= 2:
            bonus.append(("photo de groupe", cfg.bonus_groupe))
            tags.append("group")

        for el in self.elements:
            if elements_trouves[el.nom]:
                self.stats_elements[el.nom] += 1
                elements_detectes.append(el.nom)
                if el.bonus:
                    bonus.append((el.nom, el.bonus))
                tags.append(nettoyer_tag(el.nom))

        if cfg.marqueur_mode_portrait and cfg.marqueur_mode_portrait.upper() in img_path.name.upper():
            bonus.append(("mode Portrait", cfg.bonus_mode_portrait))

        total_bonus = sum(v for _n, v in bonus)
        return Candidat(
            path=img_path,
            mois=entry["mois"],
            score=score + total_bonus,
            dt=datetime.fromisoformat(entry["timestamp"]),
            emb=emb,
            is_portrait=bool(entry["is_portrait"]),
            tags="_".join(tags),
            composantes={
                "esthetique": (float(entry["score"]), pe),
                "nettete": (nettete, pn) if visage_ref is not None else None,
                "cadrage": (cadrage_yeux, pc) if visage_ref is not None else None,
                "ambiance": (score_ambiance, pa),
                "base": score,
                "bonus": bonus,
                "nb_visages": len(details),
                "similarite": sim_ref,
                "personnes": personnes_reconnues,
                "elements": elements_detectes,
            },
        )


# ==============================================================================
# 7. SÉLECTION (événements, anti-rafale, anti-doublon, guide mensuel, ratio)
# ==============================================================================

RAISON_CHAMPION = "Meilleure photo de son événement"
RAISON_RESERVE = "Autre photo d'un événement déjà représenté"
RAISON_COMPLEMENT = "Complément (limite de photos verticales levée)"


def score_effectif_avec_guide_mensuel(c: Candidat, compteur_mois: dict[str, int], cfg: Config) -> float:
    nb = compteur_mois[c.mois]
    ajustement = 0.0
    if nb < cfg.seuil_mois_creux:
        ajustement += cfg.bonus_mois_creux
    elif nb >= cfg.guide_par_mois:
        ajustement -= cfg.penalite_surcharge_mois * ((nb - cfg.guide_par_mois) + 1)
    return c.score + ajustement


def selectionner(candidats: list[Candidat], cfg: Config) -> list[Candidat]:
    chrono = sorted(candidats, key=lambda c: c.dt)
    evenements: list[list[Candidat]] = []
    for c in chrono:
        if not evenements or (c.dt - evenements[-1][-1].dt).total_seconds() > cfg.seuil_evenement_heures * 3600:
            evenements.append([c])
        else:
            evenements[-1].append(c)

    champions, reserve = [], []
    for n, ev in enumerate(evenements, start=1):
        for c in ev:
            c.evenement, c.taille_evenement = n, len(ev)
        ev_trie = sorted(ev, key=lambda c: c.score, reverse=True)
        champions.append(ev_trie[0])
        reserve.extend(ev_trie[1:])

    selection: list[Candidat] = []
    ids: set[int] = set()
    compteur_mois: dict[str, int] = defaultdict(int)
    nb_portraits = 0
    max_portraits = math.ceil(cfg.cible_photos_total * cfg.max_ratio_portrait)
    ecart_s = cfg.ecart_minutes_min * 60

    def depuis_pool(pool: list[Candidat], respecter_ratio: bool, raison: str):
        nonlocal nb_portraits
        restants = [c for c in pool if id(c) not in ids]
        while restants and len(selection) < cfg.cible_photos_total:
            restants.sort(key=lambda c: score_effectif_avec_guide_mensuel(c, compteur_mois, cfg), reverse=True)
            choisi = None
            for i, cand in enumerate(restants):
                if respecter_ratio and cand.is_portrait and nb_portraits >= max_portraits:
                    continue
                if any(abs((cand.dt - s.dt).total_seconds()) < ecart_s for s in selection):
                    continue
                if any(float(np.dot(cand.emb, s.emb)) >= cfg.seuil_similarite_clip for s in selection):
                    continue
                choisi = restants.pop(i)
                break
            if choisi is None:
                break
            choisi.raison = raison
            choisi.ajustement_mois = score_effectif_avec_guide_mensuel(choisi, compteur_mois, cfg) - choisi.score
            selection.append(choisi)
            ids.add(id(choisi))
            compteur_mois[choisi.mois] += 1
            if choisi.is_portrait:
                nb_portraits += 1

    depuis_pool(champions, respecter_ratio=True, raison=RAISON_CHAMPION)
    if len(selection) < cfg.cible_photos_total:
        depuis_pool(reserve, respecter_ratio=True, raison=RAISON_RESERVE)
    if len(selection) < cfg.cible_photos_total:
        depuis_pool(champions + reserve, respecter_ratio=False, raison=RAISON_COMPLEMENT)
    return sorted(selection, key=lambda c: c.dt)


# ==============================================================================
# 8. EXPORT & PLANCHE CONTACT
# ==============================================================================

def exporter(selection: list[Candidat], cfg: Config) -> list[tuple[Candidat, str]]:
    verifier_sortie(cfg.sortie)
    if cfg.sortie.exists():
        shutil.rmtree(cfg.sortie)
    cfg.sortie.mkdir(parents=True, exist_ok=True)
    (cfg.sortie / MARQUEUR_SORTIE).write_text(
        "Dossier généré par Photo Curator : il est vidé puis recréé à chaque exécution.\n"
        f"Configuration : {cfg.fichier}\n", encoding="utf-8")
    # Le dossier contient des photos personnelles : jamais versionné, quel que soit son nom.
    (cfg.sortie / ".gitignore").write_text("*\n", encoding="utf-8")

    par_mois: dict[str, list[Candidat]] = defaultdict(list)
    for c in selection:
        par_mois[c.mois].append(c)

    exportees = []
    for mois in sorted(par_mois):
        for rang, c in enumerate(par_mois[mois], start=1):
            morceaux = [mois, f"pic{rang:02d}", f"{c.score:.3f}"] + ([c.tags] if c.tags else []) + [c.path.name]
            nom = "_".join(morceaux)
            shutil.copy2(c.path, cfg.sortie / nom)
            exportees.append((c, nom))
        print(f"-> {mois} : {len(par_mois[mois])} photo(s)")

    total = len(exportees)
    nb_portraits = sum(c.is_portrait for c in selection)
    print(f"\nTerminé ! {total} photos copiées dans {cfg.sortie} "
          f"({nb_portraits} portrait / {total - nb_portraits} paysage)")
    return exportees


MOIS_FR = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
           "septembre", "octobre", "novembre", "décembre"]

STYLE_PLANCHE = """
:root{--fond:#f6f5f2;--carte:#fff;--texte:#1d1d1b;--doux:#6b6a66;--trait:#e3e1dc;--barre:#d9d6cf;
--accent:#2f6f5e;--bonus:#e7f1ec;--malus:#f7e6e3;--texte-malus:#9a3b2c}
@media (prefers-color-scheme:dark){:root{--fond:#161615;--carte:#22211f;--texte:#ecebe7;--doux:#a3a19b;
--trait:#34332f;--barre:#3b3a36;--accent:#7cc4ad;--bonus:#1f3a31;--malus:#43241f;--texte-malus:#f0a595}}
*{box-sizing:border-box}
body{margin:0;background:var(--fond);color:var(--texte);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
header,main{max-width:1500px;margin:0 auto;padding:0 16px}
header{padding-top:28px;padding-bottom:8px}
h1{margin:0 0 4px;font-size:24px}
.meta{color:var(--doux);margin:0}
details.legende{margin:14px 0 0;color:var(--doux)}
details.legende summary{cursor:pointer}
h2{font-size:17px;margin:32px 0 12px;padding-bottom:6px;border-bottom:1px solid var(--trait)}
h2 small{color:var(--doux);font-weight:normal}
.grille{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:14px}
figure{margin:0;background:var(--carte);border:1px solid var(--trait);border-radius:10px;overflow:hidden;display:flex;flex-direction:column}
figure a.img{display:block;background:var(--barre);aspect-ratio:4/3}
figure img{width:100%;height:100%;object-fit:contain;display:block}
figcaption{padding:10px 12px 12px;display:flex;flex-direction:column;gap:6px}
.ligne{display:flex;justify-content:space-between;align-items:baseline;gap:8px}
.score{font-size:20px;font-weight:600;font-variant-numeric:tabular-nums}
.date{color:var(--doux);font-size:12px}
.raison{font-size:12px}
.comp{display:grid;grid-template-columns:88px 1fr 70px;gap:2px 8px;align-items:center;font-size:12px;color:var(--doux)}
.comp .val{text-align:right;font-variant-numeric:tabular-nums}
.jauge{height:6px;background:var(--barre);border-radius:3px;overflow:hidden}
.jauge i{display:block;height:100%;background:var(--accent)}
.puces{display:flex;flex-wrap:wrap;gap:4px}
.puce{font-size:11px;padding:1px 7px;border-radius:9px;background:var(--bonus)}
.puce.malus{background:var(--malus);color:var(--texte-malus)}
.puce.neutre{background:var(--barre)}
.fichier{font-size:11px;color:var(--doux);overflow-wrap:anywhere}
footer{max-width:1500px;margin:40px auto;padding:0 16px;color:var(--doux);font-size:12px}
"""


def _puce(texte: str, valeur: float | None = None, classe: str = "") -> str:
    if valeur is not None:
        classe = classe or ("malus" if valeur < 0 else "")
        texte = f"{texte} {valeur:+.3f}"
    return f'<span class="puce {classe}">{html.escape(texte)}</span>'


def _carte_planche(c: Candidat, nom: str, rang: int) -> str:
    comp = c.composantes
    lignes_comp = []
    for cle, libelle in (("esthetique", "Esthétique"), ("nettete", "Netteté visage"),
                         ("cadrage", "Cadrage / yeux"), ("ambiance", "Ambiance")):
        v = comp.get(cle)
        if v is None:
            continue
        val, poids = v
        lignes_comp.append(
            f'<span>{libelle}</span><span class="jauge"><i style="width:{max(0.0, min(1.0, val)) * 100:.0f}%"></i></span>'
            f'<span class="val">{val:.2f} × {poids:.2f}</span>')

    puces = [_puce(n, v) for n, v in comp.get("bonus", [])]
    if c.ajustement_mois:
        puces.append(_puce("rythme mensuel", c.ajustement_mois))
    puces += [_puce(p, classe="neutre") for p in comp.get("personnes", []) if p not in dict(comp.get("bonus", []))]
    puces += [_puce(e, classe="neutre") for e in comp.get("elements", []) if e not in dict(comp.get("bonus", []))]
    if comp.get("nb_visages"):
        puces.append(_puce(f"{comp['nb_visages']} visage(s)", classe="neutre"))
    if comp.get("similarite") is not None:
        puces.append(_puce(f"ressemblance {comp['similarite']:.2f}", classe="neutre"))
    puces.append(_puce("verticale" if c.is_portrait else "horizontale", classe="neutre"))

    src = quote(nom)
    date = f"{c.dt.day} {MOIS_FR[c.dt.month - 1]} {c.dt.year} · {c.dt:%H:%M}"
    evenement = f"événement n°{c.evenement} ({c.taille_evenement} photo{'s' if c.taille_evenement > 1 else ''})"
    return f"""<figure>
<a class="img" href="{src}" target="_blank" rel="noopener"><img src="{src}" alt="{html.escape(c.path.name)}" loading="lazy" decoding="async"></a>
<figcaption>
<div class="ligne"><span class="score">{c.score:.3f}</span><span class="date">pic{rang:02d} · {html.escape(date)}</span></div>
<div class="raison">{html.escape(c.raison)} <span class="date">· {html.escape(evenement)}</span></div>
<div class="comp">{''.join(lignes_comp)}</div>
<div class="puces">{''.join(puces)}</div>
<div class="fichier">{html.escape(c.path.name)}</div>
</figcaption>
</figure>"""


def generer_planche(exportees: list[tuple[Candidat, str]], cfg: Config, nb_candidats: int, nb_images: int) -> Path:
    """Écrit `planche.html` dans le dossier de sortie : vignettes, score détaillé et raison du choix."""
    par_mois: dict[str, list[tuple[Candidat, str]]] = defaultdict(list)
    for c, nom in exportees:
        par_mois[c.mois].append((c, nom))

    sections = []
    for mois in sorted(par_mois):
        annee, m = mois.split("-")
        cartes = "\n".join(_carte_planche(c, nom, rang) for rang, (c, nom) in enumerate(par_mois[mois], start=1))
        n = len(par_mois[mois])
        sections.append(f'<h2>{MOIS_FR[int(m) - 1].capitalize()} {annee} <small>· {n} photo{"s" if n > 1 else ""}'
                        f'</small></h2>\n<div class="grille">\n{cartes}\n</div>')

    total = len(exportees)
    verticales = sum(c.is_portrait for c, _ in exportees)
    meta = (f"{total} photos sur {nb_candidats} candidates ({nb_images} analysées) · "
            f"{verticales} verticales / {total - verticales} horizontales · profil {cfg.fichier.name}")
    page = f"""<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Planche contact</title>
<style>{STYLE_PLANCHE}</style>
</head>
<body>
<header>
<h1>Planche contact</h1>
<p class="meta">{html.escape(meta)}</p>
<details class="legende"><summary>Lire le score</summary>
<p>Score = somme des composantes (valeur × poids) + bonus. Les poids des composantes visage sont reportés sur
l'esthétique et l'ambiance quand la photo n'a pas de visage. « Rythme mensuel » est l'ajustement appliqué au
moment du choix (bonus mois creux ou pénalité de surcharge) ; il n'est pas inclus dans le score affiché.
Cliquez sur une vignette pour ouvrir la photo.</p></details>
</header>
<main>
{chr(10).join(sections)}
</main>
<footer>Généré par Photo Curator le {datetime.now():%d/%m/%Y à %H:%M}.</footer>
</body>
</html>
"""
    chemin = cfg.sortie / NOM_PLANCHE
    chemin.write_text(page, encoding="utf-8")
    return chemin


# ==============================================================================
# 9. ORCHESTRATION
# ==============================================================================

def preparer_cibles(cfg: Config, moteur: Moteur) -> bool:
    """Calcule les signatures de visages et les vecteurs texte des éléments."""
    if cfg.visages_actifs:
        for p in cfg.personnes:
            p.signature = moteur.signature_personne(p.dossier_modeles)
            if p.signature is None:
                msg = f"aucun visage valide dans {p.dossier_modeles}"
                if p.obligatoire:
                    print(f"ERREUR : personne obligatoire '{p.nom}' : {msg}.")
                    return False
                print(f"Avertissement : '{p.nom}' ignorée ({msg}).")
            else:
                statut = "obligatoire" if p.obligatoire else f"bonus +{p.bonus}"
                print(f"Personne chargée : {p.nom} ({statut}, seuil {p.seuil})")
    elif cfg.exclure_visages:
        print("Info : reconnaissance de visages désactivée, l'exclusion des visages est ignorée.")
    elif any(p.obligatoire for p in cfg.personnes):
        print("Info : reconnaissance de visages désactivée, les personnes obligatoires sont ignorées.")

    if cfg.elements_actifs:
        for el in cfg.elements:
            el.vecteur = normaliser(moteur.encoder_textes(el.descriptions))
            statut = "obligatoire" if el.obligatoire else f"bonus +{el.bonus}"
            print(f"Élément chargé : {el.nom} ({statut}, seuil {el.seuil})")
    return True


def vecteur_ambiance(cfg: Config, moteur: Moteur) -> np.ndarray:
    pos = moteur.encoder_textes(cfg.prompts_positifs)
    # `decalage`/`amplitude` sont calibrés pour une DIFFÉRENCE positifs - négatifs
    # (affinité proche de 0). Sans prompts négatifs, la similarité brute CLIP
    # (~0.18 pour toutes les photos) saturerait le score à 1.0 partout : on
    # soustrait alors une référence neutre pour garder une affinité centrée.
    neg = cfg.prompts_negatifs or PROMPTS_NEUTRES
    return normaliser(pos - moteur.encoder_textes(neg))


def afficher_diagnostic(ev: Evaluateur, nb_images: int):
    print("\n--- Diagnostic ---")
    for raison, n in ev.rejets.items():
        print(f"Rejetées ({raison}) : {n}")
    for p in ev.personnes:
        print(f"Personne '{p.nom}' reconnue sur {ev.stats_personnes[p.nom]} candidate(s)")
    for el in ev.elements:
        sims = np.asarray(ev.sims_elements[el.nom] or [0.0])
        p50, p90, p99 = np.percentile(sims, [50, 90, 99])
        print(f"Élément '{el.nom}' (seuil {el.seuil}) : similarité médiane {p50:.3f}, "
              f"p90 {p90:.3f}, p99 {p99:.3f}, max {sims.max():.3f} | "
              f"détecté sur {ev.stats_elements[el.nom]} candidate(s)")
    print(f"Photos analysées : {nb_images}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sélection automatique de photos pour un album, pilotée par TOML.")
    parser.add_argument("-c", "--config", default="config.toml", type=Path,
                        help="fichier de configuration TOML (défaut : config.toml)")
    parser.add_argument("--diagnostic", action="store_true",
                        help="affiche les statistiques de détection (utile pour régler les seuils)")
    args = parser.parse_args(argv)

    try:
        cfg = charger_config(args.config)
    except ErreurConfig as e:
        print(f"Configuration invalide : {e}", file=sys.stderr)
        return 2

    print(f"Configuration : {cfg.fichier}")
    images = lister_images(cfg)
    if not images:
        print(f"Aucune image trouvée dans {cfg.source}.")
        return 1

    moteur = Moteur(cfg)
    print(f"Device : {moteur.device} | {len(images)} image(s) trouvée(s)"
          f" | visages : {'oui' if cfg.visages_actifs else 'non'}"
          f" | éléments : {'oui' if cfg.elements_actifs else 'non'}")

    if not preparer_cibles(cfg, moteur):
        return 1

    cache = charger_cache(cfg.cache)
    try:
        completer_cache(images, cache, cfg, lambda: moteur)
    except KeyboardInterrupt:
        return 130

    evaluateur = Evaluateur(cfg, vecteur_ambiance(cfg, moteur))
    candidats = []
    for img_path in images:
        entry = cache.get(img_path.name)
        if not entry or not entree_complete(entry, cfg):
            continue
        try:
            c = evaluateur.evaluer(img_path, entry)
        except Exception as e:
            print(f"Erreur sur {img_path.name} : {e}")
            continue
        if c is not None:
            candidats.append(c)

    print(f"\nCandidates valides : {len(candidats)}/{len(images)}")
    if args.diagnostic:
        afficher_diagnostic(evaluateur, len(images))

    selection = selectionner(candidats, cfg)
    try:
        exportees = exporter(selection, cfg)
    except ErreurConfig as e:
        print(f"Configuration invalide : {e}", file=sys.stderr)
        return 2
    planche = generer_planche(exportees, cfg, len(candidats), len(images))
    print(f"Planche contact : {planche}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
