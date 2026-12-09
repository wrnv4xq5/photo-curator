#!/usr/bin/env python3
"""Interface graphique locale de Photo Curator (bibliothèque standard uniquement).

    python interface.py                 # ouvre l'interface dans le navigateur
    python interface.py --port 8765 --sans-navigateur

Le serveur écoute uniquement sur 127.0.0.1. Il permet de :
  - charger / modifier / enregistrer les profils .toml sans les éditer à la main,
  - lancer photo_curator.py et suivre son journal en direct.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from toml_commun import a_un_heritage, lire_toml, resoudre_chemin, tomllib

DOSSIER = Path(__file__).resolve().parent
SCRIPT = DOSSIER / "photo_curator.py"
PAGE = DOSSIER / "interface.html"
ENTETE = "# Profil Photo Curator - généré par interface.py"
DOSSIERS_IGNORES = {".venv", ".git", "__pycache__", "node_modules"}
FICHIERS_IGNORES = {"pyproject.toml"}  # TOML du dépôt qui ne sont pas des profils


# ==============================================================================
# SCHÉMA : décrit chaque paramètre (ordre, type, aide, valeur par défaut).
# Il sert à la fois à construire le formulaire et à écrire le fichier TOML.
# ==============================================================================

def f(cle, type_, label, aide="", defaut=None, **extra):
    return {"cle": cle, "type": type_, "label": label, "aide": aide, "defaut": defaut, **extra}


CHAMPS_PERSONNE = [
    f("nom", "text", "Nom", "Tag ajouté au nom des fichiers exportés.", "personne"),
    f("dossier_modeles", "path", "Dossier des portraits de référence",
      "1 à 3 portraits nets, de face, en solo. Chemin relatif au fichier de config.", "reference_visage",
      mode="dossier"),
    f("obligatoire", "bool", "Obligatoire", "Coché = filtre strict ; décoché = simple bonus.", False),
    f("bonus", "float", "Bonus", "Points ajoutés au score si la personne est reconnue.", 0.0, step=0.01,
      curseur=(0, 0.3), reperes=[[0, "aucun"], [0.05, "léger"], [0.12, "fort"], [0.20, "quasi prioritaire"]]),
    f("seuil", "float", "Seuil personnalisé", "Vide = seuil de reconnaissance global.", None, step=0.01, optionnel=True),
]

CHAMPS_ELEMENT = [
    f("nom", "text", "Nom", "Tag ajouté au nom des fichiers exportés.", "element"),
    f("description", "list", "Description CLIP",
      "Une légende en anglais par ligne (moyennées), ex : a photo of the sea", ["a photo of ..."]),
    f("seuil", "float", "Seuil", "Score CLIP minimal pour considérer l'élément présent.", 0.25, step=0.005,
      curseur=(0.15, 0.35), reperes=[[0.22, "souple"], [0.25, "équilibré"], [0.28, "strict"]]),
    f("obligatoire", "bool", "Obligatoire", "Coché = filtre ; décoché = simple bonus.", False),
    f("bonus", "float", "Bonus", "Points ajoutés si l'élément est détecté (négatif = pénalité).", 0.05, step=0.01,
      curseur=(-0.15, 0.15), reperes=[[-0.05, "pénalité"], [0, "neutre"], [0.05, "léger"], [0.10, "fort"]]),
]

MODES = [["au_moins_un", "Au moins un"], ["tous", "Tous"]]

SCHEMA = [
    {"id": "chemins", "titre": "Dossiers", "champs": [
        f("source", "path", "Dossier des photos", "Scanné récursivement. Relatif au fichier de config.", ".",
          mode="dossier"),
        f("sortie", "path", "Dossier de sortie",
          "VIDÉ puis recréé à chaque exécution (refusé s'il contient d'autres fichiers). Contient planche.html.",
          "selection_v2_album", mode="nouveau"),
        f("cache", "path", "Fichier de cache", "Gardez le même pour réutiliser les calculs GPU.", "scores_cache.json",
          mode="fichier", ext=".json"),
    ]},
    {"id": "album", "titre": "Album", "champs": [
        f("cible_photos_total", "int", "Nombre de photos", "Taille de l'album à produire.", 135, min=1,
          curseur=(10, 300), reperes=[[60, "petit livre"], [135, "album annuel"]]),
        f("guide_par_mois", "int", "Guide par mois", "Rythme souple ; 999 = désactivé (séjour court).", 10, min=0,
          curseur=(0, 40), reperes=[[10, "équilibré"], [999, "désactivé"]]),
        f("penalite_surcharge_mois", "float", "Pénalité de surcharge mensuelle",
          "Freine les mois qui dépassent le guide.", 0.045, step=0.005,
          curseur=(0, 0.12), reperes=[[0.02, "souple"], [0.045, "équilibré"], [0.08, "strict"]]),
        f("bonus_mois_creux", "float", "Bonus mois creux", "Favorise les mois peu représentés.", 0.03, step=0.005,
          curseur=(0, 0.1), reperes=[[0, "désactivé"], [0.03, "équilibré"], [0.06, "fort"]]),
        f("seuil_mois_creux", "int", "Seuil mois creux", "Un mois est « creux » sous ce nombre de photos.", 5, min=0,
          curseur=(0, 20)),
        f("max_ratio_portrait", "float", "Part max de photos verticales",
          "Utile pour la mise en page d'un livre photo.", 0.75, step=0.05, min=0, max=1, pourcent=True,
          curseur=(0, 1), reperes=[[1.0, "aucune contrainte"], [0.75, "équilibré"], [0.5, "moitié/moitié"]]),
    ]},
    {"id": "diversite", "titre": "Diversité", "champs": [
        f("seuil_evenement_heures", "float", "Durée d'un événement (heures)",
          "Photos plus proches que ça = même événement.", 2.0, step=0.5, unite="h",
          curseur=(0.5, 12), reperes=[[1, "événements courts"], [2, "équilibré"], [4, "journées entières"]]),
        f("ecart_minutes_min", "float", "Écart minimum entre photos (minutes)",
          "Évite les rafales.", 10.0, step=1, unite="min",
          curseur=(0, 60), reperes=[[2, "souple"], [10, "équilibré"], [30, "strict"]]),
        f("seuil_similarite_clip", "float", "Seuil anti-doublon CLIP",
          "Plus bas = plus strict (rejette plus de photos ressemblantes).", 0.85, step=0.01,
          curseur=(0.7, 1), reperes=[[0.90, "souple"], [0.85, "équilibré"], [0.80, "strict"]]),
    ]},
    {"id": "score", "titre": "Score", "champs": [
        f("poids_esthetique", "float", "Poids esthétique (CLIP-IQA+)", "", 0.45, step=0.01, curseur=(0, 1), poids=True),
        f("poids_nettete_visage", "float", "Poids netteté du visage", "", 0.25, step=0.01, curseur=(0, 1), poids=True),
        f("poids_cadrage_yeux", "float", "Poids cadrage / yeux", "", 0.15, step=0.01, curseur=(0, 1), poids=True),
        f("poids_ambiance", "float", "Poids ambiance (prompts CLIP)", "", 0.15, step=0.01, curseur=(0, 1), poids=True),
        f("bonus_groupe", "float", "Bonus photo de groupe", "", 0.04, step=0.01,
          curseur=(0, 0.15), reperes=[[0, "neutre"], [0.04, "équilibré"], [0.08, "fort"]]),
        f("bonus_mode_portrait", "float", "Bonus mode Portrait", "Fichiers dont le nom contient le marqueur.", 0.03,
          step=0.01, curseur=(0, 0.15)),
        f("marqueur_mode_portrait", "text", "Marqueur mode Portrait", "", ".PORTRAIT"),
    ]},
    {"id": "score.ambiance", "titre": "Ambiance (prompts CLIP)", "champs": [
        f("prompts_positifs", "list", "Prompts positifs", "Un prompt par ligne, en anglais de préférence.", [
            "a joyful person laughing and smiling brightly",
            "people celebrating a birthday or special milestone",
            "people playing happily outdoors, at the beach, or in nature",
            "a warm family hug or affectionate moment",
        ]),
        f("prompts_negatifs", "list", "Prompts négatifs", "Un prompt par ligne.", [
            "a blurry, awkward, or unremarkable indoor snapshot",
            "someone looking away with a blank expression in a cluttered room",
        ]),
        f("decalage", "float", "Décalage de normalisation", "", 0.12, step=0.01, avance=True),
        f("amplitude", "float", "Amplitude de normalisation", "", 0.30, step=0.01, avance=True),
    ]},
    {"id": "reconnaissance_visages", "titre": "Reconnaissance de visages", "interrupteur": "activer", "champs": [
        f("activer", "bool", "Activer", "Désactivé : les poids visage sont redistribués.", True),
        f("seuil_reconnaissance", "float", "Seuil de reconnaissance",
          "Similarité minimale avec les portraits de référence.", 0.60, step=0.01,
          curseur=(0.4, 0.8), reperes=[[0.52, "souple"], [0.60, "équilibré"], [0.68, "strict"]]),
        f("taille_min_visage", "float", "Taille minimale du visage",
          "Fraction de l'image ; les visages plus petits sont ignorés.", 0.004, step=0.001,
          curseur=(0, 0.02), reperes=[[0.002, "souple"], [0.004, "équilibré"], [0.01, "strict"]]),
        f("exclure_visages", "bool", "Exclure les photos avec visages",
          "Coché = garde uniquement les photos sans visage (plus grand que la taille minimale).", False),
        f("mode_obligatoires", "choice", "Personnes obligatoires", "Si plusieurs sont obligatoires.",
          "au_moins_un", options=MODES),
        f("cibles", "tables", "Personnes", "", [], champs=CHAMPS_PERSONNE, nom_element="personne"),
    ]},
    {"id": "detection_elements", "titre": "Détection d'éléments et de scènes", "interrupteur": "activer", "champs": [
        f("activer", "bool", "Activer", "Recherche via les embeddings CLIP déjà en cache.", False),
        f("mode_obligatoires", "choice", "Éléments obligatoires", "Si plusieurs sont obligatoires.",
          "au_moins_un", options=MODES),
        f("cibles", "tables", "Éléments", "", [], champs=CHAMPS_ELEMENT, nom_element="élément"),
    ]},
    {"id": "scan", "titre": "Scan des fichiers", "avance": True, "champs": [
        f("extensions", "list", "Extensions", "Une par ligne.", [".jpg", ".jpeg", ".png", ".webp"]),
        f("dossiers_ignores", "list", "Dossiers ignorés", "Noms de dossiers, un par ligne.", [".venv", ".git", "__pycache__"]),
        f("suffixes_ignores", "list", "Suffixes ignorés", "Fins de nom de fichier, une par ligne.", [".PORTRAIT.ORIGINAL.jpg"]),
    ]},
    {"id": "modeles", "titre": "Modèles", "avance": True, "champs": [
        f("device", "choice", "Device", "auto choisit le GPU s'il est disponible.", "auto",
          options=[["auto", "auto"], ["cuda", "cuda (NVIDIA / AMD ROCm)"], ["mps", "mps (Apple)"], ["cpu", "cpu"]]),
        f("clip_modele", "text", "Modèle CLIP", "[CACHE] changer de modèle impose un nouveau cache.", "ViT-B/32"),
        f("metrique_esthetique", "text", "Métrique esthétique", "[CACHE] métrique pyiqa.", "clipiqa+"),
        f("max_dim_eval", "int", "Taille d'évaluation esthétique (px)", "[CACHE]", 768, min=64),
        f("max_dim_detection_visages", "int", "Taille de détection des visages (px)", "[CACHE]", 1024, min=64),
        f("sauvegarde_cache_toutes_les", "int", "Sauvegarde du cache toutes les N photos", "", 50, min=1),
        f("taille_lot", "int", "Taille des lots GPU",
          "Photos traitées ensemble. 16 par défaut ; réduire si la mémoire GPU/RAM manque.", 16, min=1,
          curseur=(1, 64)),
        f("threads_chargement", "int", "Threads de chargement",
          "Décodage des photos en parallèle de l'inférence.", 4, min=1, curseur=(1, 16)),
    ]},
    {"id": "analyse_visage", "titre": "Analyse de visage (constantes)", "avance": True,
     "aide": "[CACHE] Sauf les 3 derniers, ces réglages n'affectent que les photos pas encore en cache.", "champs": [
        f("taille_crop_nettete", "int", "Taille du crop de netteté (px)", "", 128, min=16),
        f("variance_laplacien_ref", "float", "Variance laplacienne de référence", "", 650.0, step=10),
        f("taille_min_crop_px", "int", "Taille min du crop (px)", "", 20, min=1),
        f("facteur_frontalite", "float", "Facteur de frontalité", "", 1.4, step=0.1),
        f("ecart_type_yeux_ref", "float", "Écart-type yeux de référence", "", 42.0, step=1),
        f("rayon_patch_yeux", "float", "Rayon du patch des yeux", "", 0.22, step=0.01),
        f("poids_frontalite", "float", "Poids frontalité", "", 0.55, step=0.05),
        f("poids_yeux_ouverts", "float", "Poids yeux ouverts", "", 0.45, step=0.05),
        f("poids_pose_cadrage", "float", "Poids pose dans le cadrage", "", 0.65, step=0.05),
        f("poids_taille_cadrage", "float", "Poids taille dans le cadrage", "", 0.35, step=0.05),
        f("taille_reference", "float", "Taille de référence", "", 12.0, step=1),
    ]},
]


# ==============================================================================
# LECTURE / ÉCRITURE TOML
# ==============================================================================

def valeur_toml(v, type_: str | None = None) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if type_ == "float" and isinstance(v, (int, float)):
        v = float(v)
    if isinstance(v, float):
        r = repr(v)
        return r if any(c in r for c in ".einf") else r + ".0"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, list):
        if not v:
            return "[]"
        elems = [valeur_toml(x) for x in v]
        une_ligne = "[" + ", ".join(elems) + "]"
        if len(une_ligne) <= 80:
            return une_ligne
        return "[\n" + "".join(f"    {e},\n" for e in elems) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{cle_toml(k)} = {valeur_toml(x)}" for k, x in v.items()) + " }"
    raise TypeError(f"Valeur non sérialisable : {v!r}")


def cle_toml(k: str) -> str:
    return k if k and all(c.isalnum() or c in "_-" for c in k) else json.dumps(k)


def obtenir(d: dict, chemin: str) -> dict:
    for part in chemin.split("."):
        d = d.get(part, {}) if isinstance(d, dict) else {}
    return d if isinstance(d, dict) else {}


def texte_reperes(ch: dict) -> str:
    return " · ".join(f"{v} {nom}" for v, nom in ch.get("reperes", []))


def ecrire_champs(lignes: list[str], valeurs: dict, champs: list[dict]):
    for ch in champs:
        if ch["type"] == "tables":
            continue
        v = valeurs.get(ch["cle"], ch["defaut"])
        if v is None or (ch.get("optionnel") and v == ""):
            continue
        if ch["cle"] == "description" and isinstance(v, list) and len(v) == 1:
            v = v[0]
        commentaire = " ".join(filter(None, [ch["aide"], texte_reperes(ch)]))
        if commentaire:
            lignes.append(f"# {commentaire}")
        lignes.append(f"{ch['cle']} = {valeur_toml(v, ch['type'])}")
    connues = {ch["cle"] for ch in champs}
    for k, v in valeurs.items():  # clés inconnues : conservées telles quelles
        if k not in connues and not isinstance(v, dict) and not (isinstance(v, list) and v and isinstance(v[0], dict)):
            lignes.append(f"{cle_toml(k)} = {valeur_toml(v)}")


def generer_toml(donnees: dict) -> str:
    lignes = [ENTETE, "# Tous les chemins relatifs partent du dossier de ce fichier.", ""]
    ids = {s["id"] for s in SCHEMA}
    for sec in SCHEMA:
        valeurs = obtenir(donnees, sec["id"])
        lignes.append(f"[{sec['id']}]")
        ecrire_champs(lignes, valeurs, sec["champs"])
        lignes.append("")
        for ch in sec["champs"]:
            if ch["type"] != "tables":
                continue
            for item in valeurs.get(ch["cle"], []) or []:
                lignes.append(f"[[{sec['id']}.{ch['cle']}]]")
                ecrire_champs(lignes, item, ch["champs"])
                lignes.append("")
    for k, v in donnees.items():  # sections inconnues
        if k not in ids and k != "score" and isinstance(v, dict):
            lignes.append(f"[{cle_toml(k)}]")
            ecrire_champs(lignes, v, [])
            lignes.append("")
    texte = "\n".join(lignes).rstrip() + "\n"
    tomllib.loads(texte)  # garde-fou : le fichier produit doit être relisible
    return texte


# ==============================================================================
# EXÉCUTION DE photo_curator.py
# ==============================================================================

class Execution:
    def __init__(self):
        self.verrou = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.lignes: list[str] = []
        self.code: int | None = None

    def en_cours(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def lancer(self, commande: list[str]):
        with self.verrou:
            if self.en_cours():
                raise RuntimeError("Une exécution est déjà en cours.")
            self.lignes = ["$ " + " ".join(commande)]
            self.code = None
            env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
            self.proc = subprocess.Popen(
                commande, cwd=DOSSIER, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", bufsize=1,
            )
        threading.Thread(target=self._lire, args=(self.proc,), daemon=True).start()

    def _lire(self, proc: subprocess.Popen):
        for ligne in proc.stdout:
            with self.verrou:
                self.lignes.append(ligne.rstrip("\n"))
        code = proc.wait()
        with self.verrou:
            self.code = code
            self.lignes.append(f"[terminé, code {code}]")

    def arreter(self):
        if self.en_cours():
            self.proc.terminate()

    def journal(self, depuis: int) -> dict:
        with self.verrou:
            return {"lignes": self.lignes[depuis:], "total": len(self.lignes),
                    "en_cours": self.en_cours(), "code": self.code}


EXECUTION = Execution()


def python_par_defaut() -> str:
    for base in (DOSSIER, DOSSIER.parent):
        for rel in (".venv/bin/python", ".venv/Scripts/python.exe", "venv/bin/python", "venv/Scripts/python.exe"):
            p = base / rel
            if p.is_file():
                return str(p)
    return sys.executable


def lister_profils() -> list[str]:
    res = []
    for p in DOSSIER.rglob("*.toml"):
        rel = p.relative_to(DOSSIER)
        if len(rel.parts) <= 3 and not DOSSIERS_IGNORES.intersection(rel.parts) and rel.as_posix() not in FICHIERS_IGNORES:
            res.append(rel.as_posix())
    return sorted(res, key=lambda s: (s.count("/"), s))


def resoudre(chemin: str) -> Path:
    p = (DOSSIER / Path(chemin).expanduser()).resolve()
    if p.suffix.lower() != ".toml":
        raise ValueError("Le fichier doit avoir l'extension .toml")
    return p


def afficher(p: Path) -> str:
    try:
        return p.relative_to(DOSSIER).as_posix()
    except ValueError:
        return str(p)


def dossier_sortie(profil: Path) -> Path:
    sortie = obtenir(lire_toml(profil), "chemins").get("sortie")
    if not isinstance(sortie, str) or not sortie:
        raise ValueError("[chemins] sortie n'est pas défini dans ce profil.")
    return resoudre_chemin(profil.parent, sortie)


def ouvrir_dans_explorateur(p: Path):
    if sys.platform.startswith("win"):
        os.startfile(p)  # type: ignore[attr-defined]
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(p)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ==============================================================================
# EXPLORATEUR DE DOSSIERS (sélection d'un chemin sans le taper)
# ==============================================================================

EXTENSIONS_PHOTOS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".tif", ".tiff"}
MAX_ENTREES = 2000


def valeur_chemin(cible: Path, base: Path | None) -> str:
    """Chemin tel qu'il sera écrit dans le profil : relatif s'il est sous `base`, absolu sinon."""
    if base is not None:
        try:
            rel = cible.relative_to(base)
            return rel.as_posix() or "."
        except ValueError:
            pass
    return str(cible)


def raccourcis(base: Path | None) -> list[dict]:
    maison = Path.home()
    res = []
    if base is not None:
        res.append({"nom": "Dossier du profil", "chemin": str(base)})
    res.append({"nom": "Dossier personnel", "chemin": str(maison)})
    for nom in ("Pictures", "Images", "Photos", "Bilder", "Desktop", "Bureau", "Documents"):
        d = maison / nom
        if d.is_dir():
            res.append({"nom": nom, "chemin": str(d)})
    if sys.platform.startswith("win"):
        for lettre in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            if os.path.exists(f"{lettre}:\\"):
                res.append({"nom": f"Lecteur {lettre}:", "chemin": f"{lettre}:\\"})
    else:
        utilisateur = maison.name
        for d in (Path("/media") / utilisateur, Path("/run/media") / utilisateur, Path("/Volumes"), Path("/mnt")):
            if d.is_dir():
                res.append({"nom": str(d), "chemin": str(d)})
        res.append({"nom": "Racine /", "chemin": "/"})
    return res


def compter_photos(racine: Path, limite_s: float = 1.5) -> tuple[int, bool]:
    """Photos sous `racine` (sous-dossiers inclus), comptées pendant au plus `limite_s` secondes."""
    fin = time.monotonic() + limite_s
    n = 0
    for dossier, sous, fichiers in os.walk(racine):
        sous[:] = [d for d in sous if not d.startswith(".") and d not in DOSSIERS_IGNORES]
        n += sum(1 for f in fichiers if os.path.splitext(f)[1].lower() in EXTENSIONS_PHOTOS)
        if time.monotonic() > fin:
            return n, False
    return n, True


def etat_chemin(chemin: str, profil: str = "") -> dict:
    """Ce que désigne un chemin du formulaire : existe-t-il, et combien de photos contient-il ?"""
    base = resoudre(profil).parent if profil else Path.home()
    p = resoudre_chemin(base, chemin) if chemin.strip() else base
    res = {"chemin": str(p), "existe": p.exists(), "dossier": p.is_dir(), "photos": None, "complet": True}
    if p.is_dir():
        res["photos"], res["complet"] = compter_photos(p)
    return res


def parcourir(chemin: str, profil: str = "", ext: str = "", caches: bool = False) -> dict:
    """Contenu d'un dossier pour l'explorateur de l'interface.

    `chemin` peut être relatif au profil (valeur du formulaire) ou absolu ; s'il n'existe
    pas encore, on remonte au premier parent existant.
    """
    base = resoudre(profil).parent if profil else None
    depart = base or Path.home()
    p = resoudre_chemin(depart, chemin) if chemin.strip() else depart
    nom = ""
    if p.is_file():
        p, nom = p.parent, p.name
    elif not p.exists():
        nom = p.name
        while not p.is_dir() and p != p.parent:
            p = p.parent
    dossiers, fichiers, photos = [], [], 0
    extensions = {e.strip().lower() for e in ext.split(",") if e.strip()}
    try:
        entrees = sorted(os.scandir(p), key=lambda e: e.name.lower())
    except OSError as e:
        raise ValueError(f"Lecture impossible : {p} ({e.strerror or e})") from e
    for e in entrees[:MAX_ENTREES * 5]:
        if not caches and e.name.startswith("."):
            continue
        try:
            if e.is_dir():
                if e.name not in DOSSIERS_IGNORES or caches:
                    dossiers.append(e.name)
            elif e.is_file():
                suffixe = os.path.splitext(e.name)[1].lower()
                if suffixe in EXTENSIONS_PHOTOS:
                    photos += 1
                if ext == "*" or suffixe in extensions:
                    fichiers.append(e.name)
        except OSError:
            continue
    segments = []
    for i in range(len(p.parts)):
        segments.append({"nom": p.parts[i], "chemin": str(Path(*p.parts[:i + 1]))})
    return {
        "dossier": str(p), "parent": str(p.parent) if p.parent != p else None,
        "valeur": valeur_chemin(p, base), "nom": nom, "segments": segments,
        "dossiers": dossiers[:MAX_ENTREES], "fichiers": fichiers[:MAX_ENTREES], "photos": photos,
        "tronque": len(dossiers) > MAX_ENTREES or len(fichiers) > MAX_ENTREES,
        "raccourcis": raccourcis(base),
    }


# ==============================================================================
# SERVEUR HTTP
# ==============================================================================

class Gestionnaire(BaseHTTPRequestHandler):
    jeton = ""
    hotes: set[str] = set()

    def log_message(self, *args):
        pass

    def _repondre(self, code: int, corps: bytes, type_: str):
        self.send_response(code)
        self.send_header("Content-Type", type_)
        self.send_header("Content-Length", str(len(corps)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(corps)

    def _json(self, obj, code: int = 200):
        self._repondre(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _autorise(self, api: bool) -> bool:
        if self.headers.get("Host", "") not in self.hotes:  # protection DNS rebinding
            self._repondre(403, b"Hote refuse", "text/plain")
            return False
        if api and not secrets.compare_digest(self.headers.get("X-Jeton", ""), self.jeton):
            self._json({"erreur": "Jeton invalide"}, 403)
            return False
        return True

    def do_GET(self):
        url = urlparse(self.path)
        if not self._autorise(api=url.path.startswith("/api/")):
            return
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                html = PAGE.read_text(encoding="utf-8").replace("__JETON__", self.jeton)
                self._repondre(200, html.encode("utf-8"), "text/html; charset=utf-8")
            elif url.path == "/api/etat":
                profils = lister_profils()
                defaut = "config.toml" if "config.toml" in profils else (profils[0] if profils else "")
                self._json({"schema": SCHEMA, "profils": profils, "defaut": defaut,
                            "python": python_par_defaut(), "dossier": str(DOSSIER)})
            elif url.path == "/api/config":
                p = resoudre(q.get("chemin", ""))
                texte = p.read_text(encoding="utf-8")
                donnees = lire_toml(p)
                self._json({"chemin": afficher(p), "donnees": donnees, "herite": a_un_heritage(p),
                            "genere": texte.startswith(ENTETE)})
            elif url.path == "/api/parcourir":
                self._json(parcourir(q.get("chemin", ""), q.get("profil", ""), q.get("ext", ""),
                                     q.get("caches") == "1"))
            elif url.path == "/api/etat_chemin":
                self._json(etat_chemin(q.get("chemin", ""), q.get("profil", "")))
            elif url.path == "/api/journal":
                self._json(EXECUTION.journal(int(q.get("depuis", "0"))))
            else:
                self._repondre(404, b"Introuvable", "text/plain")
        except Exception as e:
            self._json({"erreur": str(e)}, 400)

    def do_POST(self):
        url = urlparse(self.path)
        if not self._autorise(api=True):
            return
        try:
            longueur = int(self.headers.get("Content-Length", "0"))
            corps = json.loads(self.rfile.read(longueur) or b"{}")
            if url.path == "/api/enregistrer":
                p = resoudre(corps["chemin"])
                if corps.get("nouveau") and p.exists():
                    raise ValueError(f"{afficher(p)} existe déjà.")
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(generer_toml(corps["donnees"]), encoding="utf-8")
                self._json({"ok": True, "chemin": afficher(p), "profils": lister_profils()})
            elif url.path == "/api/lancer":
                p = resoudre(corps["chemin"])
                cmd = [corps.get("python") or python_par_defaut(), "-u", str(SCRIPT), "-c", str(p)]
                if corps.get("diagnostic"):
                    cmd.append("--diagnostic")
                EXECUTION.lancer(cmd)
                self._json({"ok": True})
            elif url.path == "/api/tester":
                py = corps.get("python") or python_par_defaut()
                code = ("import numpy, PIL, torch, clip, pyiqa, facenet_pytorch;"
                        "print('OK - torch', torch.__version__, '| GPU :', torch.cuda.is_available())")
                r = subprocess.run([py, "-c", code], capture_output=True, text=True, timeout=180, cwd=DOSSIER)
                sortie = (r.stdout + r.stderr).strip().splitlines()
                self._json({"ok": r.returncode == 0, "message": sortie[-1] if sortie else f"code {r.returncode}"})
            elif url.path == "/api/creer_dossier":
                parent = Path(corps["parent"])
                nom = str(corps.get("nom", "")).strip()
                if not parent.is_absolute() or not nom or nom in (".", "..") or any(c in nom for c in "/\\"):
                    raise ValueError("Nom de dossier invalide.")
                (parent / nom).mkdir()
                self._json({"ok": True, "chemin": str(parent / nom)})
            elif url.path == "/api/arreter":
                EXECUTION.arreter()
                self._json({"ok": True})
            elif url.path in ("/api/ouvrir_sortie", "/api/ouvrir_planche"):
                sortie = dossier_sortie(resoudre(corps["chemin"]))
                cible = sortie if url.path == "/api/ouvrir_sortie" else sortie / "planche.html"
                if not cible.exists():
                    raise ValueError(f"Introuvable : {cible} (lancez d'abord une sélection)")
                if cible.is_dir():
                    ouvrir_dans_explorateur(cible)
                else:
                    webbrowser.open(cible.as_uri())
                self._json({"ok": True})
            else:
                self._json({"erreur": "Introuvable"}, 404)
        except FileNotFoundError as e:
            self._json({"erreur": f"Introuvable : {e.filename or e}"}, 400)
        except Exception as e:
            self._json({"erreur": str(e)}, 400)


def main():
    parser = argparse.ArgumentParser(description="Interface graphique locale de Photo Curator.")
    parser.add_argument("--port", type=int, default=0, help="port local (défaut : choisi automatiquement)")
    parser.add_argument("--sans-navigateur", action="store_true", help="ne pas ouvrir le navigateur")
    args = parser.parse_args()

    serveur = ThreadingHTTPServer(("127.0.0.1", args.port), Gestionnaire)
    port = serveur.server_address[1]
    Gestionnaire.jeton = secrets.token_urlsafe(24)
    Gestionnaire.hotes = {f"127.0.0.1:{port}", f"localhost:{port}"}
    url = f"http://127.0.0.1:{port}/"
    print(f"Interface Photo Curator : {url}  (Ctrl+C pour quitter)")
    if not args.sans_navigateur:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        serveur.serve_forever()
    except KeyboardInterrupt:
        print("\nArrêt.")
    finally:
        EXECUTION.arreter()
        serveur.server_close()


if __name__ == "__main__":
    main()
