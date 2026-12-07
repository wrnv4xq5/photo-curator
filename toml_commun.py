"""Lecture des profils TOML, partagée par photo_curator.py et interface.py.

Ce module n'utilise que la bibliothèque standard : interface.py peut donc
l'importer même s'il est lancé avec un Python sans numpy / Pillow.
"""

from __future__ import annotations

from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib  # type: ignore[no-redef]

# Fichier déposé dans le dossier de sortie : seul un dossier qui le contient
# (ou qui est vide) peut être vidé automatiquement.
MARQUEUR_SORTIE = ".photo_curator_output"


class ErreurConfig(Exception):
    pass


def fusionner(base: dict, surcharge: dict) -> dict:
    """Fusion récursive : les tables sont fusionnées, le reste (listes incluses) est remplacé."""
    resultat = dict(base)
    for cle, val in surcharge.items():
        if isinstance(val, dict) and isinstance(resultat.get(cle), dict):
            resultat[cle] = fusionner(resultat[cle], val)
        else:
            resultat[cle] = val
    return resultat


def lire_toml(chemin: Path, _vus: tuple[Path, ...] = ()) -> dict:
    """Lit un profil et applique récursivement `heriter_de`."""
    chemin = Path(chemin).resolve()
    if chemin in _vus:
        raise ErreurConfig(f"Héritage circulaire détecté : {chemin}")
    if not chemin.is_file():
        raise ErreurConfig(f"Fichier de configuration introuvable : {chemin}")
    try:
        donnees = tomllib.loads(chemin.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise ErreurConfig(f"{chemin.name} : TOML invalide ({e})") from e

    parent = donnees.pop("heriter_de", None)
    if parent:
        base = lire_toml(chemin.parent / parent, _vus + (chemin,))
        donnees = fusionner(base, donnees)
    return donnees


def a_un_heritage(chemin: Path) -> bool:
    """Vrai si le fichier lui-même déclare `heriter_de`."""
    return bool(tomllib.loads(Path(chemin).read_text(encoding="utf-8")).get("heriter_de"))


def resoudre_chemin(base: Path, valeur: str) -> Path:
    """Chemin d'un profil : relatif au dossier du fichier de configuration, `~` accepté."""
    return (Path(base) / Path(valeur).expanduser()).resolve()
