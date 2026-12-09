"""Profile (TOML) loading shared by photo_curator.py and interface.py.

This module only uses the standard library, so interface.py can import it even
when it runs on a Python without numpy / Pillow.

Profiles written for earlier versions used French section and key names
(`[chemins] sortie`, `heriter_de`, ...). They are still accepted: `read_toml`
translates them to the current English names on the fly.
"""

from __future__ import annotations

from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib  # type: ignore[no-redef]

# File dropped in the output folder: only a folder that contains it (or that is
# empty) may be emptied automatically.
OUTPUT_MARKER = ".photo_curator_output"
INHERIT_KEY = "inherit_from"


class ConfigError(Exception):
    pass


# ==============================================================================
# LEGACY (FRENCH) PROFILES
# ==============================================================================

LEGACY_SECTIONS = {
    "chemins": "paths",
    "diversite": "diversity",
    "reconnaissance_visages": "face_recognition",
    "detection_elements": "element_detection",
    "modeles": "models",
    "analyse_visage": "face_analysis",
    "ambiance": "mood",  # [score.ambiance]
}

LEGACY_KEYS = {
    "paths": {"sortie": "output"},
    "scan": {"dossiers_ignores": "ignored_dirs", "suffixes_ignores": "ignored_suffixes"},
    "album": {
        "cible_photos_total": "target_photo_count", "guide_par_mois": "monthly_guide",
        "penalite_surcharge_mois": "month_overload_penalty", "bonus_mois_creux": "sparse_month_bonus",
        "seuil_mois_creux": "sparse_month_threshold", "max_ratio_portrait": "max_portrait_ratio",
    },
    "diversity": {
        "seuil_evenement_heures": "event_gap_hours", "ecart_minutes_min": "min_gap_minutes",
        "seuil_similarite_clip": "clip_similarity_threshold",
    },
    "score": {
        "poids_esthetique": "weight_aesthetic", "poids_nettete_visage": "weight_face_sharpness",
        "poids_cadrage_yeux": "weight_framing_eyes", "poids_ambiance": "weight_mood",
        "bonus_groupe": "group_bonus", "bonus_mode_portrait": "portrait_mode_bonus",
        "marqueur_mode_portrait": "portrait_mode_marker",
    },
    "score.mood": {"prompts_positifs": "positive_prompts", "prompts_negatifs": "negative_prompts",
                   "decalage": "offset"},
    "face_recognition": {
        "activer": "enabled", "seuil_reconnaissance": "recognition_threshold",
        "taille_min_visage": "min_face_size", "exclure_visages": "exclude_faces",
        "mode_obligatoires": "required_mode", "cibles": "targets",
    },
    "face_recognition.targets": {"nom": "name", "dossier_modeles": "reference_dir",
                                 "obligatoire": "required", "seuil": "threshold"},
    "element_detection": {"activer": "enabled", "mode_obligatoires": "required_mode", "cibles": "targets"},
    "element_detection.targets": {"nom": "name", "seuil": "threshold", "obligatoire": "required"},
    "models": {
        "clip_modele": "clip_model", "metrique_esthetique": "aesthetic_metric",
        "max_dim_eval": "max_dim_aesthetic", "max_dim_detection_visages": "max_dim_face_detection",
        "sauvegarde_cache_toutes_les": "cache_save_every", "taille_lot": "batch_size",
        "threads_chargement": "loader_threads",
    },
    "face_analysis": {
        "taille_crop_nettete": "sharpness_crop_size", "variance_laplacien_ref": "laplacian_variance_ref",
        "taille_min_crop_px": "min_crop_px", "facteur_frontalite": "frontality_factor",
        "ecart_type_yeux_ref": "eye_std_ref", "rayon_patch_yeux": "eye_patch_radius",
        "poids_frontalite": "weight_frontality", "poids_yeux_ouverts": "weight_eyes_open",
        "poids_pose_cadrage": "weight_pose_framing", "poids_taille_cadrage": "weight_size_framing",
        "taille_reference": "reference_size",
    },
}

LEGACY_MODES = {"au_moins_un": "any", "tous": "all"}


def _translate(value, path: str):
    """Translate one table (and its sub-tables) found at `path` (e.g. "score.mood")."""
    if isinstance(value, list):
        return [_translate(v, path) if isinstance(v, dict) else v for v in value]
    if not isinstance(value, dict):
        return value
    keys = LEGACY_KEYS.get(path, {})
    result = {}
    for k, v in value.items():
        if isinstance(v, dict) or (isinstance(v, list) and v and isinstance(v[0], dict)):
            new_k = LEGACY_SECTIONS.get(k, keys.get(k, k)) if isinstance(v, dict) else keys.get(k, k)
        else:
            new_k = keys.get(k, k)
        child = f"{path}.{new_k}" if path else new_k
        v = _translate(v, child)
        if new_k == "required_mode" and isinstance(v, str):
            v = LEGACY_MODES.get(v, v)
        # A key present under both names: the English one wins.
        if new_k in result and new_k != k:
            continue
        result[new_k] = v
    return result


def translate_legacy(data: dict) -> tuple[dict, bool]:
    """Profile with current (English) names; True if anything was translated."""
    original = data
    if "heriter_de" in data and INHERIT_KEY not in data:
        data = {INHERIT_KEY if k == "heriter_de" else k: v for k, v in data.items()}
    translated = _translate(data, "")
    return translated, translated != original


# ==============================================================================
# READING
# ==============================================================================

def merge(base: dict, override: dict) -> dict:
    """Recursive merge: tables are merged, everything else (lists included) is replaced."""
    result = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], val)
        else:
            result[key] = val
    return result


def _load(path: Path) -> dict:
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path.name}: invalid TOML ({e})") from e
    return translate_legacy(data)[0]


def read_toml(path: Path, _seen: tuple[Path, ...] = ()) -> dict:
    """Read a profile and apply `inherit_from` recursively."""
    path = Path(path).resolve()
    if path in _seen:
        raise ConfigError(f"Circular inheritance detected: {path}")
    if not path.is_file():
        raise ConfigError(f"Configuration file not found: {path}")
    data = _load(path)
    parent = data.pop(INHERIT_KEY, None)
    if parent:
        base = read_toml(path.parent / parent, _seen + (path,))
        data = merge(base, data)
    return data


def has_inheritance(path: Path) -> bool:
    """True if the file itself declares `inherit_from` (or the legacy `heriter_de`)."""
    return bool(_load(Path(path)).get(INHERIT_KEY))


def uses_legacy_names(path: Path) -> bool:
    """True if the file itself still uses the French names of earlier versions."""
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    return translate_legacy(data)[1]


def resolve_path(base: Path, value: str) -> Path:
    """Profile path: relative to the configuration file's folder, `~` accepted."""
    return (Path(base) / Path(value).expanduser()).resolve()
