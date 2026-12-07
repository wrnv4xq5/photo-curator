"""Interface : écriture TOML et indépendance vis-à-vis de numpy / Pillow."""

import subprocess
import sys

import interface
from conftest import CONFIG_DEPOT, RACINE
from toml_commun import lire_toml, tomllib


def _sous_ensemble(attendu, obtenu, chemin=""):
    """Chaque valeur de `attendu` se retrouve dans `obtenu` (les défauts ajoutés sont tolérés)."""
    if isinstance(attendu, dict):
        for k, v in attendu.items():
            assert k in obtenu, f"clé perdue : {chemin}{k}"
            _sous_ensemble(v, obtenu[k], f"{chemin}{k}.")
    elif isinstance(attendu, list) and attendu and isinstance(attendu[0], dict):
        assert len(attendu) == len(obtenu), chemin
        for a, o in zip(attendu, obtenu):
            _sous_ensemble(a, o, chemin)
    else:
        assert attendu == obtenu, f"{chemin} : {attendu!r} != {obtenu!r}"


def test_aller_retour_toml_du_depot():
    donnees = lire_toml(CONFIG_DEPOT)
    relu = tomllib.loads(interface.generer_toml(donnees))
    _sous_ensemble(donnees, relu)
    assert relu["modeles"]["taille_lot"] == 16


def test_cles_et_sections_inconnues_conservees():
    donnees = lire_toml(CONFIG_DEPOT)
    donnees["album"]["cle_perso"] = "valeur"
    donnees["ma_section"] = {"x": 1}
    relu = tomllib.loads(interface.generer_toml(donnees))
    assert relu["album"]["cle_perso"] == "valeur" and relu["ma_section"] == {"x": 1}


def test_valeurs_speciales():
    assert interface.valeur_toml(1, "float") == "1.0"
    assert interface.valeur_toml('a "b"') == '"a \\"b\\""'
    assert tomllib.loads(f'{interface.cle_toml("é t")} = 1') == {"é t": 1}
    assert interface.cle_toml("cle_simple") == "cle_simple"


def test_dossier_sortie(tmp_path):
    p = tmp_path / "p.toml"
    p.write_text('[chemins]\nsortie = "album"\n', encoding="utf-8")
    assert interface.dossier_sortie(p) == (tmp_path / "album").resolve()


def test_interface_sans_numpy_ni_pillow():
    code = ("import sys; sys.modules['numpy'] = None; sys.modules['PIL'] = None; "
            "import interface; print(len(interface.SCHEMA))")
    r = subprocess.run([sys.executable, "-c", code], cwd=RACINE, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
