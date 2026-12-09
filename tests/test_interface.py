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


def test_parcourir_dossier_relatif_au_profil(tmp_path, monkeypatch):
    monkeypatch.setattr(interface, "DOSSIER", tmp_path)
    (tmp_path / "p.toml").write_text("", encoding="utf-8")
    photos = tmp_path / "photos"
    (photos / "2024").mkdir(parents=True)
    (photos / ".cache").mkdir()
    (photos / "a.jpg").write_bytes(b"")
    (photos / "b.JPEG").write_bytes(b"")
    (photos / "notes.txt").write_text("x", encoding="utf-8")
    r = interface.parcourir("photos", "p.toml")
    assert r["dossier"] == str(photos.resolve())
    assert r["valeur"] == "photos" and r["dossiers"] == ["2024"] and r["photos"] == 2
    assert r["fichiers"] == []
    assert interface.parcourir("photos", "p.toml", caches=True)["dossiers"] == [".cache", "2024"]
    assert interface.parcourir(".", "p.toml")["valeur"] == "."


def test_parcourir_chemin_inexistant_et_fichiers(tmp_path, monkeypatch):
    monkeypatch.setattr(interface, "DOSSIER", tmp_path)
    (tmp_path / "p.toml").write_text("", encoding="utf-8")
    (tmp_path / "scores.json").write_text("{}", encoding="utf-8")
    r = interface.parcourir("album/sortie", "p.toml")
    assert r["dossier"] == str(tmp_path.resolve()) and r["nom"] == "sortie"
    r = interface.parcourir("scores.json", "p.toml", ext=".json")
    assert r["nom"] == "scores.json" and r["fichiers"] == ["scores.json"]


def test_valeur_chemin_hors_profil_absolue(tmp_path):
    base = tmp_path / "profil"
    assert interface.valeur_chemin(base / "a" / "b", base) == "a/b"
    assert interface.valeur_chemin(tmp_path / "ailleurs", base) == str(tmp_path / "ailleurs")
    assert interface.valeur_chemin(tmp_path / "x", None) == str(tmp_path / "x")


def test_commentaire_toml_avec_reperes():
    texte = interface.generer_toml(lire_toml(CONFIG_DEPOT))
    assert "0.9 souple · 0.85 équilibré · 0.8 strict" in texte


def test_etat_chemin(tmp_path, monkeypatch):
    monkeypatch.setattr(interface, "DOSSIER", tmp_path)
    (tmp_path / "p.toml").write_text("", encoding="utf-8")
    (tmp_path / "photos" / "2024").mkdir(parents=True)
    (tmp_path / "photos" / ".git").mkdir()
    for f in ("photos/a.jpg", "photos/2024/b.png", "photos/.git/c.jpg", "photos/2024/d.txt"):
        (tmp_path / f).write_bytes(b"")
    e = interface.etat_chemin("photos", "p.toml")
    assert e["existe"] and e["dossier"] and e["photos"] == 2 and e["complet"]
    e = interface.etat_chemin("absent", "p.toml")
    assert not e["existe"] and e["photos"] is None
