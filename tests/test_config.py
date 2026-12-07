from pathlib import Path

import pytest

import photo_curator as pc
from toml_commun import MARQUEUR_SORTIE, ErreurConfig, a_un_heritage, fusionner, lire_toml


def test_config_du_depot_se_charge(cfg, tmp_path):
    assert cfg.source == (tmp_path / "photos").resolve()
    assert cfg.cible_photos_total > 0
    assert cfg.taille_lot >= 1 and cfg.threads_chargement >= 1


def test_heritage_surcharge_et_fusion(profil):
    cfg = pc.charger_config(profil("[album]\ncible_photos_total = 42\n"))
    assert cfg.cible_photos_total == 42
    # Les autres clés de [album] viennent du parent (fusion des tables).
    assert cfg.guide_par_mois == pc.charger_config(profil(nom="autre.toml")).guide_par_mois


def test_fusion_remplace_les_listes():
    base = {"a": {"x": 1, "l": [1, 2]}, "b": 2}
    assert fusionner(base, {"a": {"l": [3]}}) == {"a": {"x": 1, "l": [3]}, "b": 2}


def test_heritage_circulaire(tmp_path):
    (tmp_path / "a.toml").write_text('heriter_de = "b.toml"\n', encoding="utf-8")
    (tmp_path / "b.toml").write_text('heriter_de = "a.toml"\n', encoding="utf-8")
    with pytest.raises(ErreurConfig, match="circulaire"):
        lire_toml(tmp_path / "a.toml")


def test_a_un_heritage(profil, tmp_path):
    assert a_un_heritage(profil())
    (tmp_path / "seul.toml").write_text("x = 1\n", encoding="utf-8")
    assert not a_un_heritage(tmp_path / "seul.toml")


def test_type_invalide_message_explicite(profil):
    with pytest.raises(ErreurConfig, match=r"\[album\] cible_photos_total"):
        pc.charger_config(profil('[album]\ncible_photos_total = "beaucoup"\n'))


def test_sortie_ne_peut_pas_contenir_la_source(tmp_path, profil):
    chemin = profil()
    chemin.write_text(chemin.read_text().replace('sortie = "album"', 'sortie = "."'), encoding="utf-8")
    with pytest.raises(ErreurConfig, match="ne doit pas contenir"):
        pc.charger_config(chemin)


def test_cache_interdit_dans_la_sortie(profil):
    chemin = profil()
    chemin.write_text(chemin.read_text().replace('cache = "cache.json"', 'cache = "album/cache.json"'),
                      encoding="utf-8")
    with pytest.raises(ErreurConfig, match="cache"):
        pc.charger_config(chemin)


# --- Dossier de sortie --------------------------------------------------------

def test_sortie_absente_ou_vide_acceptee(tmp_path):
    pc.verifier_sortie(tmp_path / "inexistant")
    (tmp_path / "vide").mkdir()
    pc.verifier_sortie(tmp_path / "vide")


def test_sortie_etrangere_refusee(tmp_path):
    dossier = tmp_path / "Documents"
    dossier.mkdir()
    (dossier / "impots.pdf").write_text("important")
    with pytest.raises(ErreurConfig, match=MARQUEUR_SORTIE):
        pc.verifier_sortie(dossier)


def test_sortie_avec_marqueur_acceptee(tmp_path):
    dossier = tmp_path / "album"
    dossier.mkdir()
    (dossier / MARQUEUR_SORTIE).write_text("")
    (dossier / "nimporte_quoi.txt").write_text("")
    pc.verifier_sortie(dossier)


def test_sortie_d_une_ancienne_version_acceptee(tmp_path):
    dossier = tmp_path / "album"
    dossier.mkdir()
    (dossier / "2024-03_pic01_0.812_sim71_IMG_0001.jpg").write_text("")
    (dossier / "2024-03_pic12_0.640_IMG_0002.jpg").write_text("")
    pc.verifier_sortie(dossier)
    (dossier / "autre.jpg").write_text("")
    with pytest.raises(ErreurConfig):
        pc.verifier_sortie(dossier)


def test_sortie_fichier_refusee(tmp_path):
    f = tmp_path / "album"
    f.write_text("")
    with pytest.raises(ErreurConfig, match="pas un dossier"):
        pc.verifier_sortie(Path(f))
