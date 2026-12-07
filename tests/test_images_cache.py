"""Lecture des images, cache et export, sans modèle IA (moteur factice)."""

import json
import os
from datetime import datetime

import pytest
from PIL import Image

import photo_curator as pc
from conftest import candidat, sauver_jpeg
from toml_commun import MARQUEUR_SORTIE, ErreurConfig


# --- Orientation & métadonnées -----------------------------------------------

def test_ouvrir_image_redresse(tmp_path):
    chemin = sauver_jpeg(tmp_path / "a.jpg", taille=(60, 40), orientation=6)
    img = pc.ouvrir_image(chemin)
    assert img.size == (40, 60) and img.mode == "RGB"


def test_metadonnees_orientation_et_portrait(tmp_path):
    _, o, portrait = pc.lire_metadonnees(sauver_jpeg(tmp_path / "a.jpg", taille=(60, 40), orientation=6))
    assert (o, portrait) == (6, True)
    _, o, portrait = pc.lire_metadonnees(sauver_jpeg(tmp_path / "b.jpg", taille=(60, 40)))
    assert (o, portrait) == (1, False)


def test_date_de_prise_de_vue_prioritaire(tmp_path):
    chemin = sauver_jpeg(tmp_path / "a.jpg", date_originale="2024:05:06 07:08:09",
                         date_modif="2030:01:01 00:00:00")
    assert pc.lire_metadonnees(chemin)[0] == datetime(2024, 5, 6, 7, 8, 9)


def test_date_de_repli(tmp_path):
    chemin = sauver_jpeg(tmp_path / "a.jpg", date_modif="2023:02:03 04:05:06")
    assert pc.lire_metadonnees(chemin)[0] == datetime(2023, 2, 3, 4, 5, 6)
    sans = sauver_jpeg(tmp_path / "b.jpg")
    os.utime(sans, (1_700_000_000, 1_700_000_000))
    assert pc.lire_metadonnees(sans)[0] == datetime.fromtimestamp(1_700_000_000)


def test_ancienne_entree_pivotee_recalculee(tmp_path):
    chemin = sauver_jpeg(tmp_path / "a.jpg", taille=(60, 40), orientation=6,
                         date_originale="2024:05:06 07:08:09", date_modif="2030:01:01 00:00:00")
    entry = {"timestamp": "2030-01-01T00:00:00", "mois": "2030-01", "score": 0.7,
             "clip_emb": [1.0], "face_details": [], "is_portrait": False}
    pc.completer_metadonnees(chemin, entry)
    assert entry == {"timestamp": "2024-05-06T07:08:09", "mois": "2024-05", "orientation": 6, "is_portrait": True}


def test_ancienne_entree_droite_conservee(tmp_path):
    chemin = sauver_jpeg(tmp_path / "a.jpg", date_originale="2024:05:06 07:08:09")
    entry = {"timestamp": "2030-01-01T00:00:00", "mois": "2030-01", "score": 0.7,
             "clip_emb": [1.0], "face_details": [], "is_portrait": False}
    pc.completer_metadonnees(chemin, entry)
    assert entry["score"] == 0.7 and entry["clip_emb"] == [1.0] and entry["face_details"] == []
    assert entry["mois"] == "2024-05" and entry["orientation"] == 1


def test_entree_recente_non_modifiee(tmp_path):
    chemin = sauver_jpeg(tmp_path / "a.jpg", orientation=6, date_originale="2024:05:06 07:08:09")
    entry = {"timestamp": "2020-01-01T00:00:00", "mois": "2020-01", "orientation": 6, "score": 0.7}
    pc.completer_metadonnees(chemin, entry)
    assert entry["timestamp"].startswith("2020") and entry["score"] == 0.7


# --- Complétion du cache par lots ---------------------------------------------

class MoteurFactice:
    """Remplace les modèles : enregistre les lots reçus, échoue sur les images rouges."""

    def __init__(self):
        self.lots = []

    @staticmethod
    def _verifier(imgs):
        for img in imgs:
            r, g, b = img.getpixel((0, 0))
            if r > 240 and g < 40 and b < 40:  # rouge (à la compression JPEG près)
                raise RuntimeError("image piégée")

    def scores_esthetiques(self, imgs):
        self.lots.append(len(imgs))
        self._verifier(imgs)
        return [img.size[0] / 100 for img in imgs]

    def embeddings_images(self, imgs):
        self._verifier(imgs)
        return [[1.0, 0.0] for _ in imgs]

    def analyser_visages(self, img):
        return [{"emb": [0.0], "area": 0.1, "sharp": 0.5, "pose_eyes": 0.5}]


def test_completer_cache_par_lots(cfg, tmp_path):
    cfg.taille_lot = 2
    images = [sauver_jpeg(tmp_path / "photos" / f"{i}.jpg", taille=(60, 40), orientation=6 if i == 0 else 1)
              for i in range(5)]
    piegee = sauver_jpeg(tmp_path / "photos" / "piege.jpg", couleur=(255, 0, 0))
    moteur = MoteurFactice()
    cache = {}
    pc.completer_cache(images + [piegee], cache, cfg, lambda: moteur)

    assert moteur.lots[:3] == [2, 2, 2]                  # traitement par lots
    assert cache["0.jpg"]["score"] == pytest.approx(0.4)  # image redressée : 40 px de large
    assert cache["1.jpg"]["score"] == pytest.approx(0.6)
    assert all(pc.entree_complete(cache[f"{i}.jpg"], cfg) for i in range(5))
    # L'image fautive est isolée sans faire échouer son lot.
    assert "score" not in cache["piege.jpg"] and not pc.entree_complete(cache["piege.jpg"], cfg)
    assert json.loads(cfg.cache.read_text(encoding="utf-8")) == cache


def test_completer_cache_rien_a_faire(cfg, tmp_path):
    chemin = sauver_jpeg(tmp_path / "photos" / "a.jpg")
    entry = {"timestamp": "2024-01-01T00:00:00", "mois": "2024-01", "orientation": 1, "score": 0.5,
             "clip_emb": [1.0], "is_portrait": False, "face_details": []}
    cache = {"a.jpg": dict(entry)}

    def interdit():
        raise AssertionError("aucun modèle ne doit être chargé")

    pc.completer_cache([chemin], cache, cfg, interdit)
    assert cache["a.jpg"] == entry


def test_fichier_illisible_ignore(cfg, tmp_path, capsys):
    faux = tmp_path / "photos" / "faux.jpg"
    faux.write_text("pas une image")
    cache = {}
    pc.completer_cache([faux], cache, cfg, lambda: MoteurFactice())
    assert "faux.jpg" not in cache
    assert "Erreur sur faux.jpg" in capsys.readouterr().out


def test_progression_sans_terminal(capsys):
    prog = pc.Progression(3, "Test", intervalle_s=0)
    prog.avancer(2)
    prog.avancer(1)
    prog.fermer()
    sortie = capsys.readouterr().out
    assert "Test : 3 photo(s)" in sortie and "[3/3] 100 %" in sortie and "reste" in sortie


# --- Export & planche contact ------------------------------------------------

def _selection(tmp_path):
    a = sauver_jpeg(tmp_path / "photos" / "IMG <1>.jpg")
    b = sauver_jpeg(tmp_path / "photos" / "b.jpg")
    c1 = candidat(str(a), 0.8, datetime(2024, 3, 2, 10))
    c1.path = a
    c1.tags = "sim80_Léa"
    c1.raison = pc.RAISON_CHAMPION
    c1.composantes = {"esthetique": (0.7, 0.45), "nettete": (0.9, 0.25), "cadrage": (0.5, 0.15),
                      "ambiance": (0.4, 0.15), "bonus": [("Léa", 0.1)], "personnes": ["Léa"],
                      "elements": [], "nb_visages": 1, "similarite": 0.8}
    c2 = candidat(str(b), 0.6, datetime(2024, 4, 2, 10))
    c2.path = b
    return [c1, c2]


def test_exporter_et_planche(cfg, tmp_path):
    exportees = pc.exporter(_selection(tmp_path), cfg)
    noms = sorted(p.name for p in cfg.sortie.iterdir())
    assert MARQUEUR_SORTIE in noms and ".gitignore" in noms
    assert [n for _c, n in exportees] == ["2024-03_pic01_0.800_sim80_Léa_IMG <1>.jpg", "2024-04_pic01_0.600_b.jpg"]

    planche = pc.generer_planche(exportees, cfg, nb_candidats=10, nb_images=12)
    texte = planche.read_text(encoding="utf-8")
    assert "Mars 2024" in texte and "Avril 2024" in texte
    assert "IMG%20%3C1%3E.jpg" in texte          # nom de fichier encodé dans l'URL
    assert "IMG &lt;1&gt;.jpg" in texte          # et échappé dans le texte
    assert pc.RAISON_CHAMPION in texte and "Léa +0.100" in texte

    pc.exporter(_selection(tmp_path)[:1], cfg)    # ré-export : le dossier marqué est vidé
    assert len(list(cfg.sortie.glob("2024-*"))) == 1


def test_exporter_refuse_dossier_etranger(cfg, tmp_path):
    cfg.sortie.mkdir()
    (cfg.sortie / "a_garder.txt").write_text("x")
    with pytest.raises(ErreurConfig):
        pc.exporter(_selection(tmp_path), cfg)
    assert (cfg.sortie / "a_garder.txt").exists()


def test_lister_images_exclut_sortie_et_references(cfg, tmp_path):
    sauver_jpeg(tmp_path / "photos" / "a.jpg")
    (tmp_path / "photos" / "sous").mkdir()
    sauver_jpeg(tmp_path / "photos" / "sous" / "b.JPG")
    (tmp_path / "photos" / ".git").mkdir()
    sauver_jpeg(tmp_path / "photos" / ".git" / "c.jpg")
    Image.new("RGB", (4, 4)).save(tmp_path / "photos" / "x.PORTRAIT.ORIGINAL.jpg")
    noms = [p.name for p in pc.lister_images(cfg)]
    assert noms == ["a.jpg", "b.JPG"]
