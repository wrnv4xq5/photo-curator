from datetime import datetime, timedelta

import pytest

import photo_curator as pc
from conftest import candidat, vecteur


# --- Score --------------------------------------------------------------------

def test_poids_inchanges_avec_visage(cfg):
    assert pc.poids_effectifs(cfg, True) == (cfg.poids_esthetique, cfg.poids_nettete_visage,
                                             cfg.poids_cadrage_yeux, cfg.poids_ambiance)


def test_poids_redistribues_sans_visage(cfg):
    pe, pn, pc_, pa = pc.poids_effectifs(cfg, False)
    assert pn == pc_ == 0.0
    total = cfg.poids_esthetique + cfg.poids_nettete_visage + cfg.poids_cadrage_yeux + cfg.poids_ambiance
    assert pe + pa == pytest.approx(total)
    # Redistribution proportionnelle : le rapport esthétique / ambiance est conservé.
    assert pe / pa == pytest.approx(cfg.poids_esthetique / cfg.poids_ambiance)


def test_poids_redistribues_base_nulle(cfg):
    cfg.poids_esthetique = cfg.poids_ambiance = 0.0
    pe, _, _, pa = pc.poids_effectifs(cfg, False)
    assert pe == pa == pytest.approx((cfg.poids_nettete_visage + cfg.poids_cadrage_yeux) / 2)


@pytest.mark.parametrize("trouves, mode, attendu", [
    ({"a": True, "b": False}, "au_moins_un", True),
    ({"a": True, "b": False}, "tous", False),
    ({"a": True, "b": True}, "tous", True),
    ({"a": False, "b": False}, "au_moins_un", False),
])
def test_filtre_obligatoire(trouves, mode, attendu):
    assert pc.filtre_obligatoire(trouves, ["a", "b"], mode) is attendu


def test_filtre_sans_obligatoire():
    assert pc.filtre_obligatoire({"a": False}, [], "tous")


def test_nettoyer_tag():
    assert pc.nettoyer_tag("Léa & Tom") == "Léa-Tom"
    assert pc.nettoyer_tag("!!!") == "x"


def test_evaluateur_sans_visage_ni_element(cfg):
    cfg.visages_actifs = False
    ev = pc.Evaluateur(cfg, vecteur(1.0))
    entry = {"clip_emb": vecteur(1.0).tolist(), "score": 0.5, "mois": "2024-01",
             "timestamp": "2024-01-02T10:00:00", "is_portrait": False}
    c = ev.evaluer(pc.Path("a.jpg"), entry)
    pe, _, _, pa = pc.poids_effectifs(cfg, False)
    ambiance = min(1.0, (1.0 + cfg.ambiance_decalage) / cfg.ambiance_amplitude)
    assert c.score == pytest.approx(pe * 0.5 + pa * ambiance)
    assert c.composantes["nettete"] is None and c.composantes["bonus"] == []


def test_evaluateur_element_obligatoire_rejette(cfg):
    cfg.visages_actifs = False
    cfg.elements_actifs = True
    cfg.elements = [pc.CibleElement("mer", ["sea"], 0.5, True, 0.0, vecteur(0.0, 1.0))]
    ev = pc.Evaluateur(cfg, vecteur(1.0))
    entry = {"clip_emb": vecteur(1.0).tolist(), "score": 0.5, "mois": "2024-01",
             "timestamp": "2024-01-02T10:00:00", "is_portrait": False}
    assert ev.evaluer(pc.Path("a.jpg"), entry) is None
    assert ev.rejets["éléments obligatoires absents"] == 1


# --- Sélection ----------------------------------------------------------------

@pytest.fixture
def cfg_sel(cfg):
    cfg.cible_photos_total = 3
    cfg.guide_par_mois = 999
    cfg.seuil_mois_creux = 0
    cfg.max_ratio_portrait = 1.0
    cfg.seuil_evenement_heures = 2.0
    cfg.ecart_minutes_min = 0.0
    cfg.seuil_similarite_clip = 0.95
    return cfg


def test_un_champion_par_evenement_d_abord(cfg_sel, fabrique_candidats):
    # Événement 1 : trois excellentes photos à 1 min d'intervalle ; puis deux événements moyens.
    cands = fabrique_candidats([0.9, 0.89, 0.88, 0.5, 0.4])
    debut = datetime(2024, 1, 1, 12)
    for i, c in enumerate(cands):
        c.dt = debut + (timedelta(minutes=i) if i < 3 else timedelta(days=i))
    choix = pc.selectionner(cands, cfg_sel)
    assert {c.path.name for c in choix} == {"img000.jpg", "img003.jpg", "img004.jpg"}
    assert all(c.raison == pc.RAISON_CHAMPION for c in choix)
    taille = {c.path.name: c.taille_evenement for c in choix}
    assert taille == {"img000.jpg": 3, "img003.jpg": 1, "img004.jpg": 1}


def test_complete_avec_la_reserve(cfg_sel, fabrique_candidats):
    cands = fabrique_candidats([0.9, 0.8, 0.7, 0.6], pas=timedelta(minutes=5))  # un seul événement
    choix = pc.selectionner(cands, cfg_sel)
    assert len(choix) == 3
    assert [c.raison for c in choix].count(pc.RAISON_CHAMPION) == 1
    assert [c.raison for c in choix].count(pc.RAISON_RESERVE) == 2
    assert choix == sorted(choix, key=lambda c: c.dt)


def test_anti_rafale(cfg_sel, fabrique_candidats):
    cfg_sel.ecart_minutes_min = 10
    cands = fabrique_candidats([0.9, 0.8, 0.7], pas=timedelta(minutes=3))
    assert len(pc.selectionner(cands, cfg_sel)) == 1


def test_anti_doublon_clip(cfg_sel, fabrique_candidats):
    cands = fabrique_candidats([0.9, 0.8, 0.7])
    for c in cands:
        c.emb = vecteur(1.0)
    assert len(pc.selectionner(cands, cfg_sel)) == 1


def test_ratio_portrait_puis_complement(cfg_sel, fabrique_candidats):
    cfg_sel.max_ratio_portrait = 0.3  # ceil(3 × 0.3) = au plus 1 verticale
    cands = fabrique_candidats([0.9, 0.8, 0.7, 0.6], portraits=[True, True, True, False])
    choix = pc.selectionner(cands, cfg_sel)
    assert len(choix) == 3
    raisons = {c.path.name: c.raison for c in choix}
    assert raisons["img000.jpg"] == pc.RAISON_CHAMPION
    assert raisons["img003.jpg"] == pc.RAISON_CHAMPION
    assert raisons["img001.jpg"] == pc.RAISON_COMPLEMENT


def test_guide_mensuel(cfg_sel):
    cfg_sel.guide_par_mois = 2
    cfg_sel.penalite_surcharge_mois = 0.1
    cfg_sel.seuil_mois_creux = 1
    cfg_sel.bonus_mois_creux = 0.05
    c = candidat("a.jpg", 1.0, datetime(2024, 1, 1))
    compteur = {"2024-01": 0}
    assert pc.score_effectif_avec_guide_mensuel(c, compteur, cfg_sel) == pytest.approx(1.05)
    compteur["2024-01"] = 1
    assert pc.score_effectif_avec_guide_mensuel(c, compteur, cfg_sel) == pytest.approx(1.0)
    compteur["2024-01"] = 3
    assert pc.score_effectif_avec_guide_mensuel(c, compteur, cfg_sel) == pytest.approx(0.8)


def test_ajustement_mois_enregistre(cfg_sel, fabrique_candidats):
    cfg_sel.seuil_mois_creux = 1
    cfg_sel.bonus_mois_creux = 0.05
    choix = pc.selectionner(fabrique_candidats([0.9]), cfg_sel)
    assert choix[0].ajustement_mois == pytest.approx(0.05)


def test_selection_vide(cfg_sel):
    assert pc.selectionner([], cfg_sel) == []


def test_exclure_visages(cfg):
    cfg.exclure_visages = True
    cfg.personnes = []
    ev = pc.Evaluateur(cfg, vecteur(1.0))
    base = {"clip_emb": vecteur(1.0).tolist(), "score": 0.5, "mois": "2024-01",
            "timestamp": "2024-01-02T10:00:00", "is_portrait": False}
    visage = {"emb": [0.0], "sharp": 0.5, "pose_eyes": 0.5}
    lointain = dict(base, face_details=[dict(visage, area=cfg.taille_min_visage / 2)])
    proche = dict(base, face_details=[dict(visage, area=cfg.taille_min_visage * 2)])
    assert ev.evaluer(pc.Path("a.jpg"), lointain) is not None
    assert ev.evaluer(pc.Path("b.jpg"), proche) is None
    assert ev.rejets["visages présents (exclusion)"] == 1


def test_exclure_visages_incompatible_avec_obligatoires(profil):
    with pytest.raises(pc.ErreurConfig, match="exclure_visages"):
        pc.charger_config(profil(
            '[reconnaissance_visages]\nactiver = true\nexclure_visages = true\n'
            'cibles = [{ nom = "x", dossier_modeles = "ref", obligatoire = true }]\n'))


def test_ambiance_sans_prompt_negatif_utilise_reference_neutre(cfg):
    class Encodeur:
        def __init__(self):
            self.appels = []

        def encoder_textes(self, textes):
            self.appels.append(list(textes))
            return vecteur(1.0) if textes == cfg.prompts_positifs else vecteur(0.0, 1.0)

    cfg.prompts_negatifs = []
    enc = Encodeur()
    pc.vecteur_ambiance(cfg, enc)
    assert enc.appels[-1] == pc.PROMPTS_NEUTRES
