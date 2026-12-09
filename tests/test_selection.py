from datetime import datetime, timedelta

import pytest

import photo_curator as pc
from conftest import candidate, vector


# --- Scoring --------------------------------------------------------------------

def test_weights_unchanged_with_face(cfg):
    assert pc.effective_weights(cfg, True) == (cfg.weight_aesthetic, cfg.weight_face_sharpness,
                                               cfg.weight_framing_eyes, cfg.weight_mood)


def test_weights_redistributed_without_face(cfg):
    wa, ws, wf, wm = pc.effective_weights(cfg, False)
    assert ws == wf == 0.0
    total = cfg.weight_aesthetic + cfg.weight_face_sharpness + cfg.weight_framing_eyes + cfg.weight_mood
    assert wa + wm == pytest.approx(total)
    # Proportional redistribution: the aesthetics / mood ratio is kept.
    assert wa / wm == pytest.approx(cfg.weight_aesthetic / cfg.weight_mood)


def test_weights_redistributed_zero_base(cfg):
    cfg.weight_aesthetic = cfg.weight_mood = 0.0
    wa, _, _, wm = pc.effective_weights(cfg, False)
    assert wa == wm == pytest.approx((cfg.weight_face_sharpness + cfg.weight_framing_eyes) / 2)


@pytest.mark.parametrize("found, mode, expected", [
    ({"a": True, "b": False}, "any", True),
    ({"a": True, "b": False}, "all", False),
    ({"a": True, "b": True}, "all", True),
    ({"a": False, "b": False}, "any", False),
])
def test_required_filter(found, mode, expected):
    assert pc.required_filter(found, ["a", "b"], mode) is expected


def test_filter_without_required():
    assert pc.required_filter({"a": False}, [], "all")


def test_clean_tag():
    assert pc.clean_tag("Léa & Tom") == "Léa-Tom"
    assert pc.clean_tag("!!!") == "x"


def _entry(**extra):
    return {"clip_emb": vector(1.0).tolist(), "score": 0.5, "month": "2024-01",
            "timestamp": "2024-01-02T10:00:00", "is_portrait": False, **extra}


def test_scorer_without_face_or_element(cfg):
    cfg.faces_enabled = False
    scorer = pc.Scorer(cfg, vector(1.0))
    c = scorer.evaluate(pc.Path("a.jpg"), _entry())
    wa, _, _, wm = pc.effective_weights(cfg, False)
    mood = min(1.0, (1.0 + cfg.mood_offset) / cfg.mood_amplitude)
    assert c.score == pytest.approx(wa * 0.5 + wm * mood)
    assert c.components["sharpness"] is None and c.components["bonus"] == []


def test_scorer_required_element_rejects(cfg):
    cfg.faces_enabled = False
    cfg.elements_enabled = True
    cfg.elements = [pc.ElementTarget("sea", ["sea"], 0.5, True, 0.0, vector(0.0, 1.0))]
    scorer = pc.Scorer(cfg, vector(1.0))
    assert scorer.evaluate(pc.Path("a.jpg"), _entry()) is None
    assert scorer.rejections[pc.REJECT_ELEMENTS] == 1


# --- Selection ------------------------------------------------------------------

@pytest.fixture
def cfg_sel(cfg):
    cfg.target_photo_count = 3
    cfg.monthly_guide = 999
    cfg.sparse_month_threshold = 0
    cfg.max_portrait_ratio = 1.0
    cfg.event_gap_hours = 2.0
    cfg.min_gap_minutes = 0.0
    cfg.clip_similarity_threshold = 0.95
    return cfg


def test_best_of_each_event_first(cfg_sel, make_candidates):
    # Event 1: three excellent photos 1 min apart; then two average events.
    cands = make_candidates([0.9, 0.89, 0.88, 0.5, 0.4])
    start = datetime(2024, 1, 1, 12)
    for i, c in enumerate(cands):
        c.dt = start + (timedelta(minutes=i) if i < 3 else timedelta(days=i))
    picked = pc.select(cands, cfg_sel)
    assert {c.path.name for c in picked} == {"img000.jpg", "img003.jpg", "img004.jpg"}
    assert all(c.reason == pc.REASON_BEST_OF_EVENT for c in picked)
    sizes = {c.path.name: c.event_size for c in picked}
    assert sizes == {"img000.jpg": 3, "img003.jpg": 1, "img004.jpg": 1}


def test_fills_up_from_reserve(cfg_sel, make_candidates):
    cands = make_candidates([0.9, 0.8, 0.7, 0.6], step=timedelta(minutes=5))  # a single event
    picked = pc.select(cands, cfg_sel)
    assert len(picked) == 3
    assert [c.reason for c in picked].count(pc.REASON_BEST_OF_EVENT) == 1
    assert [c.reason for c in picked].count(pc.REASON_EXTRA) == 2
    assert picked == sorted(picked, key=lambda c: c.dt)


def test_burst_filter(cfg_sel, make_candidates):
    cfg_sel.min_gap_minutes = 10
    cands = make_candidates([0.9, 0.8, 0.7], step=timedelta(minutes=3))
    assert len(pc.select(cands, cfg_sel)) == 1


def test_clip_duplicate_filter(cfg_sel, make_candidates):
    cands = make_candidates([0.9, 0.8, 0.7])
    for c in cands:
        c.emb = vector(1.0)
    assert len(pc.select(cands, cfg_sel)) == 1


def test_portrait_ratio_then_filler(cfg_sel, make_candidates):
    cfg_sel.max_portrait_ratio = 0.3  # ceil(3 × 0.3) = at most 1 vertical
    cands = make_candidates([0.9, 0.8, 0.7, 0.6], portraits=[True, True, True, False])
    picked = pc.select(cands, cfg_sel)
    assert len(picked) == 3
    reasons = {c.path.name: c.reason for c in picked}
    assert reasons["img000.jpg"] == pc.REASON_BEST_OF_EVENT
    assert reasons["img003.jpg"] == pc.REASON_BEST_OF_EVENT
    assert reasons["img001.jpg"] == pc.REASON_FILLER


def test_monthly_guide(cfg_sel):
    cfg_sel.monthly_guide = 2
    cfg_sel.month_overload_penalty = 0.1
    cfg_sel.sparse_month_threshold = 1
    cfg_sel.sparse_month_bonus = 0.05
    c = candidate("a.jpg", 1.0, datetime(2024, 1, 1))
    count = {"2024-01": 0}
    assert pc.score_with_monthly_guide(c, count, cfg_sel) == pytest.approx(1.05)
    count["2024-01"] = 1
    assert pc.score_with_monthly_guide(c, count, cfg_sel) == pytest.approx(1.0)
    count["2024-01"] = 3
    assert pc.score_with_monthly_guide(c, count, cfg_sel) == pytest.approx(0.8)


def test_month_adjustment_recorded(cfg_sel, make_candidates):
    cfg_sel.sparse_month_threshold = 1
    cfg_sel.sparse_month_bonus = 0.05
    picked = pc.select(make_candidates([0.9]), cfg_sel)
    assert picked[0].month_adjustment == pytest.approx(0.05)


def test_empty_selection(cfg_sel):
    assert pc.select([], cfg_sel) == []


def test_exclude_faces(cfg):
    cfg.exclude_faces = True
    cfg.people = []
    scorer = pc.Scorer(cfg, vector(1.0))
    face = {"emb": [0.0], "sharp": 0.5, "pose_eyes": 0.5}
    far = _entry(face_details=[dict(face, area=cfg.min_face_size / 2)])
    close = _entry(face_details=[dict(face, area=cfg.min_face_size * 2)])
    assert scorer.evaluate(pc.Path("a.jpg"), far) is not None
    assert scorer.evaluate(pc.Path("b.jpg"), close) is None
    assert scorer.rejections[pc.REJECT_FACES] == 1


def test_exclude_faces_incompatible_with_required(profile):
    with pytest.raises(pc.ConfigError, match="exclude_faces"):
        pc.load_config(profile(
            '[face_recognition]\nenabled = true\nexclude_faces = true\n'
            'targets = [{ name = "x", reference_dir = "ref", required = true }]\n'))


def test_mood_without_negative_prompt_uses_neutral_reference(cfg):
    class Encoder:
        def __init__(self):
            self.calls = []

        def encode_texts(self, texts):
            self.calls.append(list(texts))
            return vector(1.0) if texts == cfg.positive_prompts else vector(0.0, 1.0)

    cfg.negative_prompts = []
    enc = Encoder()
    pc.mood_vector(cfg, enc)
    assert enc.calls[-1] == pc.NEUTRAL_PROMPTS
