"""Image reading, cache and export, without any AI model (fake engine)."""

import json
import os
from datetime import datetime

import pytest
from PIL import Image

import photo_curator as pc
from conftest import candidate, save_jpeg
from toml_common import OUTPUT_MARKER, ConfigError


# --- Orientation & metadata ------------------------------------------------------

def test_open_image_straightens(tmp_path):
    path = save_jpeg(tmp_path / "a.jpg", size=(60, 40), orientation=6)
    img = pc.open_image(path)
    assert img.size == (40, 60) and img.mode == "RGB"


def test_metadata_orientation_and_portrait(tmp_path):
    _, o, portrait = pc.read_metadata(save_jpeg(tmp_path / "a.jpg", size=(60, 40), orientation=6))
    assert (o, portrait) == (6, True)
    _, o, portrait = pc.read_metadata(save_jpeg(tmp_path / "b.jpg", size=(60, 40)))
    assert (o, portrait) == (1, False)


def test_capture_date_takes_priority(tmp_path):
    path = save_jpeg(tmp_path / "a.jpg", date_original="2024:05:06 07:08:09",
                     date_modified="2030:01:01 00:00:00")
    assert pc.read_metadata(path)[0] == datetime(2024, 5, 6, 7, 8, 9)


def test_fallback_date(tmp_path):
    path = save_jpeg(tmp_path / "a.jpg", date_modified="2023:02:03 04:05:06")
    assert pc.read_metadata(path)[0] == datetime(2023, 2, 3, 4, 5, 6)
    plain = save_jpeg(tmp_path / "b.jpg")
    os.utime(plain, (1_700_000_000, 1_700_000_000))
    assert pc.read_metadata(plain)[0] == datetime.fromtimestamp(1_700_000_000)


def test_old_rotated_entry_recomputed(tmp_path):
    path = save_jpeg(tmp_path / "a.jpg", size=(60, 40), orientation=6,
                     date_original="2024:05:06 07:08:09", date_modified="2030:01:01 00:00:00")
    entry = {"timestamp": "2030-01-01T00:00:00", "month": "2030-01", "score": 0.7,
             "clip_emb": [1.0], "face_details": [], "is_portrait": False}
    pc.fill_metadata(path, entry)
    assert entry == {"timestamp": "2024-05-06T07:08:09", "month": "2024-05", "orientation": 6, "is_portrait": True}


def test_old_upright_entry_kept(tmp_path):
    path = save_jpeg(tmp_path / "a.jpg", date_original="2024:05:06 07:08:09")
    entry = {"timestamp": "2030-01-01T00:00:00", "month": "2030-01", "score": 0.7,
             "clip_emb": [1.0], "face_details": [], "is_portrait": False}
    pc.fill_metadata(path, entry)
    assert entry["score"] == 0.7 and entry["clip_emb"] == [1.0] and entry["face_details"] == []
    assert entry["month"] == "2024-05" and entry["orientation"] == 1


def test_recent_entry_untouched(tmp_path):
    path = save_jpeg(tmp_path / "a.jpg", orientation=6, date_original="2024:05:06 07:08:09")
    entry = {"timestamp": "2020-01-01T00:00:00", "month": "2020-01", "orientation": 6, "score": 0.7}
    pc.fill_metadata(path, entry)
    assert entry["timestamp"].startswith("2020") and entry["score"] == 0.7


def test_cache_from_earlier_version_upgraded(tmp_path):
    path = tmp_path / "cache.json"
    path.write_text(json.dumps({"a.jpg": {"timestamp": "2024-01-01T00:00:00", "mois": "2024-01", "orientation": 1}}),
                    encoding="utf-8")
    assert pc.load_cache(path) == {"a.jpg": {"timestamp": "2024-01-01T00:00:00", "month": "2024-01", "orientation": 1}}


# --- Batched cache filling --------------------------------------------------------

class FakeEngine:
    """Stands in for the models: records the batches it gets, fails on red images."""

    def __init__(self):
        self.batches = []

    @staticmethod
    def _check(imgs):
        for img in imgs:
            r, g, b = img.getpixel((0, 0))
            if r > 240 and g < 40 and b < 40:  # red (up to JPEG compression)
                raise RuntimeError("trapped image")

    def aesthetic_scores(self, imgs):
        self.batches.append(len(imgs))
        self._check(imgs)
        return [img.size[0] / 100 for img in imgs]

    def image_embeddings(self, imgs):
        self._check(imgs)
        return [[1.0, 0.0] for _ in imgs]

    def analyze_faces(self, img):
        return [{"emb": [0.0], "area": 0.1, "sharp": 0.5, "pose_eyes": 0.5}]


def test_fill_cache_in_batches(cfg, tmp_path):
    cfg.batch_size = 2
    images = [save_jpeg(tmp_path / "photos" / f"{i}.jpg", size=(60, 40), orientation=6 if i == 0 else 1)
              for i in range(5)]
    trapped = save_jpeg(tmp_path / "photos" / "trap.jpg", color=(255, 0, 0))
    engine = FakeEngine()
    cache = {}
    pc.fill_cache(images + [trapped], cache, cfg, lambda: engine)

    assert engine.batches[:3] == [2, 2, 2]                # batched processing
    assert cache["0.jpg"]["score"] == pytest.approx(0.4)  # straightened image: 40 px wide
    assert cache["1.jpg"]["score"] == pytest.approx(0.6)
    assert all(pc.entry_complete(cache[f"{i}.jpg"], cfg) for i in range(5))
    # The faulty image is isolated without failing its batch.
    assert "score" not in cache["trap.jpg"] and not pc.entry_complete(cache["trap.jpg"], cfg)
    assert json.loads(cfg.cache.read_text(encoding="utf-8")) == cache


def test_fill_cache_nothing_to_do(cfg, tmp_path):
    path = save_jpeg(tmp_path / "photos" / "a.jpg")
    entry = {"timestamp": "2024-01-01T00:00:00", "month": "2024-01", "orientation": 1, "score": 0.5,
             "clip_emb": [1.0], "is_portrait": False, "face_details": []}
    cache = {"a.jpg": dict(entry)}

    def forbidden():
        raise AssertionError("no model must be loaded")

    pc.fill_cache([path], cache, cfg, forbidden)
    assert cache["a.jpg"] == entry


def test_unreadable_file_skipped(cfg, tmp_path, capsys):
    fake = tmp_path / "photos" / "fake.jpg"
    fake.write_text("not an image")
    cache = {}
    pc.fill_cache([fake], cache, cfg, lambda: FakeEngine())
    assert "fake.jpg" not in cache
    assert "Error on fake.jpg" in capsys.readouterr().out


def test_progress_without_terminal(capsys):
    prog = pc.Progress(3, "Test", interval_s=0)
    prog.advance(2)
    prog.advance(1)
    prog.close()
    out = capsys.readouterr().out
    assert "Test: 3 photo(s) to process" in out and "[3/3] 100 %" in out and "left" in out


# --- Export & contact sheet ---------------------------------------------------------

def _selection(tmp_path):
    a = save_jpeg(tmp_path / "photos" / "IMG <1>.jpg")
    b = save_jpeg(tmp_path / "photos" / "b.jpg")
    c1 = candidate(str(a), 0.8, datetime(2024, 3, 2, 10))
    c1.path = a
    c1.tags = "sim80_Léa"
    c1.reason = pc.REASON_BEST_OF_EVENT
    c1.components = {"aesthetic": (0.7, 0.45), "sharpness": (0.9, 0.25), "framing": (0.5, 0.15),
                     "mood": (0.4, 0.15), "bonus": [("Léa", 0.1)], "people": ["Léa"],
                     "elements": [], "face_count": 1, "similarity": 0.8}
    c2 = candidate(str(b), 0.6, datetime(2024, 4, 2, 10))
    c2.path = b
    return [c1, c2]


def test_export_and_contact_sheet(cfg, tmp_path):
    exported = pc.export(_selection(tmp_path), cfg)
    names = sorted(p.name for p in cfg.output.iterdir())
    assert OUTPUT_MARKER in names and ".gitignore" in names
    assert [n for _c, n in exported] == ["2024-03_pic01_0.800_sim80_Léa_IMG <1>.jpg", "2024-04_pic01_0.600_b.jpg"]

    sheet = pc.write_contact_sheet(exported, cfg, n_candidates=10, n_images=12)
    assert sheet.name == pc.SHEET_NAME
    text = sheet.read_text(encoding="utf-8")
    assert "March 2024" in text and "April 2024" in text
    assert "IMG%20%3C1%3E.jpg" in text          # file name encoded in the URL
    assert "IMG &lt;1&gt;.jpg" in text          # and escaped in the text
    assert pc.REASON_BEST_OF_EVENT in text and "Léa +0.100" in text
    # Thumbnails are embedded, so the sheet works even when the browser cannot read the folder.
    assert text.count('src="data:image/jpeg;base64,') == 2

    pc.export(_selection(tmp_path)[:1], cfg)    # re-export: the marked folder is emptied
    assert len(list(cfg.output.glob("2024-*"))) == 1


def test_export_refuses_foreign_folder(cfg, tmp_path):
    cfg.output.mkdir()
    (cfg.output / "keep_me.txt").write_text("x")
    with pytest.raises(ConfigError):
        pc.export(_selection(tmp_path), cfg)
    assert (cfg.output / "keep_me.txt").exists()


def test_list_images_excludes_output_and_references(cfg, tmp_path):
    save_jpeg(tmp_path / "photos" / "a.jpg")
    (tmp_path / "photos" / "sub").mkdir()
    save_jpeg(tmp_path / "photos" / "sub" / "b.JPG")
    (tmp_path / "photos" / ".git").mkdir()
    save_jpeg(tmp_path / "photos" / ".git" / "c.jpg")
    Image.new("RGB", (4, 4)).save(tmp_path / "photos" / "x.PORTRAIT.ORIGINAL.jpg")
    names = [p.name for p in pc.list_images(cfg)]
    assert names == ["a.jpg", "b.JPG"]


def test_sheet_thumbnail(tmp_path):
    import base64, io
    uri = pc.sheet_thumbnail(save_jpeg(tmp_path / "a.jpg", size=(2000, 1000), orientation=6))
    img = Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1])))
    assert img.size == (pc.THUMB_SIZE // 2, pc.THUMB_SIZE)   # straightened and downscaled
    (tmp_path / "bad.jpg").write_text("not an image")
    assert pc.sheet_thumbnail(tmp_path / "bad.jpg") is None
