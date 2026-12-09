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
    _, o, portrait, _ = pc.read_metadata(save_jpeg(tmp_path / "a.jpg", size=(60, 40), orientation=6))
    assert (o, portrait) == (6, True)
    _, o, portrait, _ = pc.read_metadata(save_jpeg(tmp_path / "b.jpg", size=(60, 40)))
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
    assert entry == {"timestamp": "2024-05-06T07:08:09", "month": "2024-05", "orientation": 6, "is_portrait": True,
                     "date_source": "exif"}


def test_old_upright_entry_kept(tmp_path):
    path = save_jpeg(tmp_path / "a.jpg", date_original="2024:05:06 07:08:09")
    entry = {"timestamp": "2030-01-01T00:00:00", "month": "2030-01", "score": 0.7,
             "clip_emb": [1.0], "face_details": [], "is_portrait": False}
    pc.fill_metadata(path, entry)
    assert entry["score"] == 0.7 and entry["clip_emb"] == [1.0] and entry["face_details"] == []
    assert entry["month"] == "2024-05" and entry["orientation"] == 1


def test_recent_entry_untouched(tmp_path):
    path = save_jpeg(tmp_path / "a.jpg", orientation=6, date_original="2024:05:06 07:08:09")
    entry = {"timestamp": "2020-01-01T00:00:00", "month": "2020-01", "orientation": 6, "score": 0.7,
             "date_source": "exif"}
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

    assert engine.batches[:3] == [2, 2, 2]                       # batched processing
    assert cache["photos/0.jpg"]["score"] == pytest.approx(0.4)  # straightened image: 40 px wide
    assert cache["photos/1.jpg"]["score"] == pytest.approx(0.6)
    assert all(pc.entry_complete(cache[f"photos/{i}.jpg"], cfg) for i in range(5))
    # The faulty image is isolated without failing its batch.
    assert "score" not in cache["photos/trap.jpg"] and not pc.entry_complete(cache["photos/trap.jpg"], cfg)
    assert pc.load_cache(cfg.cache) == cache


def test_fill_cache_nothing_to_do(cfg, tmp_path):
    path = save_jpeg(tmp_path / "photos" / "a.jpg")
    entry = {"timestamp": "2024-01-01T00:00:00", "month": "2024-01", "orientation": 1, "score": 0.5,
             "clip_emb": [1.0], "is_portrait": False, "face_details": [], "date_source": "exif"}
    cache = {"photos/a.jpg": dict(entry)}

    def forbidden():
        raise AssertionError("no model must be loaded")

    pc.fill_cache([path], cache, cfg, forbidden)
    assert cache["photos/a.jpg"] == entry


def test_unreadable_file_skipped(cfg, tmp_path, capsys):
    fake = tmp_path / "photos" / "fake.jpg"
    fake.write_text("not an image")
    cache = {}
    pc.fill_cache([fake], cache, cfg, lambda: FakeEngine())
    assert "fake.jpg" not in cache
    assert "Error on fake.jpg" in capsys.readouterr().out


def test_progress_without_terminal(capsys):
    prog = pc.Progress(3, "Test", interval_s=0, heartbeat_s=60)
    prog.status("CLIP")
    prog.advance(2)
    prog.advance(1)
    prog.close()
    out = capsys.readouterr().out
    assert "Test: 3 photo(s) to process" in out
    assert "[2/3]  67 % | elapsed 0min00 | ~0min00 left | CLIP" in out
    assert "[3/3] 100 % | elapsed" in out and out.rstrip().endswith("elapsed 0min00")  # done: no ETA, no activity


def test_progress_heartbeat_while_nothing_finishes(capsys):
    import time
    prog = pc.Progress(10, "Test", interval_s=0.05, heartbeat_s=0.02)
    prog.status("loading models")
    time.sleep(0.3)
    prog.close()
    lines = capsys.readouterr().out.splitlines()
    beats = [l for l in lines if l.startswith("[0/10]")]
    assert len(beats) >= 3 and beats[-1].endswith("| loading models")
    assert all("left" not in l for l in beats)  # no ETA before the first photo


def test_eta_ignores_model_loading(monkeypatch, capsys):
    clock = [1000.0]
    monkeypatch.setattr(pc.time, "monotonic", lambda: clock[0])
    prog = pc.Progress(4, "Test", interval_s=0, heartbeat_s=60)
    prog.status("loading models")
    clock[0] += 300                    # 5 min of model download
    prog.status("CLIP")
    clock[0] += 10                     # then 10 s per photo
    prog.advance(1)
    prog.close()
    assert "[1/4]  25 % | elapsed 5min10 | ~0min30 left | CLIP" in capsys.readouterr().out


def test_fill_cache_reports_activity(cfg, tmp_path):
    images = [save_jpeg(tmp_path / "photos" / f"{i}.jpg") for i in range(3)]

    class Engine(FakeEngine):
        def __init__(self):
            super().__init__()
            self.loaded, self.report = None, print

        def preload(self, aesthetic, clip, faces):
            self.loaded = (aesthetic, clip, faces)

    statuses = []
    original = pc.Progress.status
    engine = Engine()
    pc.Progress.status = lambda self, a: (statuses.append(a), original(self, a))
    try:
        pc.fill_cache(images, {}, cfg, lambda: engine)
    finally:
        pc.Progress.status = original
    assert engine.loaded == (True, True, cfg.faces_enabled)
    assert statuses[0] == "loading models" and "aesthetic score" in statuses and "CLIP" in statuses
    if cfg.faces_enabled:
        assert "faces 3/3" in statuses
    assert engine.report is print  # restored after the run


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


# --- Cache keys, format and safety -----------------------------------------------------

def test_same_name_in_two_folders(cfg, tmp_path):
    for year in ("2023", "2024"):
        (tmp_path / "photos" / year).mkdir()
    save_jpeg(tmp_path / "photos/2023/IMG_0001.jpg", size=(60, 40), date_original="2023:06:01 10:00:00")
    save_jpeg(tmp_path / "photos/2024/IMG_0001.jpg", size=(90, 40), date_original="2024:08:01 10:00:00")
    cache = {}
    pc.fill_cache(pc.list_images(cfg), cache, cfg, lambda: FakeEngine())
    assert cache["photos/2023/IMG_0001.jpg"]["timestamp"].startswith("2023")
    assert cache["photos/2024/IMG_0001.jpg"]["timestamp"].startswith("2024")
    assert cache["photos/2023/IMG_0001.jpg"]["score"] == pytest.approx(0.6)
    assert cache["photos/2024/IMG_0001.jpg"]["score"] == pytest.approx(0.9)


def test_old_name_keys_migrated(cfg, tmp_path):
    (tmp_path / "photos" / "a").mkdir()
    (tmp_path / "photos" / "b").mkdir()
    unique = save_jpeg(tmp_path / "photos/a/unique.jpg")
    twins = [save_jpeg(tmp_path / f"photos/{d}/twin.jpg") for d in "ab"]
    cache = {"unique.jpg": {"score": 0.5}, "twin.jpg": {"score": 0.7}, "elsewhere.jpg": {"score": 0.1}}
    assert pc.migrate_cache_keys(cache, [unique, *twins], cfg) == 1
    # Unique name: moved. Shared name: cannot be attributed, dropped. Other photos: untouched.
    assert cache == {"photos/a/unique.jpg": {"score": 0.5}, "elsewhere.jpg": {"score": 0.1}}


def test_cache_compact_format(tmp_path):
    path = tmp_path / "cache.json"
    emb = [0.0123, -0.0456, 0.5, 1.0]
    cache = {"a.jpg": {"score": 0.5, "clip_emb": emb, "face_details": [{"emb": emb, "area": 0.1}]}}
    pc.save_cache(path, cache)
    text = path.read_text(encoding="utf-8")
    assert '"clip_emb":"f16:' in text and "\n" not in text
    back = pc.load_cache(path)
    assert back["a.jpg"]["clip_emb"] == pytest.approx(emb, abs=1e-3)
    assert back["a.jpg"]["face_details"][0]["emb"] == pytest.approx(emb, abs=1e-3)
    assert cache["a.jpg"]["clip_emb"] == emb  # the cache in memory is not modified


def test_cache_with_float_lists_still_read(tmp_path):
    path = tmp_path / "cache.json"
    path.write_text(json.dumps({"a.jpg": {"clip_emb": [0.1, 0.2]}}), encoding="utf-8")
    assert pc.load_cache(path) == {"a.jpg": {"clip_emb": [0.1, 0.2]}}


def test_corrupt_cache_kept_as_backup(tmp_path, capsys):
    path = tmp_path / "cache.json"
    path.write_text('{"a.jpg": {"score"', encoding="utf-8")
    assert pc.load_cache(path) == {}
    assert not path.exists() and (tmp_path / "cache.json.bak").read_text() == '{"a.jpg": {"score"'
    assert "cache.json.bak" in capsys.readouterr().out


# --- Dates from file names ------------------------------------------------------------

@pytest.mark.parametrize("name, expected", [
    ("PXL_20240512_153012345", (datetime(2024, 5, 12, 15, 30, 12), True)),
    ("IMG_20240512_153012", (datetime(2024, 5, 12, 15, 30, 12), True)),
    ("Screenshot_2024-05-12-15-30-12", (datetime(2024, 5, 12, 15, 30, 12), True)),
    ("2024-05-12 15.30.12", (datetime(2024, 5, 12, 15, 30, 12), True)),
    ("IMG-20240512-WA0001", (datetime(2024, 5, 12), False)),
    ("IMG_1234", None),
    ("DSC_2013", None),
    ("scan_20241399", None),        # not a valid date
    ("photo_123420240512", None),   # digits glued to the date
])
def test_date_from_name(name, expected):
    assert pc.date_from_name(name) == expected


def test_metadata_date_from_name(tmp_path):
    path = save_jpeg(tmp_path / "IMG-20240512-WA0001.jpg")
    os.utime(path, (1_700_000_000, 1_700_000_000))  # file copied later
    dt, _, _, source = pc.read_metadata(path)
    assert (dt, source) == (datetime(2024, 5, 12, 12), "name")
    same_day = datetime(2024, 5, 12, 18, 45).timestamp()
    os.utime(path, (same_day, same_day))             # file date of the same day: its time is kept
    assert pc.read_metadata(path)[0] == datetime(2024, 5, 12, 18, 45)
    assert pc.read_metadata(save_jpeg(tmp_path / "x.jpg"))[3] == "file"
    assert pc.read_metadata(save_jpeg(tmp_path / "y.jpg", date_original="2020:01:02 03:04:05"))[3] == "exif"


def test_entry_without_date_source_refreshed(tmp_path):
    path = save_jpeg(tmp_path / "IMG-20240512-WA0001.jpg")
    entry = {"timestamp": "2030-01-01T00:00:00", "month": "2030-01", "orientation": 1, "score": 0.7}
    pc.fill_metadata(path, entry)
    assert entry["month"] == "2024-05" and entry["date_source"] == "name" and entry["score"] == 0.7


def test_eta_counts_down_inside_a_batch(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(pc.time, "monotonic", lambda: clock[0])
    prog = pc.Progress(64, "Test", interval_s=1e9, heartbeat_s=60, chunk=16)
    prog.status("CLIP")
    clock[0] = 32.0
    prog.advance(16)                       # 2 s per photo, 48 photos left
    assert prog.time_left(32.0) == 96.0
    assert prog.time_left(42.0) == 86.0    # counts down while the next batch runs
    assert prog.time_left(200.0) == 64.0   # a slow batch: never below the batches after it
    prog.close()


def test_progress_moves_photo_by_photo_during_faces(cfg, tmp_path):
    if not cfg.faces_enabled:
        pytest.skip("faces disabled in the test config")
    images = [save_jpeg(tmp_path / "photos" / f"{i}.jpg") for i in range(4)]
    seen = []
    original = pc.Progress.advance
    pc.Progress.advance = lambda self, k=1: (seen.append(k), original(self, k))
    try:
        pc.fill_cache(images, {}, cfg, FakeEngine)
    finally:
        pc.Progress.advance = original
    assert [k for k in seen if k] == [1, 1, 1, 1]


def test_batch_failure_is_reported_then_retried_one_by_one():
    messages = []

    def compute(imgs):
        if len(imgs) > 1:
            raise RuntimeError("CUDA out of memory\ndetails")
        return [1.0]
    items = [(pc.Path(f"{i}.jpg"), {}, None) for i in range(3)]
    assert pc._robust_compute("CLIP", items, compute, messages.append) == [1.0, 1.0, 1.0]
    assert messages == ["CLIP: the batch of 3 photos failed (CUDA out of memory), "
                        "retrying photo by photo (slower; lower batch_size if this repeats)"]
