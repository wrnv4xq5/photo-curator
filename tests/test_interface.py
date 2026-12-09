"""Interface: TOML writing, locales, file browser, and independence from numpy / Pillow."""

import re
import subprocess
import sys
import time

import pytest

import interface
from conftest import REPO_CONFIG, ROOT
from toml_common import read_toml, tomllib, uses_legacy_names


def _subset(expected, got, path=""):
    """Every value of `expected` is found in `got` (added defaults are tolerated)."""
    if isinstance(expected, dict):
        for k, v in expected.items():
            assert k in got, f"lost key: {path}{k}"
            _subset(v, got[k], f"{path}{k}.")
    elif isinstance(expected, list) and expected and isinstance(expected[0], dict):
        assert len(expected) == len(got), path
        for a, o in zip(expected, got):
            _subset(a, o, path)
    else:
        assert expected == got, f"{path}: {expected!r} != {got!r}"


def test_repo_toml_round_trip():
    data = read_toml(REPO_CONFIG)
    reread = tomllib.loads(interface.generate_toml(data))
    _subset(data, reread)
    assert reread["models"]["batch_size"] == 16


def test_unknown_keys_and_sections_kept():
    data = read_toml(REPO_CONFIG)
    data["album"]["my_key"] = "value"
    data["my_section"] = {"x": 1}
    reread = tomllib.loads(interface.generate_toml(data))
    assert reread["album"]["my_key"] == "value" and reread["my_section"] == {"x": 1}


def test_special_values():
    assert interface.toml_value(1, "float") == "1.0"
    assert interface.toml_value('a "b"') == '"a \\"b\\""'
    assert tomllib.loads(f'{interface.toml_key("é t")} = 1') == {"é t": 1}
    assert interface.toml_key("simple_key") == "simple_key"


def test_toml_comment_with_presets_in_english():
    text = interface.generate_toml(read_toml(REPO_CONFIG))
    assert "0.9 lenient · 0.85 balanced · 0.8 strict" in text
    assert not re.search(r"[éèàùçê]", text)


def test_legacy_profile_saved_in_english(tmp_path):
    old = tmp_path / "old.toml"
    old.write_text('[chemins]\nsortie = "album"\n[album]\ncible_photos_total = 7\n'
                   '[reconnaissance_visages]\nmode_obligatoires = "tous"\n', encoding="utf-8")
    new = tmp_path / "new.toml"
    new.write_text(interface.generate_toml(read_toml(old)), encoding="utf-8")
    assert not uses_legacy_names(new)
    data = read_toml(new)
    assert data["paths"]["output"] == "album" and data["album"]["target_photo_count"] == 7
    assert data["face_recognition"]["required_mode"] == "all"


def test_output_dir_and_legacy_contact_sheet(tmp_path):
    p = tmp_path / "p.toml"
    p.write_text('[paths]\noutput = "album"\n', encoding="utf-8")
    folder = (tmp_path / "album").resolve()
    assert interface.output_dir(p) == folder
    assert interface.contact_sheet(p).name == "contact_sheet.html"
    folder.mkdir()
    (folder / "planche.html").write_text("")
    assert interface.contact_sheet(p).name == "planche.html"


def test_interface_without_numpy_or_pillow():
    code = ("import sys; sys.modules['numpy'] = None; sys.modules['PIL'] = None; "
            "import interface; print(len(interface.SCHEMA))")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# --- Locales -------------------------------------------------------------------------

def _keys(d, prefix=""):
    return {prefix + k for k in d}


def test_locales_have_the_same_keys():
    locales = interface.load_locales()
    assert set(locales) == set(interface.LANGUAGES)
    en, fr = locales["en"], locales["fr"]
    for group in ("ui", "presets", "options", "sections", "fields"):
        assert set(en[group]) == set(fr[group]), group
    for path, text in en["fields"].items():
        assert set(text) == set(fr["fields"][path]), path


def test_every_schema_entry_has_texts():
    for lang, loc in interface.load_locales().items():
        for sec in interface.SCHEMA:
            assert loc["sections"][sec["id"]].get("title"), (lang, sec["id"])
            for fd in sec["fields"]:
                assert loc["fields"][f'{sec["id"]}.{fd["key"]}'].get("label"), (lang, sec["id"], fd["key"])
                for sub in fd.get("fields", []):
                    assert loc["fields"][f'{sec["id"]}.{fd["key"]}.{sub["key"]}'].get("label"), (lang, sub["key"])
                for _, preset in fd.get("presets", []):
                    assert preset in loc["presets"], (lang, preset)
                for option in fd.get("options", []):
                    assert option in loc["options"], (lang, option)


def test_ui_keys_used_by_the_page_exist():
    ui = interface.load_locales()["en"]["ui"]
    html = interface.PAGE.read_text(encoding="utf-8")
    used = set(re.findall(r'data-i18n(?:-title|-placeholder|-aria)?="([a-z_]+\.[a-z_]+)"', html))
    used |= set(re.findall(r'\bt\(\s*"([a-z_]+\.[a-z_]+)"', html))
    missing = {k for k in used if k not in ui and f"{k}_one" not in ui}
    assert not missing


def test_placeholders_match_between_languages():
    locales = interface.load_locales()
    for key, text in locales["en"]["ui"].items():
        assert set(re.findall(r"\{\w+\}", text)) == set(re.findall(r"\{\w+\}", locales["fr"]["ui"][key])), key


# --- File browser ----------------------------------------------------------------------

def test_browse_relative_to_profile(tmp_path, monkeypatch):
    monkeypatch.setattr(interface, "ROOT", tmp_path)
    (tmp_path / "p.toml").write_text("", encoding="utf-8")
    photos = tmp_path / "photos"
    (photos / "2024").mkdir(parents=True)
    (photos / ".cache").mkdir()
    (photos / "a.jpg").write_bytes(b"")
    (photos / "b.JPEG").write_bytes(b"")
    (photos / "notes.txt").write_text("x", encoding="utf-8")
    r = interface.browse("photos", "p.toml")
    assert r["folder"] == str(photos.resolve())
    assert r["value"] == "photos" and r["dirs"] == ["2024"] and r["photos"] == 2
    assert r["files"] == []
    assert interface.browse("photos", "p.toml", hidden=True)["dirs"] == [".cache", "2024"]
    assert interface.browse(".", "p.toml")["value"] == "."


def test_browse_missing_path_and_files(tmp_path, monkeypatch):
    monkeypatch.setattr(interface, "ROOT", tmp_path)
    (tmp_path / "p.toml").write_text("", encoding="utf-8")
    (tmp_path / "scores.json").write_text("{}", encoding="utf-8")
    r = interface.browse("album/output", "p.toml")
    assert r["folder"] == str(tmp_path.resolve()) and r["name"] == "output"
    r = interface.browse("scores.json", "p.toml", ext=".json")
    assert r["name"] == "scores.json" and r["files"] == ["scores.json"]


def test_path_value_outside_profile_is_absolute(tmp_path):
    base = tmp_path / "profile"
    assert interface.path_value(base / "a" / "b", base) == "a/b"
    assert interface.path_value(tmp_path / "elsewhere", base) == str(tmp_path / "elsewhere")
    assert interface.path_value(tmp_path / "x", None) == str(tmp_path / "x")


def test_path_info(tmp_path, monkeypatch):
    monkeypatch.setattr(interface, "ROOT", tmp_path)
    (tmp_path / "p.toml").write_text("", encoding="utf-8")
    (tmp_path / "photos" / "2024").mkdir(parents=True)
    (tmp_path / "photos" / ".git").mkdir()
    for f in ("photos/a.jpg", "photos/2024/b.png", "photos/.git/c.jpg", "photos/2024/d.txt"):
        (tmp_path / f).write_bytes(b"")
    e = interface.path_info("photos", "p.toml")
    assert e["exists"] and e["is_dir"] and e["photos"] == 2 and e["complete"]
    e = interface.path_info("missing", "p.toml")
    assert not e["exists"] and e["photos"] is None


# --- Stop button ------------------------------------------------------------------------

@pytest.mark.skipif(sys.platform.startswith("win"), reason="POSIX signals")
def test_stop_lets_the_script_save(monkeypatch):
    code = ("import signal, sys, time\n"
            "def stop(*_):\n"
            "    print('saved', flush=True); sys.exit(130)\n"
            "signal.signal(signal.SIGTERM, stop)\n"
            "print('started', flush=True)\n"
            "time.sleep(30)\n")
    run = interface.Run()
    run.start([sys.executable, "-c", code])
    deadline = time.time() + 10
    while "started" not in run.log(0)["lines"] and time.time() < deadline:
        time.sleep(0.05)
    run.stop()
    while run.log(0)["code"] is None and time.time() < deadline:
        time.sleep(0.05)
    log = run.log(0)
    assert log["code"] == 130 and "saved" in log["lines"]


@pytest.mark.skipif(sys.platform.startswith("win"), reason="POSIX signals")
def test_stop_kills_a_stuck_script():
    run = interface.Run()
    run.start([sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
               "print('started', flush=True); time.sleep(30)"])
    deadline = time.time() + 10
    while "started" not in run.log(0)["lines"] and time.time() < deadline:
        time.sleep(0.05)
    run.stop(grace_s=0.3)
    while run.log(0)["code"] is None and time.time() < deadline:
        time.sleep(0.05)
    assert run.log(0)["code"] == -9
