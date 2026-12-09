from pathlib import Path

import pytest

import photo_curator as pc
from toml_common import (OUTPUT_MARKER, ConfigError, has_inheritance, merge, read_toml, translate_legacy,
                         uses_legacy_names)


def test_repo_config_loads(cfg, tmp_path):
    assert cfg.source == (tmp_path / "photos").resolve()
    assert cfg.target_photo_count > 0
    assert cfg.batch_size >= 1 and cfg.loader_threads >= 1


def test_inheritance_override_and_merge(profile):
    cfg = pc.load_config(profile("[album]\ntarget_photo_count = 42\n"))
    assert cfg.target_photo_count == 42
    # The other [album] keys come from the parent (tables are merged).
    assert cfg.monthly_guide == pc.load_config(profile(name="other.toml")).monthly_guide


def test_merge_replaces_lists():
    base = {"a": {"x": 1, "l": [1, 2]}, "b": 2}
    assert merge(base, {"a": {"l": [3]}}) == {"a": {"x": 1, "l": [3]}, "b": 2}


def test_circular_inheritance(tmp_path):
    (tmp_path / "a.toml").write_text('inherit_from = "b.toml"\n', encoding="utf-8")
    (tmp_path / "b.toml").write_text('inherit_from = "a.toml"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="Circular"):
        read_toml(tmp_path / "a.toml")


def test_has_inheritance(profile, tmp_path):
    assert has_inheritance(profile())
    (tmp_path / "alone.toml").write_text("x = 1\n", encoding="utf-8")
    assert not has_inheritance(tmp_path / "alone.toml")


def test_invalid_type_explicit_message(profile):
    with pytest.raises(ConfigError, match=r"\[album\] target_photo_count"):
        pc.load_config(profile('[album]\ntarget_photo_count = "lots"\n'))


def test_output_cannot_contain_source(tmp_path, profile):
    path = profile()
    path.write_text(path.read_text().replace('output = "album"', 'output = "."'), encoding="utf-8")
    with pytest.raises(ConfigError, match="must not contain"):
        pc.load_config(path)


def test_cache_forbidden_inside_output(profile):
    path = profile()
    path.write_text(path.read_text().replace('cache = "cache.json"', 'cache = "album/cache.json"'),
                    encoding="utf-8")
    with pytest.raises(ConfigError, match="cache"):
        pc.load_config(path)


# --- Legacy (French) profiles -------------------------------------------------

LEGACY_PROFILE = """
heriter_de = "{parent}"
[chemins]
source = "photos"
sortie = "album"
cache = "cache.json"
[album]
cible_photos_total = 42
[score.ambiance]
decalage = 0.2
[reconnaissance_visages]
activer = true
mode_obligatoires = "tous"
[[reconnaissance_visages.cibles]]
nom = "Léa"
dossier_modeles = "ref"
obligatoire = false
seuil = 0.7
[detection_elements]
activer = true
[[detection_elements.cibles]]
nom = "mer"
description = "a photo of the sea"
seuil = 0.25
"""


def test_legacy_profile_loads(tmp_path):
    from conftest import REPO_CONFIG
    (tmp_path / "photos").mkdir()
    path = tmp_path / "old.toml"
    path.write_text(LEGACY_PROFILE.format(parent=REPO_CONFIG.as_posix()), encoding="utf-8")
    assert uses_legacy_names(path) and has_inheritance(path)
    cfg = pc.load_config(path)
    assert cfg.output == (tmp_path / "album").resolve()
    assert cfg.target_photo_count == 42 and cfg.mood_offset == 0.2
    assert cfg.faces_required_mode == "all"
    assert [(p.name, p.reference_dir.name, p.required, p.threshold) for p in cfg.people] == [("Léa", "ref", False, 0.7)]
    assert [(e.name, e.threshold) for e in cfg.elements] == [("mer", 0.25)]


def test_translate_legacy_keeps_unknown_and_english_keys():
    data, changed = translate_legacy({"album": {"cible_photos_total": 3, "custom": 1}, "paths": {"output": "x"}})
    assert changed and data == {"album": {"target_photo_count": 3, "custom": 1}, "paths": {"output": "x"}}
    assert translate_legacy({"paths": {"output": "x"}}) == ({"paths": {"output": "x"}}, False)


def test_repo_profiles_use_english_names():
    from conftest import ROOT
    for path in ROOT.glob("*.toml"):
        if path.name != "pyproject.toml":
            assert not uses_legacy_names(path), path.name


# --- Output folder --------------------------------------------------------------

def test_missing_or_empty_output_accepted(tmp_path):
    pc.check_output_dir(tmp_path / "missing")
    (tmp_path / "empty").mkdir()
    pc.check_output_dir(tmp_path / "empty")


def test_foreign_output_refused(tmp_path):
    folder = tmp_path / "Documents"
    folder.mkdir()
    (folder / "taxes.pdf").write_text("important")
    with pytest.raises(ConfigError, match=OUTPUT_MARKER):
        pc.check_output_dir(folder)


def test_output_with_marker_accepted(tmp_path):
    folder = tmp_path / "album"
    folder.mkdir()
    (folder / OUTPUT_MARKER).write_text("")
    (folder / "anything.txt").write_text("")
    pc.check_output_dir(folder)


def test_output_from_earlier_version_accepted(tmp_path):
    folder = tmp_path / "album"
    folder.mkdir()
    (folder / "2024-03_pic01_0.812_sim71_IMG_0001.jpg").write_text("")
    (folder / "2024-03_pic12_0.640_IMG_0002.jpg").write_text("")
    (folder / "planche.html").write_text("")
    pc.check_output_dir(folder)
    (folder / "other.jpg").write_text("")
    with pytest.raises(ConfigError):
        pc.check_output_dir(folder)


def test_output_file_refused(tmp_path):
    f = tmp_path / "album"
    f.write_text("")
    with pytest.raises(ConfigError, match="not a folder"):
        pc.check_output_dir(Path(f))


# --- Example profiles ----------------------------------------------------------------

EXAMPLES = sorted((Path(__file__).resolve().parent.parent / "examples").glob("*.toml"))


def _unknown_keys(data: dict) -> list[str]:
    """Keys of a profile that the interface schema does not know (typos)."""
    import interface
    sections = {s["id"]: s["fields"] for s in interface.SCHEMA}
    unknown = []

    def check(table: dict, section: str):
        fields = {f["key"]: f for f in sections[section]}
        for k, v in table.items():
            if f"{section}.{k}" in sections:
                check(v, f"{section}.{k}")
            elif k not in fields:
                unknown.append(f"{section}.{k}")
            elif fields[k]["type"] == "tables":
                sub = {f["key"] for f in fields[k]["fields"]}
                unknown.extend(f"{section}.{k}.{x}" for item in v for x in item if x not in sub)

    for k, v in data.items():
        if k == "inherit_from":
            continue
        if k in sections:
            check(v, k)
        else:
            unknown.append(k)
    return unknown


def test_examples_exist():
    assert len(EXAMPLES) >= 6


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda p: p.stem)
def test_example_profile_is_valid(example, tmp_path):
    import shutil
    import tomllib
    from conftest import REPO_CONFIG
    assert not _unknown_keys(tomllib.loads(example.read_text(encoding="utf-8")))
    # Same layout as the repository: examples/<profile>, ../config.toml, ../photos/…
    (tmp_path / "examples").mkdir()
    shutil.copy(REPO_CONFIG, tmp_path / "config.toml")
    shutil.copy(example, tmp_path / "examples" / example.name)
    cfg_path = tmp_path / "examples" / example.name
    source = read_toml(cfg_path)["paths"]["source"]
    (tmp_path / "examples" / source).resolve().mkdir(parents=True, exist_ok=True)
    cfg = pc.load_config(cfg_path)
    assert cfg.cache == (tmp_path / "scores_cache.json").resolve()   # one cache shared by every example
    assert not uses_legacy_names(cfg_path)
