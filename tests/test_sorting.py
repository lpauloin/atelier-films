"""The sorting tools (atelier/sorting): contact sheets, selection, heads, whole subjects, cutout.

Every tool is run with `atelier --direct NAME` on a film of its own, so that nothing it writes can reach
the tests of the other packages:

- `trial`: a copy of the shared demo film (12 drawn photos DEMO_0001...0012, no face, no feature print);
- `rich`: the same with what a real index holds: faces, feature prints, two look-alike photos, favorites;
- `bare`: a film folder without an index.

The computations are also tested apart, right here. The cutout model (BiRefNet) is never loaded.
"""

import base64
import importlib
import json
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pytest

from atelier import compat
from atelier.sorting import birefnet, contact, cutout_fine, whole_subject, theme_sheets, summary, phone_summary, selection

TOOLS = ["contact_sheets", "theme_sheets", "summary", "summary2", "phone_summary", "review", "selection", "faces", "whole_subject", "cutout_fine", "birefnet"]
FRENCH = ["planches", "feuilles", "resume", "resume2", "resume_tel", "revue", "selection", "tetes", "entier", "detourer2", "birefnet"]  # before the translation
PHOTOS = [f"DEMO_{i:04d}" for i in range(1, 13)]


def copy_of(film, folder):
    """Return a private copy of the demo film; it keeps the name "demo", which is the title of the default montage."""
    return shutil.copytree(film, str(folder / "demo"))


def records_of(folder):
    return [json.loads(line) for line in open(folder + "/work/index.jsonl")]


@pytest.fixture(scope="module")
def trial(film, tmp_path_factory):
    return copy_of(film, tmp_path_factory.mktemp("tri"))


@pytest.fixture(scope="module")
def rich(film, tmp_path_factory):
    """A film whose index holds faces and feature prints; photos 1 and 2 look alike, photo 5 has no date."""
    folder = copy_of(film, tmp_path_factory.mktemp("tri_rich"))
    rng = np.random.default_rng(4)
    records = records_of(folder)
    for i, r in enumerate(records):
        print_ = np.eye(16, dtype=np.float32)[0 if i < 2 else i] + rng.normal(0, 0.01, 16).astype(np.float32)
        r["fp"] = base64.b64encode(print_.tobytes()).decode()
    records[2]["visages"] = [[0.40, 0.30, 0.20, 0.25], [0.05, 0.05, 0.01, 0.01]]  # a large face, and one too small to be cut out
    records[3]["visages"] = [[0.30, 0.20, 0.10, 0.08]]
    records[6]["mots"] = [["bird", 0.9]]
    records[7]["gens"] = [[0.2, 0.2, 0.3, 0.6]]
    del records[4]["date"]
    with open(folder + "/work/index.jsonl", "w") as index:
        index.write("".join(json.dumps(r) + "\n" for r in records))
    json.dump(["DEMO_0010.jpg"], open(folder + "/work/floues.json", "w"))
    json.dump(["DEMO_0012.jpg", {"f": "DEMO_0011.jpg"}], open(folder + "/work/favorites.json", "w"))
    return folder


@pytest.fixture(scope="module")
def bare(tmp_path_factory):
    folder = tmp_path_factory.mktemp("tri_bare") / "bare"
    (folder / "originaux").mkdir(parents=True)
    return str(folder)


@pytest.fixture(scope="module")
def run(run, env):
    """run(folder, "contact_sheets", "3") -> the finished process of `atelier --direct contact_sheets 3` in that film folder."""
    return lambda folder, *arguments: run(*arguments, env=dict(env, PROJET=folder, ATELIER_PROJECT=folder), cwd=folder)


def succeeded(result):
    assert result.returncode == 0, result.stderr[-1500:]
    return result.stdout


def failed(result, *words):
    """A user error: a non-zero code and a message that names what is wrong, never a traceback."""
    assert result.returncode != 0
    assert "Traceback" not in result.stderr, result.stderr[-1500:]
    for word in words:
        assert word in result.stderr, result.stderr[-1500:]


def image(path):
    a = cv2.imread(path)
    assert a is not None and a.size, f"{path} is missing or empty"
    return a


@pytest.fixture(scope="module")
def sheets(trial, run):
    """`atelier contact_sheets` run once on the trial film: it also writes work/net.json, which other tools read."""
    return succeeded(run(trial, "contact_sheets"))


@pytest.fixture(scope="module")
def sharpness(rich, run):
    """`atelier sharpness` run once on the rich film: `atelier selection` needs its work/nettete.json."""
    return succeeded(run(rich, "sharpness"))


# ---------------------------------------------------------------- the package


def test_nothing_runs_on_import(bare, env):
    """Importing every module of the package reads no argument, writes no file and prints nothing; torch is not loaded."""
    code = "import sys, " + ", ".join(f"atelier.sorting.{t}" for t in TOOLS + ["contact"]) + "; assert 'torch' not in sys.modules"
    r = subprocess.run([sys.executable, "-c", code], cwd=bare, env=dict(env, PROJET=bare, ATELIER_PROJECT=bare), capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-1500:]
    assert r.stdout == ""
    assert [f for _, _, files in os.walk(bare) for f in files] == []


@pytest.mark.parametrize("tool", TOOLS)
def test_help(tool, capsys):
    module = importlib.import_module("atelier.sorting." + tool)
    with pytest.raises(SystemExit) as stop:
        module.main(["--help"])
    assert stop.value.code == 0
    shown = capsys.readouterr().out
    assert shown.startswith("usage: atelier ")
    assert module.__doc__.strip().split("\n")[0] in shown


@pytest.mark.parametrize("tool", ["contact_sheets", "theme_sheets", "summary", "selection", "faces"])
def test_missing_index(tool, bare, run):
    failed(run(bare, tool), "index", "atelier index")


def test_french_names_still_resolve(bare, run):
    """The names from before the translation still lead to the same tools, as modules and as commands."""
    assert [compat.full_name(name) for name in FRENCH] == [f"atelier.sorting.{name}" for name in TOOLS]
    failed(run(bare, "planches"), "index", "atelier index")
    assert run(bare, "planches").stderr == run(bare, "contact_sheets").stderr


# ---------------------------------------------------------------- contact: the shared building blocks


def test_bursts():
    moment = lambda x: x
    assert contact.bursts([100, 110, 130, 300, 310, 900], moment, 25) == [[100, 110, 130], [300, 310], [900]]
    assert contact.bursts([], moment, 25) == []
    assert contact.bursts([100, 0, 0, 500], moment, 25) == [[100, 0, 0], [500]], "an undated photo joins the current burst"
    assert contact.bursts([100, 0, 0, 500], moment, 25, need_date=True) == [[100], [0], [0], [500]]


def test_dates():
    assert contact.timestamp({"date": "2024:05:01 08:00:10"}) - contact.timestamp({"date": "2024:05:01 08:00:00"}) == 10
    assert contact.timestamp({}) == 0 and contact.timestamp({"date": None}) == 0 and contact.timestamp({"date": "yesterday"}) == 0
    records = [{"f": "b.jpg"}, {"f": "a.jpg", "date": "2024:05:02 08:00:00"}, {"f": "c.jpg", "date": "2024:05:01 08:00:00"}, {"f": "a0.jpg"}]
    assert [r["f"] for r in contact.by_date(records)] == ["c.jpg", "a.jpg", "a0.jpg", "b.jpg"]
    assert contact.stem("DSCF1234.JPG") == "DSCF1234" and contact.is_jpeg("a.JPEG") and not contact.is_jpeg("a.MOV")


def test_cells_and_mosaic():
    picture = np.full((100, 300, 3), 200, np.uint8)
    small = contact.fitted(picture, 256, 171)
    assert small.shape == (85, 256, 3)
    cell = contact.cell(small, 256, 190, "caption", (3, 185))
    assert cell.shape == (190, 256, 3)
    assert (cell[:85] == 200).all() and (cell[90:170] == 24).all(), "the image on top, dark grey below"
    assert (cell[170:] != 24).any(), "the caption is written in the band"
    mosaic = contact.mosaic([cell] * 12, 10)
    assert mosaic.shape == (380, 2560, 3)
    assert (mosaic[190:, 512:] == 0).all(), "the last row is padded with black cells"
    with pytest.raises(ValueError):
        contact.mosaic([], 10)


def test_thumbnail_missing(film):
    assert contact.thumbnail("DEMO_0001.jpg").shape == (266, 400, 3)
    assert contact.thumbnail("DEMO_0001.jpg", gray=True).ndim == 2
    with pytest.raises(SystemExit, match="atelier index"):
        contact.thumbnail("NOWHERE.jpg")


def test_read_json(film):
    assert contact.read_json("nothing_here.json", default=[]) == []
    with pytest.raises(SystemExit, match="make it first"):
        contact.read_json("nothing_here.json", hint="make it first")
    assert len(contact.read_index()) == 12


# ---------------------------------------------------------------- contact_sheets, theme_sheets


def test_contact_sheets(trial, sheets):
    assert "12 photos, 1 contact sheet(s)" in sheets
    sheet = image(trial + "/work/planche_00.jpg")
    assert sheet.shape == (6 * (211 + 18), 8 * (316 + 4), 3)
    assert sheet[:211, :316].std() > 10, "the first cell holds a photo"
    assert abs(float(sheet[2 * 229 + 10 :].mean()) - 25) < 1, "the rows without photo stay grey"
    scores = json.load(open(trial + "/work/net.json"))
    assert sorted(scores) == [n + ".jpg" for n in PHOTOS]
    assert all(isinstance(v, float) and v > 0 for v in scores.values())


def test_contact_sheets_keeps_known_scores(trial, sheets, run):
    """A photo that already has a score is not measured again."""
    scores = json.load(open(trial + "/work/net.json"))
    json.dump(dict(scores, **{"DEMO_0001.jpg": 99.0}), open(trial + "/work/net.json", "w"))
    try:
        succeeded(run(trial, "contact_sheets", "0"))
        assert json.load(open(trial + "/work/net.json"))["DEMO_0001.jpg"] == 99.0
    finally:
        json.dump(scores, open(trial + "/work/net.json", "w"))


def test_contact_sheets_start_too_far(trial, sheets, run):
    failed(run(trial, "contact_sheets", "3"), "nothing to redo")
    failed(run(trial, "contact_sheets", "many"), "usage: atelier contact_sheets")


def test_theme_sheets_by_words(trial, sheets, run):
    assert "mountains: 12 photos, 1 contact sheet(s)" in succeeded(run(trial, "theme_sheets", "mountains", "--words", "mountain"))
    assert image(trial + "/work/f_mountains_0.jpg").shape == (5 * (240 + 20), 7 * (360 + 4), 3)


def test_theme_sheets_by_prefix(trial, sheets, run):
    assert "first: 9 photos" in succeeded(run(trial, "theme_sheets", "first", "--prefix", "DEMO_000"))
    assert os.path.getsize(trial + "/work/f_first_0.jpg") > 10000


def test_theme_sheets_nothing_found(trial, sheets, run):
    """The demo film has neither animals nor day prefixes: the tool says so instead of failing as it used to."""
    r = run(trial, "theme_sheets")
    assert r.returncode == 1 and "Traceback" not in r.stderr
    assert "animaux: no photo for this theme" in r.stdout and "jours: no photo for this theme" in r.stdout
    failed(run(trial, "theme_sheets", "unicorns"), "unknown theme", "--words")
    failed(run(trial, "theme_sheets", "--words", "mountain"), "name")


def test_theme_sheets_needs_scores(rich, run):
    failed(run(rich, "theme_sheets", "mountains", "--words", "mountain"), "net.json", "atelier contact_sheets")


def test_theme_sheets_choose():
    records = [
        {"f": "J02_b.jpg", "mots": [["bird", 0.2]]},
        {"f": "J01_a.jpg", "mots": [["bird", 0.9]], "date": "2024:05:02 08:00:00"},
        {"f": "x.jpg", "mots": [["gull", 0.5]], "date": "2024:05:01 08:00:00"},
    ]
    assert [r["f"] for r in theme_sheets.choose(records, words=("bird", "gull"))] == ["x.jpg", "J01_a.jpg"]
    assert [r["f"] for r in theme_sheets.choose(records, words=("bird",), threshold=0.1)] == ["J01_a.jpg", "J02_b.jpg"]
    assert [r["f"] for r in theme_sheets.choose(records, prefix="J")] == ["J01_a.jpg", "J02_b.jpg"]


# ---------------------------------------------------------------- summary, summary2, phone_summary


def test_summary(trial, run):
    assert "12 photos, 12 bursts" in succeeded(run(trial, "summary", "--prefix", "DEMO_"))
    assert image(trial + "/work/resume_0.jpg").shape == (2 * 235, 8 * 320, 3)
    assert "6 photos, 6 bursts" in succeeded(run(trial, "summary", "7", "--prefix", "DEMO_"))
    assert image(trial + "/work/resume_0.jpg").shape == (235, 8 * 320, 3)


def test_summary_other_camera(trial, run):
    """The default prefix is the one of the camera the tool was written for: nothing matches, and the tool says how to change it."""
    failed(run(trial, "summary"), "DSCF", "--prefix")


def test_summary_number_and_best():
    assert summary.number("DSCF1234.JPG", "DSCF") == 1234 and summary.number("IMG_0042.jpg", "IMG_") == 42
    assert summary.number("DSCF12.JPG", "DSCF") is None and summary.number("other.jpg", "DSCF") is None
    assert summary.best([{"f": "a", "beau": 0.2}, {"f": "b", "beau": 0.7}, {"f": "c"}])["f"] == "b"


def test_summary_groups_bursts(rich, run):
    """Photos shot a few seconds apart make one cell, marked with their number."""
    records = records_of(rich)
    saved = open(rich + "/work/index.jsonl").read()
    for i, r in enumerate(records):
        r["date"] = f"2024:05:01 08:00:{i * 4:02d}" if i < 6 else f"2024:05:02 09:{i:02d}:00"
    open(rich + "/work/index.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in records))
    try:
        assert "12 photos, 7 bursts" in succeeded(run(rich, "summary", "--prefix", "DEMO_"))
        assert image(rich + "/work/resume_0.jpg").shape == (235, 8 * 320, 3)
    finally:
        open(rich + "/work/index.jsonl", "w").write(saved)


def test_summary2(trial, run):
    failed(run(trial, "summary2", "beach", "res"), "lieux.json", "yourself")
    json.dump({n + ".jpg": ("North beach" if i % 2 else "town") for i, n in enumerate(PHOTOS)}, open(trial + "/work/lieux.json", "w"))
    assert "6 photos, 6 bursts, 6 shown" in succeeded(run(trial, "summary2", "beach", "res"))
    assert image(trial + "/work/res_0.jpg").shape == (190, 10 * 256, 3)
    assert "6 photos, 6 bursts, 2 shown" in succeeded(run(trial, "summary2", "beach", "best", "2"))
    best = image(trial + "/work/best_0.jpg")
    assert best[:171, : 2 * 256].std() > 10 and best[:, 2 * 256 :].mean() < 1, "two photos, then black cells"
    failed(run(trial, "summary2", "desert", "res"), "desert")
    failed(run(trial, "summary2", "beach", "res", "0"), "MAX")


def test_phone_summary(trial, run):
    failed(run(trial, "phone_summary"), "folder not found", "Portable")
    os.makedirs(trial + "/phone")
    names = [
        "20240518_143000.jpg",
        "20240518_143010.jpg",
        "20240518_143030.jpg",
        "IMG_20240519_090000.jpg",
        "IMG-20240520-WA0002.jpg",
        "IMG-20240520-WA0001.jpg",
    ]
    for name in names:
        shutil.copy(trial + "/work/vignettes/DEMO_0001.jpg", f"{trial}/phone/{name}")
    assert "6 photos, 4 series" in succeeded(run(trial, "phone_summary", "phone", "--output", "phone"))
    assert image(trial + "/work/phone_0.jpg").shape == (218, 10 * 256, 3)
    os.makedirs(trial + "/empty_folder")
    failed(run(trial, "phone_summary", "empty_folder"), "no .jpg photo")


def test_phone_summary_reads_names(tmp_path):
    a, b, c = (str(tmp_path / n) for n in ("20240518_143000.jpg", "IMG_20240518_143010.jpg", "IMG-20240518-WA0003.jpg"))
    assert phone_summary.timestamp(b) - phone_summary.timestamp(a) == 10
    assert phone_summary.timestamp(c) - phone_summary.timestamp(str(tmp_path / "IMG-20240518-WA0001.jpg")) == 2 * 3600
    assert phone_summary.label(a) == "0518_143000" and phone_summary.label(b) == "20240518_143010"
    undated = tmp_path / "99999999_999999.jpg"
    undated.write_bytes(b"")
    os.utime(undated, (1_700_000_000, 1_700_000_000))
    assert phone_summary.timestamp(str(undated)) == 1_700_000_000, "digits that are not a date: the date of the file"


# ---------------------------------------------------------------- faces, whole_subject


def test_faces_without_faces(trial, run):
    """The demo film has no face: the tool says so and writes an empty list."""
    assert "no face" in succeeded(run(trial, "faces"))
    assert json.load(open(trial + "/work/tetes.json")) == []
    assert not os.path.exists(trial + "/work/tetes")


def test_faces(rich, run):
    assert "2 faces, 2 heads" in succeeded(run(rich, "faces"))
    found = json.load(open(rich + "/work/tetes.json"))
    assert [f for f, _ in found] == ["DEMO_0003.jpg", "DEMO_0004.jpg"], "the face that is too small is left out"
    head = image(rich + "/work/tetes/00000.jpg")
    assert head.shape[1] == 256 and head.shape[0] > 256, "256 wide, taller than wide: room for the neck"
    assert os.path.isfile(rich + "/work/tetes/00001.jpg")


def test_whole_subject(trial, run):
    assert "12 masks; 2 whole subjects: DEMO_0004 DEMO_0009" in succeeded(run(trial, "whole_subject"))
    measures = json.load(open(trial + "/work/entier.json"))
    assert sorted(measures) == PHOTOS
    assert all(0 < m["part"] < 0.2 and m["coupe"] == [] for m in measures.values())
    assert "whole subjects: 0004 0009" in succeeded(run(trial, "whole_subject", "--prefix", "DEMO_"))
    assert sorted(json.load(open(trial + "/work/entier.json")))[0] == "0001"
    failed(run(trial, "whole_subject", "--prefix", "OTHER"), "no mask", "atelier matte")


def test_whole_subject_measure(tmp_path):
    mask = np.zeros((800, 1200), np.uint8)
    mask[200:600, 0:300] = 255
    cv2.imwrite(str(tmp_path / "left.png"), mask)
    mask[0:600, 0:1200] = 255
    cv2.imwrite(str(tmp_path / "top.png"), mask)
    share, cut = whole_subject.measure(str(tmp_path / "left.png"))
    assert share == pytest.approx(0.125, abs=0.01) and cut == ["gauche"]
    share, cut = whole_subject.measure(str(tmp_path / "top.png"))
    assert share == pytest.approx(0.75, abs=0.01) and cut == ["haut", "gauche", "droite"]
    assert whole_subject.whole({"a": dict(part=0.2, coupe=[]), "b": dict(part=0.2, coupe=["bas"]), "c": dict(part=0.01, coupe=[])}) == ["a"]
    with pytest.raises(SystemExit, match="unreadable mask"):
        whole_subject.measure(str(tmp_path / "nothing.png"))


# ---------------------------------------------------------------- selection


def test_selection_needs_sharpness(trial, run):
    failed(run(trial, "selection"), "nettete.json", "atelier sharpness")


def test_selection(rich, sharpness, run):
    out = succeeded(run(rich, "selection"))
    assert "12 photos; 1 duplicates; 1 blurred" in out and "day 1 (2024-05-01)" in out
    R = json.load(open(rich + "/work/selection.json"))
    by_name = {r["f"][:-4]: r for r in R}
    assert len(R) == 12 and [r["note"] for r in R] == sorted((r["note"] for r in R), reverse=True)
    assert set(R[0]) >= {"f", "auteur", "date", "ch", "cat", "note", "net", "beau", "visage", "couchee", "floue", "favorite", "doublon"}
    assert all(0 < r["note"] < 1 and r["auteur"] == "DEMO" for r in R)
    assert by_name["DEMO_0003"]["cat"] == "visage" and by_name["DEMO_0003"]["visage"] == 5.0
    assert by_name["DEMO_0004"]["cat"] == "gens", "a small face: people, not a portrait"
    assert by_name["DEMO_0007"]["cat"] == "animal" and by_name["DEMO_0008"]["cat"] == "gens" and by_name["DEMO_0001"]["cat"] == "paysage"
    assert by_name["DEMO_0010"]["floue"] and by_name["DEMO_0012"]["favorite"] and by_name["DEMO_0011"]["favorite"]
    assert [by_name[n]["doublon"] for n in ("DEMO_0001", "DEMO_0002")].count(True) == 1, "of two look-alike photos, one is a duplicate"
    kept = min(("DEMO_0001", "DEMO_0002"), key=lambda n: by_name[n]["doublon"])
    assert by_name[kept]["note"] >= by_name["DEMO_0001" if kept == "DEMO_0002" else "DEMO_0002"]["note"], "the best score is kept"
    assert sum(r["doublon"] for r in R) == 1
    assert by_name["DEMO_0005"]["date"] is None and by_name["DEMO_0005"]["ch_devine"] and 0 <= by_name["DEMO_0005"]["ch"] <= 2
    assert {r["ch"] for r in R} == {0, 1, 2}, "one chapter per shooting day"
    for n in (1, 2, 3):
        assert image(f"{rich}/work/sel_{n}.jpg").shape[1] == 2560


def test_selection_with_chapters(rich, sharpness, run):
    json.dump([["Arrival", "2024-05-01"], ["The pass", "2024-05-02T10:30"]], open(rich + "/work/chapitres.json", "w"))
    try:
        out = succeeded(run(rich, "selection"))
        assert "Arrival: " in out and "The pass: " in out
        R = {r["f"][:-4]: r for r in json.load(open(rich + "/work/selection.json"))}
        assert R["DEMO_0007"]["ch"] == 0 and R["DEMO_0008"]["ch"] == 1, "photo 7 was shot at 10:06 on the 2nd, photo 8 at 11:07"
        json.dump({"Arrival": "soon"}, open(rich + "/work/chapitres.json", "w"))
        failed(run(rich, "selection"), "chapitres.json", "YYYY-MM-DD")
    finally:
        os.remove(rich + "/work/chapitres.json")
    failed(run(rich, "selection", "--counter", "onlyone"), "--counter")


def test_selection_without_feature_prints(trial, run, tmp_path):
    """The demo index has no feature print: duplicates cannot be looked for, the tool says so and goes on."""
    film = copy_of(trial, tmp_path)
    json.dump({n + ".jpg": 5.0 for n in PHOTOS}, open(film + "/work/nettete.json", "w"))
    r = run(film, "selection")
    assert "12 photos; 0 duplicates; 0 blurred" in succeeded(r) and "feature print" in r.stderr
    assert len(json.load(open(film + "/work/selection.json"))) == 12 and os.path.isfile(film + "/work/sel_3.jpg")


def test_selection_rate():
    landscape = {"f": "a.jpg", "beau": 0.5}
    cat, note, face = selection.rate(landscape, 8.0, 1.0, False, False)
    assert cat == "paysage" and face == 0 and note == pytest.approx(0.34 + 0.15 + 0.14 + 0.12)
    assert selection.rate(landscape, 8.0, 1.0, True, False)[1] == pytest.approx(note - 0.06)
    assert selection.rate(landscape, 8.0, 1.0, False, True)[1] == pytest.approx(note + 0.04)
    assert selection.rate(landscape, 0.0, 1.0, False, False)[1] == pytest.approx(note - 0.34 * 0.45), "a soft landscape keeps 55 % of the sharpness share"
    assert selection.rate({"f": "p.jpg", "visages": [[0, 0, 0.2, 0.25]]}, 10, 1, False, False)[0] == "visage"
    assert selection.rate({"f": "b.jpg", "mots": [["sea_bird", 0.8]]}, 10, 1, False, False)[0] == "animal"
    assert selection.rate({"f": "g.jpg", "gens": [[0, 0, 0.1, 0.5]]}, 10, 1, False, False)[0] == "gens"


def test_selection_chapters():
    import datetime as dt

    chapters = [("one", dt.datetime(2024, 10, 1)), ("two", dt.datetime(2024, 10, 17, 11))]
    assert selection.chapter_of(dt.datetime(2024, 9, 30), chapters) is None
    assert selection.chapter_of(dt.datetime(2024, 10, 17, 10, 59), chapters) == 0
    assert selection.chapter_of(dt.datetime(2024, 10, 17, 11), chapters) == 1 and selection.chapter_of(dt.datetime(2025, 1, 1), chapters) == 1
    days = selection.chapters_by_day([dt.datetime(2024, 5, 2, 8), None, dt.datetime(2024, 5, 1, 23), dt.datetime(2024, 5, 2, 9)])
    assert [name for name, _ in days] == ["day 1 (2024-05-01)", "day 2 (2024-05-02)"]
    assert selection.counter("A7_0001234.jpg") == 1234 and selection.counter("DSCF1234.JPG") is None


def test_selection_exposure(film):
    name, exposed, ratio = selection.exposure("DEMO_0001.jpg")
    assert name == "DEMO_0001.jpg" and 0.9 < exposed <= 1 and ratio == pytest.approx(400 / 266)
    assert selection.exposure("NOWHERE.jpg") == ("NOWHERE.jpg", 0.5, 1.5)


# ---------------------------------------------------------------- review


def test_review_music(trial, run):
    out = succeeded(run(trial, "review", "musique"))
    assert "DEMO: used " in out and "energy per 4 bars" in out
    lines = [line for line in out.splitlines() if " bar " in line]
    assert len(lines) == 12 and "bar   0" in lines[0] and "dB" in lines[0] and "DEMO_0001" in lines[0]
    assert succeeded(run(trial, "review", "music")) == out
    failed(run(trial, "review", "everything"), "usage: atelier review")
    failed(run(trial, "review"), "usage: atelier review")


@pytest.mark.slow
def test_review_shots(trial, run):
    assert "12 shots -> work/revue_0.jpg" in succeeded(run(trial, "review", "plans"))
    sheet = image(trial + "/work/revue_0.jpg")
    assert sheet.shape == (4 * 225, 3 * 800, 3)
    assert sheet[30:225, :800].std() > 10, "the first shot is drawn"


# ---------------------------------------------------------------- cutout: birefnet, cutout_fine (the model is never loaded)


def test_cutout_list(trial, run, tmp_path):
    failed(run(trial, "matte", "no_list.txt"), "list not found", "<tab>")
    todo = tmp_path / "list.txt"
    todo.write_text(f"originaux/DEMO_0001.jpg\t{trial}/work/masques/DEMO_0001.png\n\n")
    assert "0 images" in succeeded(run(trial, "birefnet", str(todo))), "every mask exists already: nothing to do, the model is not loaded"
    todo.write_text("originaux/DEMO_0001.jpg work/new.png\n")
    failed(run(trial, "matte", str(todo)), "line 1", "<tab>")
    todo.write_text("originaux/NOWHERE.jpg\twork/new.png\n")
    failed(run(trial, "matte", str(todo)), "image not found", "NOWHERE")
    assert birefnet.read_list(str(todo)) == [("originaux/NOWHERE.jpg", "work/new.png")]


def test_cutout_unknown_photo(trial, run):
    failed(run(trial, "cutout_fine", "NOWHERE"), "unknown photo: NOWHERE")
    failed(run(trial, "cutout_fine"), "usage: atelier cutout_fine")
    assert cutout_fine.photo_path("DEMO_0002").endswith("/originaux/DEMO_0002.jpg")
    assert cutout_fine.passe is cutout_fine.subject_map and cutout_fine.principal is cutout_fine.main_parts and cutout_fine.detourer is cutout_fine.cut_out


def test_cutout_without_torch(env, bare):
    """Without torch the tool says what to install; the check does not load the model."""
    code = "import sys; sys.modules['torch'] = None\nfrom atelier.sorting import birefnet\nbirefnet.model()"
    r = subprocess.run([sys.executable, "-c", code], cwd=bare, env=dict(env, PROJET=bare, ATELIER_PROJECT=bare), capture_output=True, text=True, timeout=120)
    failed(r, "torch", "atelier-films[ia]")


def test_cutout_model_input():
    picture = np.zeros((300, 500, 3), np.uint8)
    picture[..., 2] = 255  # pure red, in BGR
    x = birefnet.model_input(picture)
    assert x.shape == (3, 1024, 1024) and x.dtype == np.float32
    assert x[0].mean() == pytest.approx((1 - 0.485) / 0.229, abs=1e-4) and x[2].mean() == pytest.approx(-0.406 / 0.225, abs=1e-4), "red comes first"


def test_cutout_main_parts():
    p = np.zeros((400, 600), np.float32)
    p[100:300, 100:300] = 1.0  # the subject
    p[350:360, 500:510] = 1.0  # a crumb
    kept = cutout_fine.main_parts(p)
    assert kept[200, 200] == pytest.approx(1.0) and kept[355, 505] == 0
    p[50:150, 400:500] = 1.0  # a second subject, a quarter of the first: kept
    kept = cutout_fine.main_parts(p)
    assert kept[100, 450] == pytest.approx(1.0) and kept[355, 505] == 0
    assert cutout_fine.main_parts(p, keep=0.5)[100, 450] == 0
    alone = np.zeros((100, 100), np.float32)
    alone[40:60, 40:60] = 0.9
    assert cutout_fine.main_parts(alone) is alone, "a single piece: nothing to remove"
