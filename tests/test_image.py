"""The image tools and libraries (atelier/image): grading, film look, gilding, sharpness, panorama, title mesh...

The four libraries that montages import (`grade`, `enhance`, `film_look`, `gilding`) were checked pixel
for pixel against the code they replace when they were reorganised; here their behaviour is pinned down
with properties and with a few mean values, loose enough to hold on another machine.

The tools are run with `atelier --direct NAME` on a private copy of the demo film (`trial`), so that nothing
they write can reach the tests of the other packages. `grade` plugs itself into the engine when it is
imported: the tests that need it go through the `grade` fixture, which puts the engine back as it was.
"""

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
from atelier.core import photos
from atelier.image import enhance, gilding, plain_backdrop, lettering, panorama, film_look

TOOLS = ["enhance", "film_look", "sharpness", "panorama", "extend", "lettering", "split_visuals", "plain_backdrop"]
LIBRARIES = ["grade", "gilding"]
FRENCH = [
    "ameliorer",
    "pellicule",
    "nettete",
    "panorama",
    "prolonger",
    "lettres",
    "decouper_visuels",
    "fond_sobre",
    "etalonner",
    "dorure",
]  # before the translation
PHOTOS = [f"DEMO_{i:04d}" for i in range(1, 13)]


def photo(film, name, long_side=480):
    """Return a demo photo as it is on disk, reduced to `long_side` pixels (BGR)."""
    a = cv2.imread(f"{film}/originaux/{name}.jpg")
    k = long_side / max(a.shape[:2])
    return cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)


def means(a):
    """Return the mean of each channel (blue, green, red)."""
    return a.reshape(-1, a.shape[-1]).mean(0)


def reduced(a):
    return cv2.resize(a, (64, 48), interpolation=cv2.INTER_AREA).astype(float)


def detail(a):
    """Return the amount of fine detail of a BGR image."""
    return float(cv2.Laplacian(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())


def textured(seed=3, width=1800, height=1200):
    """Return a picture full of sharp shapes, which feature matching finds again (the demo landscapes are too smooth for it)."""
    rng = np.random.default_rng(seed)
    t = np.full((height, width, 3), 150, np.uint8)
    for k in range(260):
        color = tuple(int(v) for v in rng.integers(20, 235, 3))
        x, y, r = int(rng.integers(0, width)), int(rng.integers(0, height)), int(rng.integers(12, 90))
        if k % 3 == 0:
            cv2.rectangle(t, (x, y), (x + r, y + r * 2 // 3), color, -1)
        elif k % 3 == 1:
            cv2.circle(t, (x, y), r // 2, color, -1, cv2.LINE_AA)
        else:
            cv2.putText(t, f"shot{k}", (x, y), cv2.FONT_HERSHEY_DUPLEX, r / 40, color, 2, cv2.LINE_AA)
    return t


@pytest.fixture(scope="module")
def trial(film, tmp_path_factory):
    """A private copy of the demo film, with what the tools of this package need: a blurred photo, two halves of a photo, a textured photo."""
    folder = shutil.copytree(film, str(tmp_path_factory.mktemp("image") / "demo"))
    blurred = cv2.GaussianBlur(cv2.imread(folder + "/originaux/DEMO_0003.jpg"), (0, 0), 9)
    cv2.imwrite(folder + "/originaux/DEMO_0003.jpg", blurred, [cv2.IMWRITE_JPEG_QUALITY, 92])
    whole = cv2.imread(folder + "/originaux/DEMO_0001.jpg")
    cv2.imwrite(folder + "/originaux/PANO_left.jpg", whole[:, :1100], [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(folder + "/originaux/PANO_right.jpg", whole[:, 700:], [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(folder + "/originaux/TEXTURE.jpg", textured(), [cv2.IMWRITE_JPEG_QUALITY, 93])
    return folder


@pytest.fixture(scope="module")
def bare(tmp_path_factory):
    folder = tmp_path_factory.mktemp("image_bare") / "bare"
    (folder / "originaux").mkdir(parents=True)
    return str(folder)


@pytest.fixture(scope="module")
def run(run, env):
    """run(folder, "sharpness") -> the finished process of `atelier --direct sharpness` in that film folder."""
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


def image(path, flags=cv2.IMREAD_COLOR):
    a = cv2.imread(path, flags)
    assert a is not None and a.size, f"{path} is missing or empty"
    return a


@pytest.fixture
def grade():
    """The grading library, with the engine put back as it was: importing it plugs it into `photos.MIEUX`."""
    before = photos.MIEUX
    module = importlib.import_module("atelier.image.grade")

    def clean():
        for settings in (module.MANUAL, module.STRENGTH, module.HAZE):
            settings.clear()
        module.measure.cache_clear()
        photos.MIEUX = before
        photos.photo.cache_clear()

    clean()
    yield module
    clean()


@pytest.fixture
def extra_photo(film, tmp_path, monkeypatch):
    """extra_photo("GREY", image) makes the engine know a photo that is not in the film folder; return its name."""

    def add(name, picture):
        path = str(tmp_path / (name + ".png"))
        cv2.imwrite(path, picture)
        monkeypatch.setitem(photos.FICH, name, os.path.relpath(os.path.realpath(path), os.path.realpath(film + "/originaux")))
        return name

    return add


# ---------------------------------------------------------------- the package


def test_nothing_runs_on_import(bare, env):
    """Importing every module reads no argument, writes no file and prints nothing."""
    code = "import " + ", ".join(f"atelier.image.{t}" for t in TOOLS + LIBRARIES)
    r = subprocess.run([sys.executable, "-c", code], cwd=bare, env=dict(env, PROJET=bare, ATELIER_PROJECT=bare), capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-1500:]
    assert r.stdout == ""
    assert [f for _, _, files in os.walk(bare) for f in files] == []


@pytest.mark.parametrize("tool", TOOLS)
def test_help(tool, capsys):
    module = importlib.import_module("atelier.image." + tool)
    with pytest.raises(SystemExit) as stop:
        module.main(["--help"])
    assert stop.value.code == 0
    shown = capsys.readouterr().out
    assert shown.startswith(f"usage: atelier {tool} ")
    assert module.__doc__.strip().split("\n")[0] in shown


def test_french_names_still_resolve(bare, run):
    """The names from before the translation still lead to the same tools, as modules and as commands."""
    assert [compat.full_name(name) for name in FRENCH] == [f"atelier.image.{name}" for name in TOOLS + LIBRARIES]
    failed(run(bare, "nettete"), "index", "atelier index")
    assert run(bare, "nettete").stderr == run(bare, "sharpness").stderr


# ---------------------------------------------------------------- grade: automatic color grading


def test_grading_plugs_itself_in(film, env):
    """Importing the module is all it takes: `photos.photo` then returns graded photos. In a process of its own, since it changes the engine."""
    code = (
        "from atelier.core import photos\n"
        "assert photos.MIEUX is None\n"
        "before = photos.photo('DEMO_0001', 320).copy()\n"
        "from atelier.image import grade\n"
        "assert photos.MIEUX is grade.grade\n"
        "after = photos.photo('DEMO_0001', 320)\n"
        "assert after.shape == before.shape and after.dtype == before.dtype\n"
        "assert abs(after.astype(int) - before).mean() > 2\n"
        "import etalonner as old_name\n"
        "assert old_name is grade\n"
    )
    r = subprocess.run([sys.executable, "-c", code], cwd=film, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-1500:]


def test_grading_fixture_leaves_the_engine_as_it_was(request):
    before = photos.MIEUX
    module = request.getfixturevalue("grade")
    assert photos.MIEUX is before and callable(module.grade)


def test_grading_old_names(grade):
    assert grade.MANU is grade.MANUAL and grade.FORCE is grade.STRENGTH and grade.BRUME is grade.HAZE
    assert grade.mieux is grade.grade and grade.mesures is grade.measure and grade.epaule is grade.shoulder


def test_grading_output(film, grade):
    a = photo(film, "DEMO_0001")
    untouched = a.copy()
    g = grade.grade(a, "DEMO_0001")
    assert g.shape == a.shape and g.dtype == np.uint8
    assert np.array_equal(a, untouched), "the input is not changed"
    assert np.array_equal(g, grade.grade(a, "DEMO_0001"))
    assert means(g) == pytest.approx([147.4, 94.6, 58.3], abs=1.5), "the look of the reference photo has changed"
    upright = photo(film, "DEMO_0004")
    assert grade.grade(upright, "DEMO_0004").shape == upright.shape


def test_grading_measures_once_whatever_the_size(film, grade):
    """The photo is measured on a fixed reduction: the same setting, hence the same look, at preview size and at film size."""
    gains, black, median, white, sharpness = grade.measure("DEMO_0001")
    assert gains.shape == (3,) and 0 <= black < median < white <= 1 and sharpness > 0
    assert grade.measure("DEMO_0001") is grade.measure("DEMO_0001"), "kept in memory"
    small, large = (grade.grade(photo(film, "DEMO_0001", size), "DEMO_0001") for size in (400, 1600))
    assert np.abs(reduced(small) - reduced(large)).mean() < 1.0


def test_grading_leaves_neutral_grey_neutral(grade, extra_photo):
    ramp = cv2.merge([np.repeat(np.linspace(30, 220, 640, dtype=np.uint8)[None], 480, 0)] * 3)
    name = extra_photo("GREY", ramp)
    assert grade.measure(name)[0] == pytest.approx([1, 1, 1], abs=0.01), "no white-balance correction on a grey image"
    g = grade.grade(ramp, name).astype(int)
    assert (g.max(2) - g.min(2)).max() <= 1, "grey stays grey"
    assert g[:, 40].mean() < g[:, 320].mean() < g[:, 600].mean(), "dark stays darker than light"


def test_grading_removes_a_cast(grade, extra_photo):
    ramp = cv2.merge([np.repeat(np.linspace(30, 220, 640, dtype=np.uint8)[None], 480, 0)] * 3)
    bluish = np.clip(ramp * np.float32([1.12, 1.0, 0.9]), 0, 255).astype(np.uint8)
    name = extra_photo("BLUISH", bluish)
    gains = grade.measure(name)[0]
    assert gains[0] < 1 < gains[2], "less blue, more red"
    before, after = means(bluish), means(grade.grade(bluish, name))
    assert after[0] - after[2] < (before[0] - before[2]) * 0.7, "the cast is reduced, not necessarily removed (strength 0.60)"


def test_grading_settings(grade, extra_photo):
    ramp = cv2.merge([np.repeat(np.linspace(30, 220, 640, dtype=np.uint8)[None], 480, 0)] * 3)
    bluish = np.clip(ramp * np.float32([1.12, 1.0, 0.9]), 0, 255).astype(np.uint8)
    name = extra_photo("BLUISH", bluish)
    usual = grade.measure(name)
    grade.STRENGTH[name] = 0.0
    grade.measure.cache_clear()
    assert grade.measure(name)[0] == pytest.approx([1, 1, 1]), "strength 0: the cast is kept"
    grade.FORCE.clear()
    grade.MANUAL[name] = (0.9, 1.0, 1.1)
    grade.measure.cache_clear()
    assert grade.measure(name)[0] == pytest.approx([0.9, 1.0, 1.1]), "imposed gains"
    grade.MANUAL.clear()
    grade.HAZE.add(name)
    grade.measure.cache_clear()
    assert grade.measure(name)[1] <= 0.06 < usual[1], "haze: less black is removed"
    hazy, plain = grade.grade(bluish, name), None
    grade.HAZE.clear()
    grade.measure.cache_clear()
    plain = grade.grade(bluish, name)
    assert float(hazy.std()) < float(plain.std()), "a hazy photo keeps less contrast"


def test_grading_shoulder(grade):
    x = np.linspace(0, 3, 301, dtype=np.float32)
    y = grade.shoulder(x)
    assert np.array_equal(y[x <= 0.8], x[x <= 0.8]) and (np.diff(y) > 0).all() and y.max() < 1, "identity below the knee, then rising and never reaching 1"


# ---------------------------------------------------------------- enhance: rescuing poor photos


def test_improve_output(film):
    a = photo(film, "DEMO_0001")
    untouched = a.copy()
    o = enhance.improve(a)
    assert o.shape == a.shape and o.dtype == np.uint8 and np.array_equal(a, untouched)
    assert means(o) == pytest.approx([123.9, 116.4, 90.2], abs=1.5), "the look of the reference photo has changed"
    assert enhance.mieux is enhance.improve


def test_improve_brightens_a_dark_photo(film):
    a = photo(film, "DEMO_0002")
    dark = (a * 0.2).astype(np.uint8)
    o = enhance.improve(dark)
    assert o.mean() > 2.5 * dark.mean(), "a dark photo is brightened"
    assert o.mean() < 200 and (o == 255).mean() < 0.02, "without burning it"
    bright = enhance.improve(a)
    assert abs(bright.mean() - a.mean()) < 40, "a well exposed photo is not turned upside down"


def test_improve_same_look_at_all_sizes(film):
    small, large = (enhance.improve(photo(film, "DEMO_0005", size)) for size in (400, 1600))
    assert np.abs(reduced(small) - reduced(large)).mean() < 2.5


def test_improve_firms_up_a_soft_photo(film, monkeypatch):
    """A photo with a low sharpness score in work/net.json goes through the deconvolution."""
    a = photo(film, "DEMO_0001")
    monkeypatch.setattr(enhance, "_SCORES", [{"SOFT": 2.0, "SHARP": 12.0}])
    assert detail(enhance.improve(a, "SOFT")) > 1.5 * detail(enhance.improve(a, "SHARP"))
    assert np.array_equal(enhance.improve(a, "SHARP"), enhance.improve(a)), "no score: taken as sharp"


def test_improve_reads_the_scores_of_the_film(film, monkeypatch):
    monkeypatch.setattr(enhance, "_SCORES", [])
    scores = enhance._sharpness_scores()
    assert isinstance(scores, dict) and enhance._sharpness_scores() is scores, "read once"
    if os.path.exists(film + "/work/net.json"):
        assert set(scores) == {k.rsplit(".", 1)[0] for k in json.load(open(film + "/work/net.json"))}
    assert enhance._iso("DEMO_0001") == 0 and enhance._iso(None) == 0, "the demo index has no sensitivity"


def test_improve_calls_the_skin_function_of_the_module(film, monkeypatch):
    """Styles replace `enhance.peau` with their own function: `improve` must call that one."""
    seen = []
    monkeypatch.setattr(enhance, "peau", lambda o: seen.append(o.shape) or o)
    enhance.improve(photo(film, "DEMO_0001", 240))
    assert seen == [(160, 240, 3)]


def test_soften_skin():
    skin = np.full((40, 40, 3), (60, 120, 230), np.uint8)  # a saturated orange, in BGR
    blue = np.full((40, 40, 3), (230, 120, 60), np.uint8)
    pale = np.full((40, 40, 3), (150, 170, 200), np.uint8)
    o = enhance.soften_skin(skin)
    assert o[0, 0, 2] == 230 and o[0, 0, 0] > 100 and o[0, 0, 1] > 150, "same red, more blue and green: less saturated"
    assert np.array_equal(enhance.soften_skin(blue), blue), "not a skin tone: untouched"
    assert np.array_equal(enhance.soften_skin(pale), pale), "a skin tone that is not too saturated: untouched"
    assert np.array_equal(enhance.peau(skin, seuil=0.30, reste=0.30), enhance.soften_skin(skin, 0.30, 0.30)), "old name, old argument names"
    assert enhance.soften_skin(skin, keep=0.0)[0, 0, 0] > o[0, 0, 0]


def test_deconvolve(film):
    a = photo(film, "DEMO_0001")
    soft = cv2.GaussianBlur(a, (0, 0), 1.5)
    o = enhance.deconvolve(soft)
    assert o.shape == soft.shape and o.dtype == np.uint8
    assert detail(soft) * 2 < detail(o) < detail(a), "sharper than the blurred photo, never more than the real one"
    assert np.abs(means(o) - means(soft)).max() < 1.5, "the colours do not move"
    assert np.array_equal(enhance.net(soft, 1.2, 0.5, 4), enhance.deconvolve(soft, sigma=1.2, strength=0.5, rounds=4)), "old name"


def test_enhance_tool(trial, run):
    assert "work/ameliore_controle.jpg" in succeeded(run(trial, "enhance", "DEMO_0001", "DEMO_0002", "DEMO_0004"))
    sheet = image(trial + "/work/ameliore_controle.jpg")
    assert sheet.shape == (2 * 480, 2 * 2 * 640, 3), "before | after, two photos per row"
    assert sheet[:480, :640].std() > 10 and sheet[:480, 640:1280].std() > 10 and sheet[480:, 1280:].mean() < 2, "three photos: the fourth place is black"
    failed(run(trial, "enhance", "DEMO_0001", "NOWHERE"), "unknown photo: NOWHERE")
    failed(run(trial, "enhance"), "usage: atelier enhance")


# ---------------------------------------------------------------- film_look: the film look


def test_film_look_output(film):
    a = photo(film, "DEMO_0001")
    untouched = a.copy()
    o = film_look.film_look(a)
    assert o.shape == a.shape and o.dtype == np.uint8 and np.array_equal(a, untouched)
    assert ((o == 0) | (o == 255)).mean() < 0.005, "no mass clipping"
    assert means(o) == pytest.approx([111.2, 94.2, 73.2], abs=1.5), "the look of the reference photo has changed"
    upright = photo(film, "DEMO_0004")
    assert film_look.film_look(upright).shape == upright.shape


def test_film_look_never_clips():
    for level in (0, 255):
        o = film_look.film_look(np.full((180, 320, 3), level, np.uint8))
        assert 0 < o.min() and o.max() < 255, "blacks lifted, whites just under the maximum"
    noise = np.random.default_rng(1).integers(0, 256, (180, 320, 3), dtype=np.uint8)
    o = film_look.film_look(noise)
    assert ((o == 0) | (o == 255)).mean() < 0.01


def test_film_look_corners_and_colours():
    grey = film_look.film_look(np.full((360, 640, 3), 128, np.uint8))
    assert grey[180, 320].mean() - grey[2, 2].mean() > 8, "the corners are darker than the centre"
    assert np.abs(grey[180, 320].astype(int) - grey[180, 320].mean()).max() <= 1, "grey stays grey"
    spread = lambda a: float((a.max(2).astype(int) - a.min(2)).mean())
    blue = np.full((360, 640, 3), (220, 110, 40), np.uint8)
    red = np.full((360, 640, 3), (40, 110, 220), np.uint8)
    assert spread(film_look.film_look(blue)) < spread(film_look.film_look(red)) < spread(red), "vivid colours are held back, blue more than the others"
    assert spread(film_look.film_look(blue, 0.0)) > spread(film_look.film_look(blue, 1.0)), "strength 0: no colour restraint"


def test_film_look_same_at_all_sizes(film):
    small, large = (film_look.film_look(photo(film, "DEMO_0001", size)) for size in (480, 1920))
    assert np.abs(reduced(small) - reduced(large)).mean() < 1.0


def test_film_look_old_name(film):
    a = photo(film, "DEMO_0002", 320)
    assert np.array_equal(film_look.pellicule(a), film_look.film_look(a))
    assert np.array_equal(film_look.pellicule(a, force=0.4), film_look.film_look(a, strength=0.4))
    from pellicule import pellicule as old_import  # the way montages wrote it

    assert old_import is film_look.pellicule


def test_film_look_tool(trial, run):
    assert succeeded(run(trial, "film_look", "originaux/DEMO_0001.jpg", "work/look.jpg")) == ""
    o = image(trial + "/work/look.jpg")
    assert o.shape == (1200, 1800, 3)
    expected = film_look.film_look(cv2.imread(trial + "/originaux/DEMO_0001.jpg"))
    assert np.abs(o.astype(int) - expected).mean() < 2, "the tool writes what the library computes (within JPEG)"
    succeeded(run(trial, "film_look", "originaux/DEMO_0001.jpg", "work/look.png", "--strength", "0.3"))
    assert np.array_equal(image(trial + "/work/look.png"), film_look.film_look(cv2.imread(trial + "/originaux/DEMO_0001.jpg"), 0.3))
    failed(run(trial, "film_look", "originaux/NOWHERE.jpg", "work/look.jpg"), "image not found", "NOWHERE")
    failed(run(trial, "film_look", "originaux/DEMO_0001.jpg", "no_such_folder/look.jpg"), "cannot write")
    failed(run(trial, "film_look", "originaux/DEMO_0001.jpg"), "usage: atelier film_look")


# ---------------------------------------------------------------- gilding


def letters_mask(width=640, height=360):
    """Return a mask as the 3D pass writes it: alpha = the letters, R lighting, G height (1 at the top), B place in the word."""
    M = np.zeros((height, width, 4), np.uint8)
    cv2.putText(M, "OR", (width * 3 // 16, height * 13 // 18), cv2.FONT_HERSHEY_DUPLEX, height / 51, (255, 255, 255, 255), height // 15, cv2.LINE_AA)
    M[..., 0] = np.linspace(0, 255, width)[None]
    M[..., 1] = np.linspace(255, 0, height)[:, None]
    M[..., 2] = 200
    return M


def test_gild(film):
    img = cv2.resize(photo(film, "DEMO_0001"), (640, 360))
    M = letters_mask()
    untouched = img.copy()
    o = gilding.gild(img, M, 0.5)
    assert o.shape == img.shape and o.dtype == np.uint8 and np.array_equal(img, untouched)
    inside = M[..., 3] == 255
    blue, green, red = means(o[inside])
    assert red > green > blue and red > 200 and blue < 150, "the letters are gold"
    assert means(o[inside]) == pytest.approx([105.9, 195.7, 233.9], abs=2.0), "the gold has changed"
    assert np.array_equal(o[:40], img[:40]), "far from the letters the image is untouched"
    assert not np.array_equal(gilding.gild(img, M, 0.2), gilding.gild(img, M, 0.8)), "the glint moves with u"
    assert gilding.dorer is gilding.gild and gilding.OR is gilding.GOLD


def test_gild_glint_crosses_the_word(film):
    img = np.zeros((360, 640, 3), np.uint8)
    M = letters_mask()
    inside = M[..., 3] == 255
    brightest = lambda u: float(np.argmax(np.where(inside, gilding.gild(img, M, u).sum(2), 0).sum(0)))
    assert brightest(0.3) < brightest(0.6), "from left to right"


def test_gild_without_usable_mask(film):
    img = cv2.resize(photo(film, "DEMO_0001"), (640, 360))
    M = letters_mask()
    assert gilding.gild(img, None, 0.5) is img
    assert gilding.gild(img, M[..., :3], 0.5) is img, "no transparency channel"
    assert gilding.gild(img, M * 0, 0.5) is img, "no letter at all"


def test_gild_same_at_all_sizes(film):
    """A mask of another size is resized to the image, and shadow and glow follow the image size."""
    small = gilding.gild(cv2.resize(photo(film, "DEMO_0001"), (640, 360)), letters_mask(), 0.5)
    large = gilding.gild(cv2.resize(photo(film, "DEMO_0001", 1800), (1920, 1080)), letters_mask(640, 360), 0.5)
    assert large.shape == (1080, 1920, 3)
    assert np.abs(reduced(small) - reduced(large)).mean() < 3.0


# ---------------------------------------------------------------- sharpness


def test_sharpness(trial, run):
    out = succeeded(run(trial, "sharpness"))
    assert "sharpness: median" in out and "12 photos" in out
    scores = json.load(open(trial + "/work/nettete.json"))
    assert sorted(scores) == [n + ".jpg" for n in PHOTOS], "the photos of the index, not every file of originaux/"
    assert all(v > 0 for v in scores.values())
    assert min(scores, key=scores.get) == "DEMO_0003.jpg", "the blurred photo has the lowest score"
    assert scores["DEMO_0003.jpg"] < 0.5 * sorted(scores.values())[1]
    sheet = image(trial + "/work/floues_controle.jpg")
    assert sheet.shape[1] == 10 * 256 and sheet.shape[0] % 190 == 0, "a small film used to crash here: the last row is now padded"
    assert sheet[:171, :256].std() > 5


def test_sharpness_without_index(bare, run):
    failed(run(bare, "sharpness"), "index", "atelier index")


def test_sharpness_to_show():
    from atelier.image import sharpness

    scores = {f"{i:03d}.jpg": float(i) for i in range(200)}
    shown = sharpness.to_show(scores)
    assert len(shown) == 100 and [n for _, n in shown[:40]] == list(range(40)), "the 40 most blurred first"
    assert [n for _, n in shown[40:60]] == list(range(8, 28)) and shown[-1] == ("049.jpg", 49.0)
    assert len(sharpness.to_show({"a.jpg": 1.0, "b.jpg": 2.0})) == 8, "a small film: the same photos come back, nothing fails"


# ---------------------------------------------------------------- panorama


def test_panorama(trial, run):
    """Two overlapping halves of a demo photo are put back together."""
    out = succeeded(run(trial, "panorama", "pano.jpg", "PANO_left.jpg", "PANO_right.jpg"))
    assert out.startswith("pano.jpg ")
    pano = image(trial + "/visuels/pano.jpg")
    whole = cv2.imread(trial + "/originaux/DEMO_0001.jpg")
    assert abs(pano.shape[1] - 1800) < 60 and abs(pano.shape[0] - 1200) < 60, "the size of the whole photo, within the cropping"
    assert (pano.sum(2) < 12).mean() < 0.002, "no black border left"
    assert np.abs(reduced(pano) - reduced(whole)).mean() < 6, "it looks like the whole photo"
    assert np.abs(means(pano) - means(whole)).max() < 4, "in the colours of the originals"


def test_panorama_errors(trial, run):
    failed(run(trial, "panorama", "pano.jpg", "PANO_left.jpg"), "at least two")
    failed(run(trial, "panorama", "pano.jpg", "PANO_left.jpg", "NOWHERE.jpg"), "photo not found", "NOWHERE.jpg")
    failed(run(trial, "panorama", "fail.jpg", "DEMO_0001.jpg", "DEMO_0002.jpg"), "stitching failed")
    assert not os.path.exists(trial + "/visuels/fail.jpg")


def test_panorama_crop():
    o = np.zeros((300, 500, 3), np.uint8)
    o[40:260, 30:480] = 180
    o[40:70, 30:200] = 0  # a black notch in the top left corner
    cropped = panorama.crop(o)
    assert (cropped.sum(2) > 12).mean() > 0.995 and cropped.shape[0] >= 185 and cropped.shape[1] >= 440
    assert panorama.crop(np.zeros((40, 40, 3), np.uint8)).size == 0 or True, "an all-black image does not loop or fail"
    full = np.full((50, 80, 3), 90, np.uint8)
    assert panorama.crop(full).shape == full.shape


def test_panorama_match_colors():
    ramp = lambda low, high, width: cv2.merge([np.repeat(np.linspace(low, high, width).astype(np.uint8)[None], 60, 0)] * 3)
    original = ramp(50, 150, 800)
    shifted = ramp(90, 230, 500)  # what stitching may do: lighter, more contrasted
    o = panorama.match_colors(shifted.copy(), [original])
    assert abs(float(o.mean()) - float(original.mean())) < 2 and abs(int(o.min()) - 50) <= 2 and abs(int(o.max()) - 150) <= 2
    assert (np.diff(o[0, :, 0].astype(int)) >= 0).all(), "the order of the tones is kept"
    assert o.max() <= original.max(), "the brightest tone does not jump to white, as it used to"


# ---------------------------------------------------------------- lettering: the mesh of a title


def test_lettering(tmp_path, capsys):
    points, faces, width = lettering.build("AB", str(tmp_path / "title.npz"), N=120)
    assert "AB points" in capsys.readouterr().out
    mesh = np.load(tmp_path / "title.npz")
    v, f, front = mesh["v"], mesh["f"], int(mesh["nf"])
    assert v.dtype == np.float32 and v.shape == (points, 3) and f.dtype == np.int32 and f.shape == (faces, 4)
    assert points % 2 == 0 and 0 <= f.min() and f.max() < points and 0 < front < faces
    half = points // 2
    assert (v[:half, 2] >= 0).all() and v[:half, 2].max() > 0.02, "the engraved front rises towards the middle of the strokes"
    assert (v[half:, 2] == np.float32(-0.2)).all() and np.array_equal(v[:half, :2], v[half:, :2]), "the back is flat, under the front"
    assert f[:front].max() < half, "the first faces are those of the front"
    assert float(mesh["large"]) == pytest.approx(width) and 1.5 < width < 3
    assert v[:, 1].max() == pytest.approx(1.0, abs=0.06) and abs(v[:, 1].min()) < 0.06, "a capital is 1 high and stands on the baseline"
    assert abs(v[:, 0].min() + v[:, 0].max()) < 0.2, "the word is centred"
    assert lettering.fabriquer is lettering.build


def test_lettering_same_shape_at_all_sizes(tmp_path):
    """The margin and the smoothing follow the drawing size: a finer drawing gives the same letters, with more points."""
    coarse = lettering.build("AB", str(tmp_path / "coarse.npz"), N=115)
    fine = lettering.build("AB", str(tmp_path / "fine.npz"), N=230)
    assert fine[0] > 3.5 * coarse[0] and fine[2] == pytest.approx(coarse[2], rel=0.03)
    a, b = np.load(tmp_path / "coarse.npz")["v"], np.load(tmp_path / "fine.npz")["v"]
    assert a[:, 2].max() == pytest.approx(b[:, 2].max(), abs=0.006), "same depth of engraving"


def test_lettering_weight(tmp_path):
    light = lettering.build("I", str(tmp_path / "light.npz"), weight=400, N=120)
    black = lettering.build("I", str(tmp_path / "black.npz"), weight=900, N=120)
    assert black[0] > light[0], "a heavier letter has more points"


def test_lettering_tool(trial, run):
    assert "TOP points" in succeeded(run(trial, "lettering", "TOP", "work/title.npz", "700", "120"))
    assert set(np.load(trial + "/work/title.npz").files) == {"v", "f", "nf", "large"}
    failed(run(trial, "lettering", " ", "work/empty.npz"), "empty")
    failed(run(trial, "lettering", "TOP", "work/tiny.npz", "900", "10"), "PIXELS")
    failed(run(trial, "lettering", "TOP"), "usage: atelier lettering")
    with pytest.raises(SystemExit, match="font not found"):
        lettering.build("A", "unused.npz", font="/no/such/font.ttf")


# ---------------------------------------------------------------- plain_backdrop: a plain night background


def test_background():
    a = plain_backdrop.background(640)
    assert a.shape == (360, 640, 3) and a.dtype == np.uint8
    assert np.array_equal(a, plain_backdrop.background(640)), "the same at every call"
    assert not np.array_equal(a, plain_backdrop.background(640, seed=12))
    sky, horizon, ground = a[:40].mean(), a[250:270].mean(), a[330:].mean()
    assert ground < sky < 40 < horizon, "dark sky, light haze on the horizon, black ground"
    assert means(a)[0] > means(a)[2], "a blue night"
    assert means(a) == pytest.approx([53.1, 39.7, 27.9], abs=1.5), "the background has changed"


def test_background_same_at_all_sizes():
    small, large = plain_backdrop.background(640), plain_backdrop.background(1280)
    assert large.shape == (720, 1280, 3)
    assert np.abs(reduced(small) - reduced(large)).mean() < 3.0


def test_plain_backdrop_tool(trial, run):
    assert "visuels/depot.png 640 x 360" in succeeded(run(trial, "plain_backdrop", "--width", "640"))
    assert np.array_equal(image(trial + "/visuels/depot.png"), plain_backdrop.background(640))
    assert image(trial + "/work/fond_sobre.jpg").shape == (720, 1280, 3)
    succeeded(run(trial, "plain_backdrop", "night.png", "--width", "320", "--seed", "5"))
    assert image(trial + "/visuels/night.png").shape == (180, 320, 3)
    failed(run(trial, "plain_backdrop", "--width", "100"), "--width")
    failed(run(trial, "plain_backdrop", "night.xyz", "--width", "320"), "cannot write")
    os.remove(trial + "/visuels/depot.png")
    os.remove(trial + "/visuels/night.png")


# ---------------------------------------------------------------- split_visuals: cutting a sheet of illustrations


def test_split_visuals(trial, run):
    failed(run(trial, "split_visuals"), "no .png sheet")
    sheet = np.full((1536, 2816, 3), (200, 225, 240), np.uint8)  # cream background
    cv2.circle(sheet, (500, 400), 260, (40, 60, 200), -1, cv2.LINE_AA)
    cv2.circle(sheet, (500, 400), 120, (250, 250, 250), -1, cv2.LINE_AA)  # a light inside, which must stay opaque
    cv2.rectangle(sheet, (1300, 200), (1900, 700), (60, 140, 40), -1)
    cv2.ellipse(sheet, (800, 1150), (420, 220), 15, 0, 360, (150, 60, 30), -1, cv2.LINE_AA)
    cv2.circle(sheet, (2700, 1450), 40, (250, 250, 255), -1, cv2.LINE_AA)  # the mark of an image generator, bottom right
    cv2.circle(sheet, (1500, 1300), 30, (0, 0, 255), -1)  # a crumb
    cv2.imwrite(trial + "/visuels/animals.png", sheet)
    try:
        assert "3 elements" in succeeded(run(trial, "split_visuals", "animals.png"))
        files = sorted(os.listdir(trial + "/visuels/el"))
        assert files == ["animals_0.png", "animals_1.png", "animals_2.png"], "the mark and the crumb are left out"
        disc, square, oval = (image(f"{trial}/visuels/el/{f}", cv2.IMREAD_UNCHANGED) for f in files)
        assert disc.shape[2] == 4 and 2 * 520 < disc.shape[0] < 2 * 570 and 2 * 520 < disc.shape[1] < 2 * 570, "enlarged twice, with a small margin"
        assert disc[5, 5, 3] == 0 and disc[disc.shape[0] // 2, disc.shape[1] // 2, 3] == 255, "transparent corner, opaque light centre"
        assert tuple(disc[disc.shape[0] // 2, 150, :3]) == pytest.approx((40, 60, 200), abs=3)
        assert square.shape[1] > square.shape[0] and oval.shape[1] > 1.5 * oval.shape[0], "sorted by row, then from left to right"
        assert image(trial + "/work/elements.jpg").shape == (320, 6 * 320, 3)
        assert "3 elements" in succeeded(run(trial, "split_visuals")), "without argument: every sheet of visuels/"
        failed(run(trial, "split_visuals", "nothing.png"), "sheet not found")
        cv2.imwrite(trial + "/visuels/plain.png", np.full((600, 800, 3), 128, np.uint8))
        failed(run(trial, "split_visuals", "plain.png"), "no element found")
    finally:
        for f in ("animals.png", "plain.png"):
            if os.path.exists(f"{trial}/visuels/{f}"):
                os.remove(f"{trial}/visuels/{f}")
        shutil.rmtree(trial + "/visuels/el", ignore_errors=True)


# ---------------------------------------------------------------- extend: a photo extended by an AI


def test_extend(trial, run):
    """The "AI" image is the photo at half size inside a mirrored surround with a colour cast: the real pixels come back at full size."""
    original = cv2.imread(trial + "/originaux/TEXTURE.jpg")
    half = cv2.resize(original, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    extended = cv2.copyMakeBorder(half, 120, 260, 300, 300, cv2.BORDER_REFLECT)
    cv2.imwrite(trial + "/work/ai.png", np.clip(extended.astype(np.float32) * [1.06, 1.0, 0.95], 0, 255).astype(np.uint8))
    out = succeeded(run(trial, "extend", "TEXTURE", "work/ai.png"))
    assert "matching points" in out and "60 % of the width" in out
    long = image(trial + "/visuels/TEXTURE_long.png")
    assert abs(long.shape[1] - 3000) <= 6 and abs(long.shape[0] - int(1960 * 0.83)) <= 6, "the AI image at the scale of the original, its bottom cut off"
    middle = long[240 + 100 : 240 + 1100, 600 + 100 : 600 + 1700].astype(int)
    expected = enhance.improve(original, "TEXTURE")[100:1100, 100:1700]
    assert np.abs(middle - expected).mean() < 3, "the middle is the real photo, as `enhance` shows it"
    succeeded(run(trial, "extend", "TEXTURE", "work/ai.png", "--keep", "1"))
    assert abs(image(trial + "/visuels/TEXTURE_long.png").shape[0] - 1960) <= 6
    os.remove(trial + "/visuels/TEXTURE_long.png")


def test_extend_errors(trial, run):
    failed(run(trial, "extend", "NOWHERE", "work/ai.png"), "unknown photo: NOWHERE")
    failed(run(trial, "extend", "TEXTURE", "work/no_such_image.png"), "AI image not found")
    cv2.imwrite(trial + "/work/unrelated.png", np.full((600, 900, 3), 128, np.uint8))
    failed(run(trial, "extend", "TEXTURE", "work/unrelated.png"), "located")
    failed(run(trial, "extend", "TEXTURE", "work/unrelated.png", "--keep", "2"), "--keep")
    assert not os.path.exists(trial + "/visuels/TEXTURE_long.png")
