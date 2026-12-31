"""The engine as a front door: the names it hands on, the hooks it forwards to `settings`, the views it sends to other processes."""

import pickle
import subprocess
import sys

import numpy as np
import pytest

from atelier import project  # noqa: F401  (turns the French names on)
from atelier.core import blends, engine, finishing, photos, settings, typeset, video_views

# What `atelier.core.engine` exported when it was one module (the commit before the split): nothing may be lost,
# because montages and themes do `from moteur import *` and reach for any of these names.
PUBLIC = """
BANDES Black Burst CINE CarteRelief Clip D Diorama Dolly EXTRA Ecran FINIR FPS Glisse Image ImageDraw ImageFont Noir POLICES Pano Photo RATIO Rafale
ReliefMap Slide Split Travelling Video Visual Visuel bloom class_key couches cv2 dust ease_out eclat ecrire etiquette find_sun finir finish flou_dir
fondre font functools glow glyph label largeur layers lettre lisse lumiere math motion_blur np os overlay pastille pin police poussiere project rayons
rays smooth soleil_de sort subprocess text_width transition write_text zoomed zoomer
""".split()
PRIVATE = """
_couches _diorama _dust_seeds _ease_in_out _grain_frames _layers _map_frame _map_meta _pano _photo_size _pin_art _subject_box _track_frame _track_meta
_va _video_lut _vignette _visual
""".split()
HOOKS = ("FPS", "D", "POLICES", "EXTRA", "BANDES", "FINIR", "CINE", "RATIO")
VIEWS = "Photo Slide Dolly Pano Black Split Burst Video Clip Visual Diorama ReliefMap".split()


@pytest.fixture
def restored():
    """the engine without any theme for the time of a test, then the hooks as they were: a hook is set for the whole process,
    and another test of this session may have imported a theme"""
    before = {name: getattr(settings, name) for name in HOOKS}
    fonts, extra = dict(settings.POLICES), dict(settings.EXTRA)
    settings.BANDES, settings.FINIR, settings.CINE, settings.RATIO, settings.FPS = None, None, False, 2.0, 30
    yield
    for name, value in before.items():
        setattr(settings, name, value)
    settings.POLICES.clear(), settings.POLICES.update(fonts)
    settings.EXTRA.clear(), settings.EXTRA.update(extra)


def frame(value=120, W=160, H=90):
    return np.full((H, W, 3), value, np.uint8)


# ---------- the names


def test_the_engine_hands_on_every_name_it_always_did():
    assert sorted(engine.__all__) == sorted(PUBLIC), "the public names of the engine changed"
    assert not [name for name in PUBLIC + PRIVATE if not hasattr(engine, name)]
    names = {}
    exec("from atelier.core.engine import *", names)
    assert sorted(n for n in names if n != "__builtins__") == sorted(PUBLIC), "`from engine import *` no longer gives the same names"
    exec("from moteur import *", french := {})
    assert all(french[name] is names[name] for name in PUBLIC)


def test_the_hooks_are_listed_once():
    assert settings.HOOKS == HOOKS
    assert all(name in dir(engine) and name not in vars(engine) for name in HOOKS), "a hook kept in the engine itself would hide the one of settings"


def test_the_code_moved_but_the_objects_are_the_same():
    from atelier.core import depth_views, lighting, photo_views, relief_view, screen_views, tweens, view_keys

    homes = {
        photo_views: "Photo Slide Dolly Pano _layers _subject_box _photo_size _pano",
        screen_views: "Black Split Burst",
        video_views: "Video Clip _video_lut",
        depth_views: "Visual Diorama _visual _diorama _track_frame _track_meta",
        relief_view: "ReliefMap _map_frame _map_meta",
        typeset: "font glyph write_text text_width label pin _pin_art",
        lighting: "glow dust find_sun bloom rays _dust_seeds",
        finishing: "finish _vignette _grain_frames",
        blends: "overlay transition motion_blur zoomed",
        tweens: "smooth ease_out _ease_in_out",
        view_keys: "class_key",
    }
    for module, names in homes.items():
        for name in names.split():
            assert getattr(engine, name) is getattr(module, name), name
            assert getattr(module, name).__module__ == module.__name__, f"{name} must be defined in {module.__name__}, not aliased there"


# ---------- the hooks


@pytest.mark.parametrize("name", HOOKS)
def test_a_hook_is_one_variable_whatever_the_name_it_is_reached_by(name, restored):
    import moteur

    assert moteur is engine
    first, second, third = object(), object(), object()
    setattr(engine, name, first)
    assert getattr(settings, name) is first and getattr(moteur, name) is first and getattr(engine, name) is first
    setattr(moteur, name, second)
    assert getattr(settings, name) is second and getattr(engine, name) is second
    setattr(settings, name, third)
    assert getattr(engine, name) is third and getattr(moteur, name) is third


def test_assignment_statements_like_the_themes_write_them(restored):
    import moteur

    engine.BANDES = 2.35
    assert settings.BANDES == 2.35 and moteur.BANDES == 2.35
    moteur.BANDES = 0
    assert settings.BANDES == 0 and engine.BANDES == 0
    moteur.CINE, moteur.RATIO = True, 2.39
    assert (settings.CINE, settings.RATIO) == (True, 2.39)
    engine.POLICES["trial"] = engine.POLICES["rond"]
    moteur.EXTRA.update(trial=lambda A, B, e: B)
    assert "trial" in settings.POLICES and "trial" in settings.EXTRA
    assert engine.POLICES is settings.POLICES is moteur.POLICES and engine.EXTRA is settings.EXTRA
    engine.EXTRA = {"other": lambda A, B, e: A}  # a new dictionary instead of a new entry
    assert settings.EXTRA is engine.EXTRA and list(settings.EXTRA) == ["other"]


def test_an_imported_hook_is_a_copy_as_before(restored):
    engine.BANDES = 2.35
    from atelier.core.engine import BANDES as copied

    engine.BANDES = 1.85
    assert copied == 2.35 and engine.BANDES == 1.85, "`from engine import BANDES` keeps the value of the moment of the import"


def test_bars_set_through_the_engine_are_drawn_by_the_finish(restored):
    assert finishing.finish(frame())[:5].min() > 100, "no bars by default"
    engine.BANDES = 2.35
    o = finishing.finish(frame())
    bar = round((90 - 160 / 2.35) / 2)
    assert o[:bar].max() == 0 and o[-bar:].max() == 0 and o[bar + 1 : -bar - 1].min() > 100
    wide = photos.framing.__wrapped__("DEMO_0003", 16 / 9)  # not the cached one: its value would outlive this test
    engine.BANDES = None
    assert wide[2] < photos.framing.__wrapped__("DEMO_0003", 16 / 9)[2], "between the bars, the subject cannot be zoomed as much"


def test_a_finish_set_through_the_french_name_replaces_the_finish(restored):
    import moteur

    moteur.FINIR = lambda o, t: np.full_like(o, int(t))
    assert finishing.finish(frame(), 7.0).tolist() == frame(7).tolist()
    assert engine.finish(frame(), 3.0).max() == 3


def test_a_transition_added_through_the_engine_is_used_by_the_blend(restored):
    A, B = frame(10), frame(200)
    calls = []
    engine.EXTRA["fondu"] = lambda a, b, e: calls.append(e) or np.full_like(a, 99)
    assert blends.transition(A, B, 1.7, "fondu").max() == 99 and calls == [1.0], "an added transition comes first, and e is clamped"
    del engine.EXTRA["fondu"]
    assert 100 < blends.transition(A, B, 0.5, "fondu").mean() < 110


def test_a_font_added_through_the_engine_is_found_by_the_text(restored):
    with pytest.raises(KeyError):
        typeset.font("trial", 20)
    engine.POLICES["trial"] = engine.POLICES["bask"]
    assert typeset.font("trial", 20).size == 20
    assert typeset.text_width("ATELIER", "trial", 0.1) == typeset.text_width("ATELIER", "bask", 0.1)


def test_cinema_mode_set_through_the_engine(restored):
    plain = typeset.label(frame(0, 320, 180), "NAME", 2.0, 2.0, 320, 180)
    engine.CINE, engine.RATIO = True, 2.0
    raised = typeset.label(frame(0, 320, 180), "NAME", 2.0, 2.0, 320, 180)
    rows = lambda o: np.where(o.max((1, 2)) > 0)[0]
    assert rows(raised).mean() < rows(plain).mean() - 10, "in cinema mode the label stands above the bar"
    o = finishing.finish(frame(120, 320, 180))
    assert o[:9].max() == 0 and o[-9:].max() == 0 and o[90, 160].min() > 60, "bars at the ratio of the cinema mode"
    engine.RATIO = 3.2
    assert finishing.finish(frame(120, 320, 180))[:39].max() == 0


def test_frame_rate_and_film_folder_set_through_the_engine(restored, tmp_path):
    still = frame(120)
    same = lambda a, b: np.array_equal(a, b)
    assert not same(finishing.finish(still.copy(), 0.035), finishing.finish(still.copy(), 0.0)), "at 30 frames per second, 0.035 s is the second frame"
    engine.FPS = 25
    assert same(finishing.finish(still.copy(), 0.035), finishing.finish(still.copy(), 0.0)), "at 25 frames per second it is still the first"
    engine.D = str(tmp_path)
    assert video_views.Video("9001", 0, 2).dossier() == f"{tmp_path}/work/video/9001_0_2"


def test_a_theme_sets_the_engine_for_the_whole_process(film, env):
    """in its own process: the wide format and the transitions of a real theme, read where the engine now keeps them"""
    code = (
        "from atelier import project\n"
        "import saga, moteur\n"
        "from atelier.core import engine, settings, finishing, blends\n"
        "import numpy as np\n"
        "assert moteur is engine and settings.BANDES == engine.BANDES == 2.35, settings.BANDES\n"
        "assert 'luma' in settings.EXTRA and settings.EXTRA is engine.EXTRA\n"
        "o = finishing.finish(np.full((90, 160, 3), 200, np.uint8))\n"
        "assert o[:10].max() == 0 and o[45].min() > 150\n"
        "A, B = np.zeros((90, 160, 3), np.uint8), np.full((90, 160, 3), 200, np.uint8)\n"
        "assert blends.transition(A, B, 1.0, 'luma').mean() > 150\n"
        "print('ok')"
    )
    r = subprocess.run([sys.executable, "-c", code], cwd=film, env=env, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr[-1200:]


# ---------- views travel between processes


@pytest.mark.parametrize("name", VIEWS)
def test_a_view_class_pickles_from_its_new_module(name):
    cls = getattr(engine, name)
    assert cls.__module__.startswith("atelier.core.") and cls.__module__ != "atelier.core.engine"
    assert pickle.loads(pickle.dumps(cls)) is cls
    assert pickle.loads(f"catelier.core.engine\n{name}\n.".encode()) is cls, "a pickle that names the engine still finds the class"


def test_views_and_functions_survive_a_round_trip():
    views = [
        engine.Photo("DEMO_0001", sens="gauche", lum=0.4),
        engine.Slide("DEMO_0002", "haut"),
        engine.Dolly("DEMO_0003", horizon=0.5),
        engine.Pano("visuels/pano.jpg", x1=0.8),
        engine.Black((1, 2, 3)),
        engine.Split([(engine.Black(), 0, 0, 1, 1, 0.0, "g")]),
        engine.Burst([engine.Black(), engine.Black((9, 9, 9))], [0.0, 0.5]),
        engine.Video("9001", 0, 2, vitesse=0.5),
        engine.Visual("illus", horizon=0.5),
        engine.Diorama("demo", None, file=0.3),
        engine.ReliefMap("map", 1, 40, [("a", "A", 0.0, 0.5, None)]),
    ]
    for view in views:
        copy = pickle.loads(pickle.dumps(view))
        assert type(copy) is type(view) and vars(copy).keys() == vars(view).keys()
    assert vars(pickle.loads(pickle.dumps(views[0]))) == vars(views[0])
    for function in (engine.write_text, engine.transition, engine.glow, engine.finish, engine.ecrire, engine.zoomer):
        assert pickle.loads(pickle.dumps(function)) is function


def test_a_view_is_computed_in_another_process(film):
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(1) as pool:
        o = pool.submit(engine.Black((10, 20, 30)).image, 0.0, 1.0, 32, 18).result()
    assert o.shape == (18, 32, 3) and o[0, 0].tolist() == [10, 20, 30]
