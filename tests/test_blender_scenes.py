"""test_blender_scenes.py: every Blender scene starts, builds its scene and writes a frame.

    ATELIER_TEST_BLENDER=1 python -m pytest -q tests/test_blender_scenes.py

Skipped unless ATELIER_TEST_BLENDER=1 is set and `blender` is on PATH: these tests load the graphics card. One test =
one scene of blender/, at 160 x 90 with 2 samples, one frame. What is checked: the script finds its modules and its
data, accepts its scenario, and the frame it writes is not empty. Not whether the picture is beautiful.

Each run goes through the job queue (atelier/render/queue.py) and through the registry shared by the whole machine,
NOT the private registry of the test session (tests/conftest.py): another film may be rendering, and two renders on
the graphics card freeze the Mac. A test therefore waits for its turn, up to ATELIER_TEST_BLENDER_WAIT seconds (1800
by default), and is skipped if the turn does not come or if the watchdog of the queue stops the job (exit code 75).
Once started, a job has five minutes.

When other renders keep the queue busy, fifty turns are fifty waits. Give the whole suite ONE turn instead: run
pytest itself inside the queue, and the scenes follow one another in that turn (about a quarter of an hour of
graphics card, which the watchdog still guards):

    ATELIER_TEST_BLENDER=1 python -m atelier.render.queue python -m pytest -q tests/test_blender_scenes.py

Scenarios: tests/blender_scenarios/<test name>.json, written by make_scenarios.py in that folder. Pictures: drawn by
smoke_pictures.py into the folder Blender is started from. Scenes that read the shared data (data/ at the root of the
repository: elevation, materials, skies, figurine textures) are skipped when it is absent. Nothing is written into
data/ or into blender/: the scenes that write next to their own script run from a copy.
"""

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time

import pytest

from atelier import paths
from atelier.render import queue

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BLENDER = ROOT + "/blender"
SCENARIOS = HERE + "/blender_scenarios"
SHARED = queue.registry_format(paths.CACHE + "/registry_format.json")  # the registry every film of this machine shares, and its words
WAIT = int(os.environ.get("ATELIER_TEST_BLENDER_WAIT", 1800))  # seconds a test may wait for its turn
RUN = 300  # seconds a job may run once started
W, H, SAMPLES = 160, 90, 2

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(os.environ.get("ATELIER_TEST_BLENDER") != "1", reason="set ATELIER_TEST_BLENDER=1 to run the Blender scenes"),
    pytest.mark.skipif(shutil.which("blender") is None, reason="blender is not on PATH"),
]


# ---------- the scenes: script, arguments after "--", frames expected ("{scn}", "{out}", "{copy}" are filled in by the test)
def scene(name, script, args, frames, flags=(), data=(), scenario=None, copy=False):
    """One smoke run. frames: files expected, relative to the output folder unless they start with "{copy}".
    data: folders of data/ the scene reads. scenario: file to use instead of blender_scenarios/<name>.json.
    copy: run the script from a private copy of blender/, because it reads or writes next to itself."""
    return pytest.param(dict(name=name, script=script, args=args, frames=frames, flags=flags, data=data, scenario=scenario, copy=copy), id=name)


def bricks(name, script, frame=60, data=(), **more):
    """bricks/brick_toolbox.py and paper/paper_studio.py: scenario out_dir i0 i1 W H samples -> out_dir/NNNN.jpg"""
    return scene(name, script, ["{scn}", "{out}", frame, frame + 1, W, H, SAMPLES], [f"{frame:04d}.jpg"], data=data, **more)


paper = bricks


def light(name, script):
    """lib/bl_setup.py frame_list_args: scenario out_dir 0,1,2… W H samples, with --factory-startup"""
    return scene(name, script, ["{scn}", "{out}", "2", W, H, SAMPLES], ["0002.jpg"], flags=["--factory-startup"])


def flight(name, script, frame, data, kind="jpg"):
    """lib/bl_setup.py frame_range_args: scenario out/ start end W H samples frame_step -> out/iNNNN.jpg"""
    return scene(name, script, ["{scn}", "{out}", frame, frame + 1, W, H, SAMPLES, 1], [f"i{frame:04d}.{kind}"], data=data)


FIGURINES = ("bricks/tex",)  # the faces and clothes of the two figurines
PHOTOS = ["img/p1.jpg", "img/p2.jpg", "img/p3.jpg"]
SCENES = [
    # bricks
    bricks("city", "bricks/city.py", 150),
    bricks("city_with_figurines", "bricks/city_with_figurines.py", 100, FIGURINES),
    bricks("mosaic", "bricks/mosaic.py"),
    bricks("balloon_arch", "bricks/balloon_arch.py"),
    bricks("title", "bricks/title.py"),
    bricks("title_with_car", "bricks/title_with_car.py", data=FIGURINES),
    bricks("display_cases", "bricks/display_cases.py"),
    bricks("display_cabinet", "bricks/display_cabinet.py", data=FIGURINES),
    bricks("fans", "bricks/fans.py", data=FIGURINES),
    bricks("figurine_photo", "bricks/figurine_photo.py", data=FIGURINES),
    bricks("speech_objects", "bricks/speech_objects.py", data=FIGURINES),
    bricks("tiger_surprise", "bricks/tiger_surprise.py", data=FIGURINES),
    bricks("thread_to_bricks_beetle", "bricks/thread_to_bricks.py", 100, FIGURINES, scenario=BLENDER + "/bricks/scenarios/thread_to_bricks_beetle.json"),
    bricks("thread_to_bricks_crossing", "bricks/thread_to_bricks.py", 100, FIGURINES, scenario=BLENDER + "/bricks/scenarios/thread_to_bricks_crossing.json"),
    bricks("brick_lanterns", "lanterns/brick_lanterns.py", 150),
    bricks("brick_lantern_garland", "lanterns/brick_lantern_garland.py", 90, FIGURINES),
    bricks("brick_car_street", "vehicles/brick_car_street.py", 100),
    scene("brick_car_profile", "vehicles/brick_car_profile.py", ["{scn}", "{out}", 0, 1, W, H, SAMPLES], ["0000.png"]),
    # paper and thread
    paper("popup_book", "paper/popup_book.py", 45),
    paper("paper_toys_accordion", "paper/paper_toys.py", 75),
    paper("paper_toys_flaps", "paper/paper_toys.py", 75),
    paper("paper_toys_wheel", "paper/paper_toys.py", 75),
    paper("paper_toys_flipbook", "paper/paper_toys.py", 75),
    paper("thread_sculpture", "thread/thread_sculpture.py", 75),
    paper("thread_writing", "thread/thread_writing.py", 75),
    paper("thread_flight", "thread/thread_flight.py", 75),
    paper("silk_fans", "thread/silk_fans.py", 75),
    paper("paper_tunnel_box", "thread/paper_tunnel_box.py", 75),
    paper("revolving_lantern", "lanterns/revolving_lantern.py", 75),
    paper("pleated_lanterns", "lanterns/pleated_lanterns.py", 45),
    # light
    light("balloon_tunnel", "light/balloon_tunnel.py"),
    light("lantern_field", "lanterns/lantern_field.py"),
    light("glass_bubbles", "light/glass_bubbles.py"),
    light("photo_relief", "light/photo_relief.py"),
    # terrain, temples, bridge
    flight("real_terrain", "terrain/real_terrain.py", 40, ("annapurna",)),
    flight("real_terrain_mist", "terrain/real_terrain.py", 40, ("annapurna",)),  # terrain/mist.py
    flight("real_terrain_towers", "terrain/real_terrain.py", 320, ("annapurna",)),  # terrain/tower_stack.py
    flight("real_terrain_bus", "terrain/real_terrain.py", 2, ("route",)),  # vehicles/bus.py, the road, the rivers
    flight("landscape", "terrain/landscape.py", 40, ("annapurna", "materials")),
    flight("landscape_water", "terrain/landscape.py", 40, ("annapurna",), "png"),
    flight("landscape_road", "terrain/landscape.py", 40, ("annapurna", "materials")),  # terrain/roadway.py, roadside.py, vehicles/coach.py
    flight("landscape_night_track", "terrain/landscape.py", 40, ("annapurna", "materials", "skies")),  # vehicles/pickup.py, vehicle_lights.py
    flight("landscape_boats", "terrain/landscape.py", 40, ("annapurna",)),  # vehicles/ferry.py, small_boat.py, terrain/hollows.py
    flight("lava_pit", "terrain/lava_pit.py", 20, ("materials", "skies")),
    flight("scale_model", "terrain/scale_model.py", 120, ("annapurna", "materials")),
    flight("prints_on_sand", "nature/prints_on_sand.py", 12, ("materials", "skies")),
    flight("standing_title", "terrain/standing_title.py", 84, ("skies",), "png"),
    flight("temple", "architecture/temple.py", 100, ()),
    flight("temple_realistic", "architecture/temple_realistic.py", 100, ("materials", "skies", "clouds")),
    flight("suspension_bridge", "architecture/suspension_bridge.py", 2, ("materials", "skies"), "png"),
    # scenes with their own arguments
    # made once and for all, then placed by terrain/landscape.py: a tiny simulation (4 frames, 24 cells), one cloud model
    scene("gas_simulation", "simulation/gas_simulation.py", ["{out}", "eruption", 4, 24, 0.15], ["noise/fluid_noise_0004.vdb", "data/fluid_data_0004.vdb"]),
    scene("cloud_models", "clouds/cloud_models.py", ["cumulus", "{out}", 2], ["cumulus_2.vdb"]),
    # a title in flames: a tiny bake (6 frames, 24 cells), then one frame rendered from that cache
    scene(
        "flaming_title_bake",
        "simulation/flaming_title.py",
        ["bake", "{out}", "AB", "--frames", 6, "--resolution", 24, "--cones", "A", "--ignite", 2],
        ["noise/fluid_noise_0006.vdb"],
    ),
    scene(
        "flaming_title",
        "simulation/flaming_title.py",
        ["render", "out/flaming_title_bake", "{out}", 4, 5, W, H, SAMPLES, "AB", "--frames", 6, "--cones", "A", "--ignite", 2],
        ["i0004.jpg"],
    ),
    scene("river_lanterns", "lanterns/river_lanterns.py", ["{out}", W, H, 10, 11, 60, SAMPLES, "img/sky.png", *PHOTOS], ["0010.jpg"]),
    scene("rice_paddy", "nature/rice_paddy.py", ["{out}", W, H, 10, 11, 60, SAMPLES, *PHOTOS], ["0010.jpg"]),
    scene("board_game", "maps/board_game.py", ["{scn}", "{out}", W, H, 1, 2, SAMPLES], ["0001.jpg"]),
    scene("niche_gallery", "architecture/niche_gallery.py", ["gallery", "{out}", 10, W, H, "5"], ["0005.jpg"]),
    scene("print_corridor", "architecture/print_corridor.py", ["prints", "{out}", 2, W, H], ["0001.jpg", "0002.jpg"]),
    scene("figures", "maps/figures.py", ["{scn}"], ["0001.png", "0002.png"]),  # its scenario says: "output": "out/figures/"
    # these read textures, or write their frames, next to their own script: run from a copy of blender/
    scene("savanna", "nature/savanna.py", [W, H, 10, 10, "{out}"], ["0010.jpg"], copy=True),
    scene("railway_track", "nature/railway_track.py", [1, 1, W, 40], ["{copy}/nature/track/0001.png", "{copy}/nature/track/meta.json"], copy=True),
    # frame 5, not 1: from frame 1 the script also computes the layer of place names for every frame, several minutes
    scene("toy_island_map", "maps/toy_island_map.py", [5, 5, W, H], ["{copy}/maps/map/0005.jpg"], copy=True),
    scene("route_overview_map", "maps/route_overview_map.py", [1, 1], ["{copy}/maps/europe/0001.jpg", "{copy}/maps/europe/screen.json"], copy=True),
]
# the frame loop that can be resumed (lib/bl_render_loop.py), once per toolbox that calls it
RESUMED = [
    pytest.param("mosaic", "bricks/mosaic.py", 60, id="brick_toolbox"),
    pytest.param("popup_book", "paper/popup_book.py", 45, id="paper_studio"),
    pytest.param("paper_tunnel_box", "thread/paper_tunnel_box.py", 75, id="thread_workshop"),
]


# ---------- the folder Blender is started from
@pytest.fixture(scope="session")
def work(tmp_path_factory):
    """the "film folder" of the smoke runs: drawn pictures, prepared folders, and scn/ for the scenarios"""
    sys.path.insert(0, SCENARIOS)
    import smoke_pictures

    folder = str(tmp_path_factory.mktemp("blender_scenes"))
    smoke_pictures.make(folder)
    os.makedirs(folder + "/scn")
    return folder


@pytest.fixture(scope="session")
def copy(work):
    """a private copy of blender/ (with data/ linked beside it), for the scenes that read or write next to their script"""
    import smoke_pictures

    folder = work + "/repo/blender"
    shutil.copytree(BLENDER, folder, ignore=shutil.ignore_patterns("__pycache__", ".DS_Store"))
    if os.path.isdir(ROOT + "/data"):
        os.symlink(ROOT + "/data", work + "/repo/data")
    smoke_pictures.textures(folder + "/nature/tex")  # a film brings its own textures there
    for f in ("nature/track", "maps/map", "maps/europe"):  # these scripts expect their output folder to exist
        os.makedirs(f"{folder}/{f}")
    return folder


def colours(picture, nx, ny):
    """the grid of #rrggbb colours of a picture, ny rows of nx, as atelier/themes/bricks.py mosaic() writes it"""
    import cv2

    small = cv2.resize(cv2.imread(picture), (nx, ny), interpolation=cv2.INTER_AREA)
    return [["#%02x%02x%02x" % tuple(int(v) for v in pixel[::-1]) for pixel in row] for row in small]


def filled(value, work):
    """a scenario with its two placeholders filled in (see make_scenarios.py)"""
    if isinstance(value, dict):
        return {k: filled(v, work) for k, v in value.items()}
    if isinstance(value, list):
        return [filled(v, work) for v in value]
    if isinstance(value, str) and value.startswith("colours:"):
        _, picture, size = value.split(":")
        return colours(f"{work}/{picture}", *map(int, size.split("x")))
    if isinstance(value, str):
        return value.replace("{DATA}", ROOT + "/data")
    return value


def scenario_file(work, name, source=None):
    """scn/<name>.json in the work folder, relative to it"""
    with open(source or f"{SCENARIOS}/{name}.json") as f:
        S = filled(json.load(f), work)
    with open(f"{work}/scn/{name}.json", "w") as f:
        json.dump(S, f)
    return f"scn/{name}.json"


# ---------- one job through the shared queue
def queue_environment():
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""), ATELIER_FILM="tests", ATELIER_QUEUE="gpu")
    for k in ("ATELIER_REGISTRY", "ATELIER_REGISTRY_FORMAT", "ATELIER_LOG", "ATELIER_THRESHOLD"):  # the shared registry, the normal watchdog
        env.pop(k, None)
    return env  # ATELIER_INSIDE_QUEUE is kept: set by the queue when pytest itself runs inside it, it means "your turn has come"


def running(pid):
    """True once the queue has given its turn to process pid"""
    try:
        with open(SHARED["file"]) as f:
            return any(x[1] == pid for x in json.load(f).get(SHARED["running"], []))
    except (OSError, ValueError):
        return False


def blender(work, script, args, flags=(), log="blender.log"):
    """Run `blender -b -P script -- args` from the work folder, through the queue. Returns the output; skips or fails otherwise."""
    command = [sys.executable, "-m", "atelier.render.queue", "blender", "-b", "--python-exit-code", "3", *flags, "-P", script, "--", *map(str, args)]
    path = f"{work}/{log}"
    arrived = time.time()
    started = arrived if os.environ.get("ATELIER_INSIDE_QUEUE") else None  # already inside the queue: no turn to wait for
    stopped = ""
    with open(path, "w") as out:
        p = subprocess.Popen(command, cwd=work, env=queue_environment(), stdout=out, stderr=subprocess.STDOUT)
        try:
            while p.poll() is None:
                time.sleep(1)
                if started is None and running(p.pid):
                    started = time.time()
                if started is None and time.time() - arrived > WAIT:
                    stopped = f"the graphics card queue stayed busy for {WAIT} s"
                elif started is not None and time.time() - started > RUN:
                    stopped = f"still running after {RUN} s"
                if stopped:
                    break
        finally:  # a time limit, Ctrl-C: the job never outlives the test (the queue passes the signal on to Blender)
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)
                p.wait(120)
    with open(path, errors="replace") as f:
        text = f.read()
    if stopped and started is None:
        pytest.skip(stopped)
    if p.returncode == 75:
        pytest.skip("stopped by the watchdog of the queue: the machine was getting slow")
    errors = [line for line in text.splitlines() if "Error" in line or "Traceback" in line or line.startswith("  File ")]
    assert not stopped, f"{os.path.basename(script)}: {stopped}\n" + "\n".join(text.splitlines()[-15:])
    assert p.returncode == 0, f"{os.path.basename(script)} failed (exit code {p.returncode}):\n" + "\n".join(errors[-20:] or text.splitlines()[-20:])
    return text


def not_empty(path):
    """a frame that holds something: some opaque pixels if it has an alpha channel, some contrast otherwise"""
    import cv2

    a = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    assert a is not None, f"{path} is not a picture"
    if a.ndim == 3 and a.shape[2] == 4:
        return a[..., 3].max() > 0
    return a.std() > 2


def need_data(folders):
    for d in folders:
        if not os.path.isdir(f"{ROOT}/data/{d}"):
            pytest.skip(f"data/{d} is absent")


# ---------- the tests
@pytest.mark.parametrize("s", SCENES)
def test_scene(s, work, request):
    need_data(s["data"])
    if s["script"] == "architecture/temple_realistic.py":  # the scene rebuilds data/clouds/sea.vdb when it is stale: never from a test
        vdb, npz = ROOT + "/data/clouds/sea.vdb", ROOT + "/data/clouds/sea.npz"
        if not os.path.exists(vdb) or os.path.getmtime(vdb) < os.path.getmtime(npz):
            pytest.skip("data/clouds/sea.vdb is missing or stale: render the scene once by hand")
    root = request.getfixturevalue("copy") if s["copy"] else BLENDER
    out = f"out/{s['name']}"
    scn = scenario_file(work, s["name"], s["scenario"]) if "{scn}" in s["args"] else ""
    args = [scn if a == "{scn}" else out if a == "{out}" else a for a in s["args"]]
    blender(work, f"{root}/{s['script']}", args, s["flags"], log=f"{s['name']}.log")
    for f in s["frames"]:
        path = f.replace("{copy}", root) if f.startswith("{copy}") else f"{work}/{out}/{f}"
        assert os.path.exists(path), f"{s['script']} did not write {f}"
        if path.endswith((".jpg", ".png")):
            assert not_empty(path), f"{s['script']}: {f} is empty"


@pytest.mark.parametrize("name, script, frame", RESUMED)
def test_resume_and_redo(name, script, frame, work):
    """A frame already on disk is kept, the next one is rendered; with --redo the frame is rendered again."""
    out = f"out/resume_{name}"
    scn = scenario_file(work, name)
    os.makedirs(f"{work}/{out}")
    first, second = f"{work}/{out}/{frame:04d}.jpg", f"{work}/{out}/{frame + 1:04d}.jpg"
    shutil.copy(work + "/img/p1.jpg", first)  # stands for a frame rendered by an earlier slice of the job
    with open(first, "rb") as f:
        before = f.read()
    text = blender(work, f"{BLENDER}/{script}", [scn, out, frame, frame + 2, W, H, SAMPLES], log=f"resume_{name}.log")
    with open(first, "rb") as f:
        assert f.read() == before, "the frame already on disk was rendered again"
    assert os.path.exists(second) and not_empty(second)
    assert re.findall(r"^frame (\d+)", text, re.M) == [str(frame + 1)]
    assert [f for f in os.listdir(f"{work}/{out}") if not re.fullmatch(r"\d{4}\.jpg", f)] == [], "a temporary frame was left behind"
    blender(work, f"{BLENDER}/{script}", [scn, out, frame, frame + 1, W, H, SAMPLES, "--redo"], log=f"redo_{name}.log")
    with open(first, "rb") as f:
        assert f.read() != before, "--redo did not render the frame again"
