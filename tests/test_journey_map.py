"""The map of a journey film (atelier/terrain/journey_map.py, route_overlay.py), its leg view and its joins with the photos.

An invented country: a tilted plain 200 km wide with one hill, four stages, three legs (a photo, a cloud, the
overview). The renders are flat images with a frame number painted in their brightness: what the tools read back.
"""

import json
import math
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

from atelier.terrain import journey_map as JM
from atelier.terrain import route_overlay as RO
from atelier.terrain.sight import Terrain
from atelier.views.map_leg import MapLeg, beats_of
from atelier.wipes import map_prints

STAGES = [
    ("town", "THE TOWN", "", 45.0, 5.0),
    ("harbour", "THE HARBOUR", "12 m", 45.3, 5.6),
    ("pass", "THE PASS", "2 110 m", 44.6, 5.9),
    ("end", "THE TOWN", "", 45.0, 5.0),
]
LEGS = [
    {"to": "harbour", "paths": [[[5.0, 45.0], [5.3, 45.25], [5.6, 45.3]]], "frames": 60, "arrival": "photo"},
    {"to": "pass", "paths": [[[5.6, 45.3], [5.8, 45.0]], [[5.8, 45.0], [5.9, 44.6]]], "frames": 70, "arrival": "cloud", "cloud": [60.0, -40.0]},
    {"to": "end", "paths": [[[5.9, 44.6], [5.4, 44.7], [5.0, 45.0]]], "frames": 120, "arrival": "overview"},
]
OVERVIEW = (30.0, -10.0, 170.0, 45.0, 25.0)


def country():
    y, x = np.mgrid[100:-101:-1, -100:101]
    h = 0.2 + 0.002 * (x + 100) + 1.5 * np.exp(-((x - 60) ** 2 + (y + 40) ** 2) / 300.0)
    return Terrain(h, 1.0, -100.0, 100.0, {"lat": 45.0, "lon": 5.0, "STEP": 1000.0, "X0": -100000.0, "X1": 100000.0, "Y0": -100000.0, "Y1": 100000.0})


def planned(opening=False, **more):
    T = country()
    legs = [dict(q) for q in LEGS]
    legs[0].update(more)
    return T, *JM.plan(STAGES, legs, T.to_km, OVERVIEW, opening=opening)


def render(folder, frames, W=320, H=180):
    os.makedirs(folder, exist_ok=True)
    for n in frames:
        cv2.imwrite(RO.frame_file(folder, n), np.full((H, W, 3), 60 + n % 100, np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 98])
    return folder


# ---------- cameras, names, frames


def test_view_projects_what_it_aims_at():
    v = RO.view_at([[0, 0, -50, 40, 0, 0, 0, 30], [10, 10, -50, 40, 10, 0, 0, 30]], 5, 640, 360)
    p, z = v.project([[5.0, 0.0, 0.0], [5.0, 10.0, 0.0], [15.0, 0.0, 0.0], [5.0, -200.0, 40.0]])
    assert np.allclose(p[0], (320, 180)) and z[0] == pytest.approx(math.hypot(50, 40)), "the target is in the middle of the image"
    assert p[1][1] < 180 and p[2][0] > 320 and z[3] < 0, "north is up, east is right, what is behind has a negative depth"
    assert v.rays().shape == (360, 640, 3) and np.allclose(v.rays()[180, 320], v.f, atol=0.01)
    assert np.allclose(RO.camera_at([[0, 1, 2, 3, 4, 5, 6, 7], [2, 3, 4, 5, 6, 7, 8, 9]], 1), [2, 3, 4, 5, 6, 7, 8])


def test_label_stays_in_the_image_and_fades():
    o = np.full((360, 640, 3), 120, np.uint8)
    a = RO.label(o, "THE PASS", "2 110 m", 320, 200, 0, 0.085, 1.0)
    rows, cols = np.nonzero((a != o).any(-1))
    assert rows.min() < 200 - 0.085 * 360 and rows.max() >= 200, "the name is above the place, its stem comes down to it"
    assert ((a[..., 0] < 130) & (a[..., 2] > 220)).sum() > 30, "the note is written in gold"
    edge = RO.label(o, "THE PASS", "", 5, 5, 0, 0.085, 1.0)
    rows, cols = np.nonzero(np.abs(edge.astype(int) - 120).sum(-1) > 200)
    letters = cols[rows >= 0.05 * 360]  # above them, the stem goes up to the place in the corner
    assert len(letters) > 30 and letters.min() >= 0.02 * 640, "pushed back inside the image"
    assert (
        0
        < np.abs(RO.label(o, "THE PASS", "", 320, 200, 0, 0.085, 0.3).astype(int) - o).sum()
        < np.abs(RO.label(o, "THE PASS", "", 320, 200, 0, 0.085, 1.0).astype(int) - o).sum()
    )
    f = np.full((90, 160, 3), 100, np.float32)
    assert RO.dot(f, (80, 45), 0.5) is f and (f[45, 80] > (20, 20, 200)).all() is not True and f[45, 80, 2] > 200 and f[0, 0, 0] == 100


def test_between_rebuilds_a_missing_frame(tmp_path):
    folder = str(tmp_path / "r")
    os.makedirs(folder)
    y, x = np.mgrid[0:180, 0:320]
    for n, shift in ((0, 0), (4, 8)):  # a pattern that moves 8 pixels to the right in 4 frames
        cv2.imwrite(
            RO.frame_file(folder, n),
            np.dstack([(127 + 100 * np.sin((x - shift) / 9.0) * np.cos(y / 11.0)).astype(np.uint8)] * 3),
            [cv2.IMWRITE_JPEG_QUALITY, 98],
        )
    assert RO.rendered(folder, 2, 320, 180) is None and RO.rendered(folder, 4, 160, 90).shape == (90, 160, 3)
    assert RO.neighbours(folder, 2) == (0, 4) and RO.neighbours(folder, 2, 1) == (None, None) and RO.neighbours(folder, 6, 8, last=6) == (4, None)
    mid = RO.between(folder, 2, 320, 180).astype(int)
    want = (127 + 100 * np.sin((x - 4) / 9.0) * np.cos(y / 11.0)).astype(int)
    still = RO.rendered(folder, 0, 320, 180).astype(int)
    inner = (slice(20, 160), slice(30, 290))
    assert np.abs(mid[..., 0] - want)[inner].mean() < 0.35 * np.abs(still[..., 0] - want)[inner].mean(), "the motion is followed, not cross-faded"
    assert (RO.between(folder, 7, 320, 180) == RO.rendered(folder, 4, 320, 180)).all(), "only one neighbour: that frame"
    with pytest.raises(SystemExit, match="frame 40"):
        RO.between(folder, 40, 320, 180)


# ---------- the plan


def test_plan_chains_the_legs():
    T, plan, keys = planned()
    legs = plan["legs"]
    assert [(q["from"], q["to"], q["arrival"]) for q in legs] == [("town", "harbour", "photo"), ("harbour", "pass", "cloud"), ("pass", "end", "overview")]
    assert [q["first"] for q in legs] == [0, 60, 130] and len(keys) == len(plan["s"]) == 250 and [k[0] for k in keys] == list(range(250))
    assert all(a["s1"] == b["s0"] for a, b in zip(legs, legs[1:])) and legs[0]["s0"] == 0
    s = np.array(plan["s"])
    for q in legs:
        part = s[q["first"] : q["first"] + q["frames"]]
        assert (np.diff(part) >= -1e-9).all() and part[0] == pytest.approx(q["s0"], abs=1e-3), "the dot only goes forward, from the start of its leg"
    assert s[59] == pytest.approx(legs[0]["s1"], abs=1e-3) and s[249] == pytest.approx(legs[2]["s1"], abs=1e-3)
    assert legs[1]["s0"] < s[129] < legs[1]["s1"], "a cloud arrival stops the dot where the camera dives, before the stage"
    K = np.array(keys)
    assert (K[:, 3] > 0).all() and K[:, 3].max() <= 190 and K[130:, 3][-1] == pytest.approx(170, rel=0.02), "ends on the overview"
    assert np.abs(np.diff(K[:60, 1:4], axis=0)).max() < 6 and np.abs(np.diff(np.log(K[60:130, 3]))).max() < 0.2, "no jump inside a leg"
    town = np.array(T.to_km(45.3, 5.6))
    assert np.hypot(*(K[59, 4:6] - town)) < 3 and K[59, 3] < 40, "a photo arrival comes down over the stage"
    assert np.hypot(*(K[129, 4:6] - (60, -40))) < 3 and K[129, 3] < 12, "a cloud arrival dives where it is told"


def test_plan_options():
    _, plan, keys = planned(opening=True)
    assert plan["legs"][0]["opening"] == JM.OPENING and plan["legs"][0]["frames"] == 60 + JM.OPENING and len(keys) == 250 + JM.OPENING
    assert set(plan["s"][: JM.OPENING]) == {0.0} and keys[0][3] == pytest.approx(170, rel=0.02), (
        "the opening holds the dot at the start, over the whole country"
    )
    _, halted, _ = planned(halt={"at": 20.0, "until": 0.5, "resume": 0.7})
    s = halted["s"]
    assert s[15] == pytest.approx(20.0, abs=1e-3) and s[21] == pytest.approx(20.0, abs=1e-3) and s[59] > 40, "the dot waits on the way"
    _, plain, k0 = planned()
    T = country()
    _, k1 = JM.plan(STAGES, [dict(q) for q in LEGS], T.to_km, OVERVIEW, opening=False, south=(0.0, 50.0, 0.24))
    assert np.array(k1)[100, 5] > np.array(k0)[100, 5], "near the south edge the view aims further north: the stage sits lower in the image"
    _, named, _ = planned(names=["harbour"], sizes={"harbour": 1.4}, shows={"harbour": [0.2, 0.5]})
    assert named["legs"][0]["names"] == ["harbour"] and "names" not in plain["legs"][0]
    with pytest.raises(SystemExit, match="unknown arrival"):
        planned(arrival="teleport")


def test_plan_file(tmp_path):
    _, plan, _ = planned()
    JM.write_plan(plan, str(tmp_path / "journey.json"))
    assert JM.read_plan(str(tmp_path / "journey.json")) == json.loads(json.dumps(plan))


# ---------- the dressed map


@pytest.fixture(scope="module")
def dressed(tmp_path_factory):
    T, plan, keys = planned()
    folder = render(str(tmp_path_factory.mktemp("renders")), range(0, 250, 4))
    return JM.ThreadMap(plan, keys, T, folder), plan


def red(a):
    return int(((a[..., 2].astype(int) - a[..., 1] > 90) & (a[..., 0] < 90)).sum())


def test_raw_frames(dressed):
    tm, _ = dressed
    assert (tm.raw(8, 320, 180) == 68).all() and tm.raw(8, 160, 90).shape == (90, 160, 3)
    assert abs(float(tm.raw(10, 320, 180).mean()) - 70) < 1.5, "rebuilt between frames 8 and 12"
    assert abs(float(tm.raw(58, 320, 180).mean()) - 116) < 1.5, "the end of a leg never borrows from the next leg (frame 60)"
    assert tm.leg(59)["to"] == "harbour" and tm.leg(60)["to"] == "pass" and tm.leg(249)["to"] == "end"


def test_thread_grows_and_the_names_are_written(dressed):
    tm, plan = dressed
    a, b = (tm.image(n, 640, 360) for n in (4, 40))
    assert red(a) < red(b), "more and more of the route is travelled"
    flat = tm.raw(40, 640, 360)
    assert ((b.astype(int) - flat).max(-1) > 120).sum() > 40, "white: the dots still to travel and the names"
    assert [x[:2] for x in tm.names(plan["legs"][1], 640, 360)][:2] == [("pass", "THE PASS"), ("harbour", "THE HARBOUR")]
    assert tm.names(plan["legs"][1], 640, 360)[0][2] == "2 110 m" and tm.names(plan["legs"][1], 640, 360)[1][2] == "", (
        "only the stage being reached gets its note"
    )
    assert {x[1] for x in tm.names(plan["legs"][2], 640, 360)} == {"THE HARBOUR", "THE PASS", "THE TOWN"}, "the overview names every stage once"
    boxes = tm.names(plan["legs"][1], 640, 360)
    assert len({(x[3], x[4]) for x in boxes}) >= 1 and all(abs(x[3]) < 0.5 and abs(x[4]) < 0.2 for x in boxes)


def test_last_frame_of_the_journey(dressed):
    tm, _ = dressed
    assert red(tm.image(249, 640, 360)) > 100, "the whole route is travelled, up to its very last point"


def test_where_reached_and_stops(dressed):
    tm, plan = dressed
    x, y = tm.where("harbour", 50, 640, 360)
    assert 0 < x < 640 and 0 < y < 360, "the stage being reached is in the image"
    assert tm.reached("harbour") == pytest.approx(1.0, abs=1e-3) and 0 < tm.reached("pass") < 1 and tm.reached("town") == 1.0
    T = country()
    stopped = JM.ThreadMap(plan, tm.K, T, tm.renders, stops={"harbour": (45.25, 5.3)})
    assert 0.3 < stopped.reached("harbour") < 0.8, "the dot stops where a vehicle takes over"
    assert stopped.position("pass")[2] == pytest.approx(float(T.altitude(*T.to_km(44.6, 5.9))) + 0.02)


def test_prepare_and_opening(tmp_path):
    T, plan, keys = planned(opening=True)
    folder = render(str(tmp_path / "r"), range(0, 250 + JM.OPENING, 4))
    calls = []
    tm = JM.ThreadMap(plan, keys, T, folder, prepare=lambda o, v, n: (calls.append(n), o)[1])
    early, late = tm.image(20, 640, 360), tm.image(140, 640, 360)
    assert calls == [20, 140]
    assert red(early) == red(late) == 0, "during the opening the thread is only dots: nothing is travelled yet"
    white = lambda a, n: int(((a.astype(int) - tm.raw(n, 640, 360)).max(-1) > 120).sum())
    assert white(early, 20) < white(late, 140), "the thread draws itself"


# ---------- the tool


def test_tool(film, env, tmp_path):
    T, plan, keys = planned()
    D = tmp_path / "film"
    data = tmp_path / "data" / "plain"
    os.makedirs(D / "work" / "scenes")
    os.makedirs(data)
    np.save(data / "elevation.npy", (T.h * 1000).astype(np.float32))
    json.dump(T.frame, open(data / "frame.json", "w"))
    json.dump({"camera": keys, "data": "plain", "stops": {"harbour": [45.25, 5.3]}}, open(D / "work" / "scenes" / "the_map.json", "w"))
    e = dict(env, ATELIER_PROJECT=str(D), ATELIER_DATA=str(tmp_path / "data"))
    run = lambda *a: subprocess.run([sys.executable, "-m", "atelier", "--direct", "journey_map", *a], cwd=D, env=e, capture_output=True, text=True, timeout=600)
    r = run("the_map")
    assert r.returncode != 0 and "journey.json" in r.stderr, "says which file is missing"
    JM.write_plan(plan, str(D / "work" / "journey.json"))
    render(str(D / "work" / "3d" / "the_map"), range(0, 250, 2))
    r = run("the_map", "--frames", "10,100,200", "--width", "320")
    assert r.returncode == 0, r.stderr
    assert cv2.imread(str(D / "work" / "journey_the_map.jpg")).shape == (180, 960, 3)
    r = run("the_map", "--width", "320", "--threads", "2")
    assert r.returncode == 0 and "250 frames" in r.stdout, r.stdout + r.stderr
    files = sorted(os.listdir(D / "visuals" / "sequences" / "the_map"))
    assert len(files) == 250 and files[0] == "i0000.jpg" and cv2.imread(str(D / "visuals" / "sequences" / "the_map" / "i0100.jpg")).shape == (180, 320, 3)


# ---------- the leg in a shot, and its joins with the photos


class Shot:
    def __init__(s, view, t0, t1):
        s.view, s.t0, s.t1 = view, t0, t1


def test_map_leg(film, dressed):
    tm, plan = dressed
    leg = MapLeg("the_map", plan, "pass", tm.where)
    assert (leg.name, leg.to, leg.origin) == ("the_map", "pass", "harbour")
    assert leg.frame(0, 5) == 60 and leg.frame(5, 5) == 129 and leg.frame(9, 5) == 129 and leg.frame(2.5, 5) in (94, 95), (
        "the whole leg, whatever the length of the shot"
    )
    folder = film + "/visuals/sequences/the_map"
    render(folder, range(60, 130), 640, 360)
    try:
        assert (leg.image(0, 5, 640, 360) == 120).all() and leg.image(5, 5, 320, 180).shape == (180, 320, 3)
        assert leg.inputs(640) == [folder]
    finally:
        import shutil

        shutil.rmtree(folder)
    with pytest.raises(SystemExit, match="atelier journey_map"):
        leg.image(0, 5, 640, 360)
    shot = Shot(leg, 10.0, 15.0)
    assert leg.place(shot, 12.0, 640, 360, "to") == tm.where("pass", leg.frame(2.25, 5.5), 640, 360)
    assert leg.place(shot, 12.0, 640, 360, "from") == tm.where("harbour", leg.frame(2.25, 5.5), 640, 360)
    with pytest.raises(SystemExit, match="where"):
        MapLeg("the_map", plan, "pass").place(shot, 12.0, 640, 360)
    with pytest.raises(SystemExit, match="no leg to 'nowhere'"):
        MapLeg("the_map", plan, "nowhere")
    assert beats_of(plan, "pass", 0.5) == round(70 / 30 / 0.5) and beats_of(plan, "pass", 2.0) == 4


def test_prints_land_on_the_map_and_rise_from_it(dressed):
    tm, plan = dressed
    W, H = 320, 180
    ground, photo = np.full((H, W, 3), 40, np.uint8), np.full((H, W, 3), 200, np.uint8)
    assert (map_prints.print_on(ground, photo, (100, 60), 1.0, W, H) == 200).all(), "full frame: the photo alone"
    small = map_prints.print_on(ground, photo, (100, 60), 0.2, W, H)
    rows, cols = np.nonzero((small == 200).all(-1))
    assert abs(len(rows) - 0.04 * W * H) < 0.01 * W * H and abs(cols.mean() - (100 + 60 * 0.2)) < 2, "a print a fifth of the frame, on its way to the point"
    assert (small > 230).any() and (small[0, 0] == 40).all(), "a white border, and the ground untouched far from it"
    leg = MapLeg("the_map", plan, "harbour", tm.where)
    a, b = Shot(leg, 10.0, 15.0), Shot(leg, 15.0, 20.0)
    assert (map_prints.settle(a, b, photo, ground, 15.0, 1.0, W, H) == 40).all() and (map_prints.settle(a, b, photo, ground, 14.4, 0.0, W, H) == 200).all()
    assert (map_prints.rise(a, b, ground, photo, 14.4, 0.0, W, H) == 40).all() and (map_prints.rise(a, b, ground, photo, 15.0, 1.0, W, H) == 200).all()
    mid = map_prints.rise(a, b, ground, photo, 14.8, 0.5, W, H)
    assert 0.05 < ((mid > 195) & (mid < 205)).all(-1).mean() < 0.9, "half way: a print between the place and the full frame"


def test_the_example_plans_its_map():
    import runpy

    example = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples", "red_thread", "plan.py")
    frame = {"lat": 37.7, "lon": 15.1}
    whole_plan, keys = runpy.run_path(example)["make"](Terrain(np.zeros((3, 3)), 50.0, -50.0, 50.0, frame).to_km)
    assert len(keys) == JM.OPENING + 150 + 165 + 210 == len(whole_plan["s"]) and [q["to"] for q in whole_plan["legs"]] == ["taormina", "etna", "end"]
    assert whole_plan["s"][-1] == pytest.approx(whole_plan["legs"][-1]["s1"], abs=0.01), "the journey ends where it should"
