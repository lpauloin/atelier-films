"""What a film that follows a route needs around its shots: the corner marker, the true time of the photos, the music table.

- atelier/maps/thread_marker.py: the small thread, the marker, the tags on the shots, the overlay of the engine;
- atelier/sorting/chronology.py: clocks of several cameras, the evening rule, the tool on a film;
- atelier/audio/score.py: a film re-chaptered by a table, durations kept;
- atelier/core: `engine.OVERLAY` is applied to the finished frame, and only when it is set.
"""

import datetime
import json
import shutil
import subprocess
import sys

import numpy as np
import pytest

from atelier.audio import score
from atelier.core import engine, montage, settings
from atelier.core.montage import Chapter, P
from atelier.maps import thread_marker
from atelier.maps.map_labels import word
from atelier.sorting import chronology

CORNERS = np.array([(0.0, 0.0), (30.0, 10.0), (40.0, 60.0), (10.0, 90.0)])
_AT = np.r_[0, np.cumsum(np.hypot(*np.diff(CORNERS, axis=0).T))]  # distance along the route at each corner
ROUTE = np.stack([np.interp(np.linspace(0, _AT[-1], 400), _AT, CORNERS[:, i]) for i in (0, 1)], 1)  # a point every 300 m or so
LEGS = {"harbour": (0.0, _AT[1]), "pass": (_AT[1], _AT[2]), "lake": (_AT[2], _AT[3])}


class Still:
    """a view that shows one flat grey"""

    def __init__(s, grey, name=None, n=None):
        s.grey, s.name, s.n = grey, name, n

    def image(s, t, d, W, H, under=None):
        return np.full((H, W, 3), s.grey, np.uint8)


def timed(shots, length=4.0):
    for i, p in enumerate(shots):
        p.t0, p.t1 = i * length, (i + 1) * length
    return shots


# ---------- the small thread and the marker


def test_word_mask():
    a, shadow, m = word("PASS", 40, settings.FONTS["demi"][:2])
    assert a.shape == shadow.shape and a.dtype == np.float32 and m == 14
    assert a.max() == 1.0 and 0 < shadow.max() <= 0.62 + 1e-6, "the letters are opaque, the shadow is capped"
    assert a[:, :m].max() == 0, "nothing is written in the margin"


def test_small_thread_grows_with_the_journey():
    th = thread_marker.Thread(ROUTE, LEGS)
    reds = []
    for stage in ("town", "harbour", "pass", "lake"):
        f, al = th.small(stage, 120)
        assert f.shape[:2] == al.shape == (120, th.box(120)[3]) and 0 < al.max() <= 1
        reds.append(int(((f[..., 2] > 150) & (f[..., 0] < 90)).sum()))
    assert reds[0] < reds[1] < reds[2] < reds[3], f"more of the route is red at each stage: {reds}"
    assert th.small("pass", 120, 0.5)[0].tobytes() != th.small("pass", 120)[0].tobytes(), "half a leg is not a whole leg"
    assert th.small("lake", 120) is th.small("lake", 120), "kept in memory"


def test_thread_of_plan():
    plan = {"pts": ROUTE.tolist(), "legs": [{"to": "harbour", "s0": 0.0, "s1": 31.6}, {"to": "pass", "s0": 31.6, "s1": 82.6}]}
    th = thread_marker.Thread.of_plan(plan)
    assert th.legs == {"harbour": (0.0, 31.6), "pass": (31.6, 82.6)} and th.total == 82.6


def test_marker_touches_only_its_corner():
    th = thread_marker.Thread(ROUTE, LEGS)
    o = np.full((360, 640, 3), 140, np.uint8)
    assert thread_marker.marker(o, th, "pass", "THE PASS", "JUNE 4", 0.0) is o, "invisible: the frame itself"
    a = thread_marker.marker(o, th, "pass", "THE PASS", "JUNE 4")
    assert (o == 140).all(), "the frame given is not written"
    changed = np.argwhere((a != o).any(-1))
    assert len(changed) > 2000 and changed[:, 0].min() >= 360 - int(360 * 0.46) and changed[:, 1].max() < int(640 * 0.42)
    half = thread_marker.marker(o, th, "pass", "THE PASS", "JUNE 4", 0.5)
    assert 0 < np.abs(half.astype(int) - o).sum() < np.abs(a.astype(int) - o).sum()
    moving = thread_marker.marker(o, th, "pass", "THE PASS", "", 1.0, 0.3, 0.2)
    assert moving.tobytes() != thread_marker.marker(o, th, "pass", "THE PASS").tobytes(), "the dot is still on its way"


def test_tag_sets_stage_day_and_motion():
    shots = [P(Still(10), 4), P(Still(20), 4), P(Still(30), 4)]
    assert thread_marker.tag("pass", *shots, day=[None, "JUNE 4", None], moving=(0,), skip=(2,)) == shots
    assert [p.stage for p in shots] == ["pass", "pass", None]
    assert [p.day for p in shots] == ["JUNE 4", "JUNE 4", "JUNE 4"], "a shot without a day takes the next one, else the one before"
    assert [p.moving for p in shots] == [True, False, False]
    assert all(p.day == "JUNE 5" for p in thread_marker.tag("lake", P(Still(1), 4), P(Still(2), 4), day="JUNE 5"))
    with pytest.raises(ValueError):
        thread_marker.tag("lake", P(Still(1), 4), day=["a", "b"])


def test_overlay_fades_with_the_stage_and_holds_inside_it():
    th = thread_marker.Thread(ROUTE, LEGS)
    free = P(Still(90), 4)
    shots = timed([free, *thread_marker.tag("pass", P(Still(90), 4), P(Still(90), 4, "crossfade", 1.0), day="JUNE 4"), P(Still(90), 4)])
    draw = thread_marker.overlay(th, {"pass": "THE PASS"})
    o = np.full((180, 320, 3), 90, np.uint8)
    change = lambda t: int(np.abs(draw(o, shots, 16.0, t, 320, 180).astype(int) - o).sum())
    assert change(2.0) == 0 and change(14.0) == 0, "no marker outside the stage"
    full = change(6.0)
    assert full > 0 and 0 < change(4.1) < full, "fades in when the stage starts"
    assert change(7.9) == full == change(8.2), "still while one photo of the stage gives way to the next"
    assert 0 < change(11.6) < full, "fades out before the stage ends"


def test_engine_overlay_is_laid_over_the_finished_frame(film):
    shots = timed([P(Still(60), 4), P(Still(200), 4, "crossfade", 1.0)])
    seen = []

    def mark(o, L, T, t, W, H):
        seen.append((len(L), T, t, W, H))
        o = o.copy()
        o[:4, :4] = (0, 0, 255)
        return o

    plain = montage.frame(shots, 8.0, 2.0, 160, 90)
    engine.OVERLAY = mark
    try:
        assert settings.OVERLAY is mark
        a = montage.frame(shots, 8.0, 2.0, 160, 90)
    finally:
        engine.OVERLAY = None
    assert seen == [(2, 8.0, 2.0, 160, 90)] and (a[:4, :4] == (0, 0, 255)).all() and (a[4:] == plain[4:]).all()
    assert montage.frame(shots, 8.0, 2.0, 160, 90).tobytes() == plain.tobytes(), "nothing is drawn once the hook is removed"


# ---------- the true time of the photos

CLOCKS = {"HOME TIME": {"hours": -8}, "NEVER SET": {"showed": "2011-01-01", "was": "2024-06-10", "hours": -8}}


def test_true_time_of_each_camera():
    t = chronology.true_time
    assert t("2024:06:11 15:51:52", "HOME TIME", clocks=CLOCKS) == datetime.datetime(2024, 6, 11, 7, 51, 52)
    assert t("2011:01:01 10:00:00", "NEVER SET", clocks=CLOCKS) == datetime.datetime(2024, 6, 10, 2, 0, 0)
    assert t("2024:06:11 15:51:52", "LOCAL", clocks=CLOCKS) == datetime.datetime(2024, 6, 11, 15, 51, 52), "an unlisted camera is trusted"
    assert t(None, "HOME TIME", "IMG_20240612_021949", CLOCKS) == datetime.datetime(2024, 6, 11, 18, 19, 49), "the time in the name, corrected too"
    assert t("nonsense", "LOCAL", "DSC0042") is None and t(None, None) is None


def test_true_times_and_evening():
    records = [{"f": "A_1.JPG", "date": "2024:06:12 09:30:00", "camera": "LOCAL"}, {"f": "B_2.jpg", "camera": "LOCAL"}, {"f": "C_20240613_013000.jpg"}]
    assert chronology.true_times(records) == {"A_1": "2024-06-12 09:30", "C_20240613_013000": "2024-06-13 01:30"}
    assert chronology.evening("2024-06-13 01:30") == (datetime.date(2024, 6, 12), True), "before 5 in the morning: the evening before"
    assert chronology.evening("2024-06-13 05:00") == (datetime.date(2024, 6, 13), False)
    assert chronology.evening("2024-06-13 01:30", until=1) == (datetime.date(2024, 6, 13), False)


def test_shot_day_reads_the_photos_a_view_names():
    class Pair:
        def __init__(s, *names):
            s.names, s.zoom, s.inner = names, 1.2, Still(0, n="C_3")

    times = {"B_2": "2024-06-13 02:10", "C_3": "2024-06-16 12:00"}
    assert chronology.names_in(Pair("A_1", "B_2")) == ["A_1", "B_2", "C_3"]
    assert chronology.shot_day(P(Pair("A_1", "B_2"), 4), times) == (datetime.date(2024, 6, 12), True)
    assert chronology.shot_day(P(Pair("A_1"), 4), times) == (datetime.date(2024, 6, 16), False), "found in a view held by the view"
    assert chronology.shot_day(P(Still(0, n="Z"), 4), times) is None


def test_chronology_tool(film, env, tmp_path):
    folder = shutil.copytree(film, str(tmp_path / "demo"))
    records = [json.loads(line) for line in open(folder + "/work/index.jsonl")]
    for i, r in enumerate(records):
        r["date"], r["camera"] = f"2024:06:0{1 + i % 3} {10 + i}:00:00", ("HOME TIME" if i % 2 else "LOCAL")
    records[-1].pop("date")
    with open(folder + "/work/index.jsonl", "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in records))
    json.dump({"HOME TIME": {"hours": -8}, "ABSENT": {"hours": 1}}, open(folder + "/clocks.json", "w"))
    r = subprocess.run(
        [sys.executable, "-m", "atelier", "--direct", "chronology"], cwd=folder, env=dict(env, ATELIER_PROJECT=folder), capture_output=True, text=True
    )
    assert r.returncode == 0, r.stdout + r.stderr
    times = json.load(open(folder + "/work/chronology.json"))
    assert len(times) == len(records) - 1 and times["DEMO_0001"] == "2024-06-01 10:00" and times["DEMO_0002"] == "2024-06-02 03:00"
    assert "ABSENT" in r.stdout and "1 without" in r.stdout and "HOME TIME" in r.stdout
    bare = tmp_path / "bare"
    bare.mkdir()
    r = subprocess.run(
        [sys.executable, "-m", "atelier", "--direct", "chronology"], cwd=bare, env=dict(env, ATELIER_PROJECT=str(bare)), capture_output=True, text=True
    )
    assert r.returncode != 0 and "atelier index" in r.stderr


# ---------- the music table

BEATS = {"WORK": 0.5, "SLOW": 0.75, "FAST": 0.4}


def draft():
    shots = [P(Still(0, name="opening"), 8), P(Still(0, n="p1"), 6), P(Still(0, n="p2"), 5), P(Still(0, name="harbour"), 9), P(Still(0, n="p3"), 7)]
    return [Chapter("draft", "WORK", 0, shots[:2]), Chapter("draft 2", "WORK", 4, shots[2:])], shots


def test_score_keeps_the_durations():
    chapters, shots = draft()
    before = [p.beats * 0.5 for p in shots]
    out = score.lay(
        chapters, [("opening", "SLOW", 2, 1.0, 0.0, 1.5), {"start": "harbour", "music": "FAST", "bar": 8, "gain": -3.0, "name": "the harbour"}], beat=BEATS.get
    )
    assert [(c.name, c.music, c.m0, c.end, c.gain, c.crossfade) for c in out] == [
        ("opening", "SLOW", 2, 1.5, 1.0, 0.0),
        ("the harbour", "FAST", 8, 1.2, -3.0, 0.0),
    ]
    assert [len(c.shots) for c in out] == [3, 2] and [p for c in out for p in c.shots] == shots, "the same shots, in the same order"
    after = [p.beats * BEATS[c.music] for c in out for p in c.shots]
    assert all(abs(a - b) <= BEATS["SLOW"] / 2 + 0.3 for a, b in zip(after, before)), (before, after)
    assert abs(sum(after[:3]) - sum(before[:3])) <= 0.75 and abs(sum(after[3:]) - sum(before[3:])) <= 0.4, "no drift inside a piece"


def test_score_carries_the_rounding_to_the_next_shot():
    shots = [P(Still(0, name="a"), 1) for _ in range(1)] + [P(Still(0, n=f"p{i}"), 1) for i in range(9)]
    out = score.lay([Chapter("d", "WORK", 0, shots)], [("a", "FAST", 0, 0, 0, 1)], beat=BEATS.get)  # 0.5 s shots on 0.4 s beats
    assert sum(p.beats for p in out[0].shots) * 0.4 == pytest.approx(5.0, abs=0.41), "ten half seconds stay five seconds"
    assert {p.beats for p in out[0].shots} == {1, 2}


def test_score_says_which_row_fails():
    chapters, _ = draft()
    with pytest.raises(SystemExit, match="'nowhere'"):
        score.lay(chapters, [("opening", "SLOW", 0, 0, 0, 1), ("nowhere", "FAST", 0, 0, 0, 1)], beat=BEATS.get)
    chapters, _ = draft()
    with pytest.raises(SystemExit, match="first row"):
        score.lay(chapters, [("harbour", "SLOW", 0, 0, 0, 1)], beat=BEATS.get)


def test_score_reads_the_rhythm_of_the_film(film):
    music = next(iter(montage.R))
    b = montage.R[music]["beats"]
    assert score.beat(music) == pytest.approx((b[-1] - b[0]) / (len(b) - 1)) and score.label(P(Still(0, name="x", n="y"), 1)) == "x"
