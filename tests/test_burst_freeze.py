"""Bursts registered on their first photo (living photos) and time stopped (held frame, freeze, freeze frame turned into a print)."""

import subprocess
import sys

import cv2
import numpy as np
import pytest

from atelier import project  # noqa: F401
from atelier.views import burst, freeze_print


def scene(w=480, h=320, seed=3):
    """a textured backdrop a registration can hold on to"""
    r = np.random.default_rng(seed)
    a = cv2.GaussianBlur(r.integers(0, 255, (h, w, 3)).astype(np.uint8), (0, 0), 6)
    a = cv2.normalize(a, None, 30, 220, cv2.NORM_MINMAX)
    for _ in range(140):
        x, y, t = int(r.integers(0, w)), int(r.integers(0, h)), int(r.integers(4, 12))
        c = tuple(int(v) for v in r.integers(20, 235, 3))
        cv2.rectangle(a, (x, y), (x + t, y + t), c, -1) if r.random() < 0.5 else cv2.circle(a, (x, y), t // 2 + 2, c, -1, cv2.LINE_AA)
    return a


def with_figure(a, x):
    b = a.copy()
    cv2.ellipse(b, (x, 190), (22, 50), 0, 0, 360, (40, 50, 200), -1, cv2.LINE_AA)
    return b


# ---------------------------------------------------------------- registration
def test_identical_poses_give_the_first_pose_not_a_black_frame(tmp_path):
    """two poses whose backgrounds are pixel-identical: there is no light to even out (it used to divide nothing by nothing)"""
    a = scene()
    files = [f"{tmp_path}/p{i}.png" for i in range(2)]
    infos = burst.keep_what_moved([a, a.copy()], files)
    out = cv2.imread(files[1])
    assert out.mean() > 50, "not black"
    assert np.abs(out.astype(int) - a).max() <= 1 and np.array_equal(cv2.imread(files[0]), a)
    assert infos[0][0] > 50 and infos[0][1] < 0.5, "(points kept, mean error in pixels)"
    whole = [f"{tmp_path}/w{i}.png" for i in range(2)]
    burst.keep_what_moved([a, a.copy()], whole, whole=True)
    assert np.abs(cv2.imread(whole[1]).astype(int) - a).max() <= 1


def test_keep_what_moved_takes_only_the_figure_from_a_pose(tmp_path):
    a = scene()
    shifted = cv2.warpAffine(with_figure(a, 300), np.float32([[1, 0, 3], [0, 1, -2]]), (480, 320), borderMode=cv2.BORDER_REFLECT)
    brighter = np.clip(shifted * 1.06, 0, 255).astype(np.uint8)
    files = [f"{tmp_path}/p{i}.png" for i in range(2)]
    burst.keep_what_moved([with_figure(a, 150), brighter], files, guard=0.0005)
    first, second = cv2.imread(files[0]), cv2.imread(files[1])
    changed = np.abs(second.astype(int) - first).max(2) > 12
    ys, xs = np.nonzero(changed)
    assert changed[150:230, 280:320].mean() > 0.6, "the figure, where it is in the second pose"
    assert changed[140:240, 130:170].mean() > 0.4, "and the background of the first pose shows where it was... in the pose kept"
    assert not changed[:100].any() and not changed[:, 380:].any(), "elsewhere the background is the first pose, to the pixel: it cannot jitter"
    assert 100 < xs.min() and xs.max() < 360 and ys.min() > 100


def test_register_similarity_brings_a_shifted_pose_back(tmp_path):
    a = scene(seed=5)
    moved = cv2.warpAffine(a, np.float32([[1, 0, 8], [0, 1, -6]]), (480, 320), borderMode=cv2.BORDER_REFLECT)
    files = [f"{tmp_path}/s{i}.jpg" for i in range(2)]
    infos, R = burst.register_similarity([a, moved], files, zone=(0.1, 0.1, 0.9, 0.9))
    back = cv2.imread(files[1])
    assert np.abs(back[40:280, 40:440].astype(int) - a[40:280, 40:440]).mean() < 4, "registered on the first"
    assert infos[0][1] > 30 and infos[0][2] == pytest.approx(1.0, abs=0.01), "(matches, kept, scale)"
    x0, y0, x1, y1 = R
    assert x0 < 0.01 and 0.02 < y0 < 0.06 and 0.95 < x1 < 0.985 and y1 > 0.98, "the common rectangle leaves out the 8 x 6 pixels uncovered"


# ---------------------------------------------------------------- which pose when
def test_hold_and_fade():
    assert burst.hold_and_fade(0.2, 3.0, 3) == (0, 0.0), "each pose is held d / n seconds"
    i, k = burst.hold_and_fade(0.9, 3.0, 3)
    assert i == 0 and 0.5 < k < 1, "its last `crossfade` seconds fade into the next"
    assert burst.hold_and_fade(1.0, 3.0, 3)[0] == 1 and burst.hold_and_fade(2.95, 3.0, 3) == (2, 0.0), "the last pose does not fade"
    assert burst.hold_and_fade(0.75, 3.0, 3, hold=0.5, crossfade=0.2)[0] == 1 and burst.hold_and_fade(-1.0, 3.0, 3) == (0, 0.0)


def test_poses_on_the_beat():
    assert burst.back_and_forth(4) == [0, 1, 2, 3, 2, 1] and burst.back_and_forth(2) == [0, 1] and burst.back_and_forth(1) == [0]
    pattern = burst.back_and_forth(3)
    assert [burst.pose_on_beat(0.25 + b * 0.5, 0.5, 1, pattern) for b in range(6)] == [0, 1, 2, 1, 0, 1], "one pose per beat, the first at the lead"
    assert [burst.pose_on_beat(0.25 + b * 0.5, 0.5, 2, pattern) for b in range(6)] == [0, 0, 1, 1, 2, 2]
    assert burst.pose_on_beat(0.0, 0.5, 1, pattern) == 0


# ---------------------------------------------------------------- time stopped
class Still:
    def __init__(s, n, level):
        s.n, s.level = n, level

    def bare(s, u, W, H):
        o = np.full((H, W, 3), s.level, np.uint8)
        o[H // 2 - 2 : H // 2 + 2, W // 2 - 2 : W // 2 + 2] = 255
        return o


def test_held_frame():
    v = freeze_print.HeldFrame(Still("A", 90))
    assert v.n == "A" and np.array_equal(v.image(3.0, 4.0, 64, 36), Still("A", 90).bare(0.0, 64, 36))


def test_freeze_burst_runs_up_then_stops():
    class Freeze(freeze_print.FreezeBurst):
        def still(s, n, c):
            return Still(n, {"peak": 200, "b1": 40, "b2": 80}[n])

    v = Freeze("peak", ("b1", "b2"), run_up=0.6)
    W, H = 160, 90
    middle = lambda o: float(o[20:70, 40:120].mean())  # noqa: E731
    assert v.n == "peak" and middle(v.image(0.25 + 0.1, 4, W, H)) < 60 and 60 < middle(v.image(0.25 + 0.4, 4, W, H)) < 110, "the photos before, in turn"
    assert middle(v.image(0.25 + 1.0, 4, W, H)) > 190, "then the peak"
    late = [v.image(0.25 + t, 4, W, H) for t in (2.0, 3.0)]
    assert np.array_equal(*late), "frozen dead"
    plain = Still("peak", 200).bare(0.0, W, H)
    lit = np.argwhere(np.abs(late[0].astype(int) - plain).max(2) > 3)
    assert len(lit) and ((lit[:, 1] < 0.16 * W) | (lit[:, 1] > 0.84 * W)).all(), "grains of light on the edges only"
    assert not np.array_equal(Freeze("peak", seed=2).image(3.0, 4, W, H), Freeze("peak", seed=3).image(3.0, 4, W, H))
    assert np.array_equal(v.bare(0.3, W, H), plain)


def test_freeze_print_turns_the_frozen_frame_into_a_print():
    calls = []

    class Clip(freeze_print.FreezePrint):
        freeze, an, legend_text = 1.0, -3.0, "CAPTION"

        def play(s, t, d, W, H):
            return np.full((H, W, 3), int(t * 100), np.uint8)

        def backdrop(s, W, H):
            return np.full((H, W, 3), 10, np.uint8)

        def mount(s, a):
            return (a, "print")

        def caption(s, H):
            return (np.zeros((H // 10, 40, 3), np.uint8), "caption")

        def lay(s, o, sticker, x, y, height, angle, shadow):
            calls.append((sticker[1], int(sticker[0].mean()), round(y, 3), round(height, 3), round(angle, 2), round(shadow, 2)))
            return o

        def finish(s, o):
            return o + 1

    v = Clip()
    assert v.image(0.5, 4, 160, 90).mean() == 50 and not calls, "before the freeze: the clip"
    flash = v.image(1.0, 4, 160, 90)
    assert calls == [("print", 100, 0.5, 1.0, 0.0, 0.0)] and flash.mean() > 200, "the frame at the instant of the freeze, full size, under a flash"
    calls.clear()
    landed = v.image(3.0, 4, 160, 90)
    assert calls[0] == ("print", 100, 0.44, 0.64, -3.0, 0.45), "it has landed: smaller, higher, askew, with its shadow"
    assert calls[1][0] == "caption" and calls[1][3] == pytest.approx(0.1) and (landed == 11).all(), "the caption under it, then the finish of the look"
    calls.clear()
    v.image(1.2, 4, 160, 90)
    assert [c[0] for c in calls] == ["print"], "the caption comes a little later"


# ---------------------------------------------------------------- in the themes
def in_a_theme(film, env, code):
    """Runs `code` in a process of its own (a theme sets the engine for the whole process); returns what it prints."""
    r = subprocess.run([sys.executable, "-c", "from atelier import project\n" + code], cwd=film, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout


def test_painted_poster_aligns_two_identical_photos(film, env):
    """the bug as it showed: the same photo given twice (or a burst shot on a tripod) came out black"""
    out = in_a_theme(
        film,
        env,
        "import cv2, numpy as np\n"
        "from atelier.themes import painted_poster as th\n"
        "from atelier.core import photos\n"
        "n = sorted(photos.FILES)[0]\n"
        "F = th.align([n, n], 640)\n"
        "a, b = cv2.imread(F[0]), cv2.imread(F[1])\n"
        "print('RESULT', round(float(b.mean()), 1), int(np.abs(a.astype(int) - b).max()), th.Living([n, n], 0.5).pattern)\n",
    )
    mean, gap, pattern = out.split("RESULT ")[1].split(" ", 2)
    assert float(mean) > 30 and int(gap) <= 1 and pattern.strip() == "[0, 1]"


@pytest.mark.parametrize(
    "theme, views",
    [
        ("dark_epic", "Film:StabilisedClip"),
        ("bright", "Film:StabilisedClip"),
        ("printed_cloth", "Vid:PreparedClip Souvenir:FreezePrint Souvenir:PreparedClip"),
        ("thread", "Film:CroppedClip Canvas:InsetClip Voice:VoiceLine"),
        ("bricks", "Video:FilledClip Sequence:CarriedSequence Cuts:CutAlong"),
        ("light_writing", "Excerpt:WindowedClip Sequence:JoinedSequence Sustained:CutInSequence Reversed:ReversedSequence Frozen:HeldFrame Freeze:FreezeBurst"),
        ("popup_paper", "Sequence:JoinedSequence"),
        ("lacquer_silk", "Sequence:PacedSequence"),
        ("thread_bricks", "Piece:StretchedSequence LockedScene:LockedSequence Speech:SpeechShot"),
    ],
)
def test_themes_keep_their_clip_and_sequence_views(film, env, theme, views):
    """each theme keeps a class of its own name over the shared view (the name is what caches and checks go by)"""
    code = (
        f"from atelier.themes import {theme} as th\n"
        "from atelier.core import engine\n"
        "from atelier.views import clip_view, sequence, speech, freeze_print\n"
        "shared = {**vars(clip_view), **vars(sequence), **vars(speech), **vars(freeze_print)}\n"
        f"for pair in {views.split()!r}:\n"
        "    name, base = pair.split(':')\n"
        "    cls = getattr(th, name)\n"
        "    assert issubclass(cls, shared[base]) and cls.__name__ == name and engine.class_key(cls) == name and cls.__module__ == th.__name__, pair\n"
        "print('KEPT')\n"
    )
    assert "KEPT" in in_a_theme(film, env, code)
