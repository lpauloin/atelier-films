"""Staged views: what `staging.Staging` answers by default, and the views played on it (prints, registered photos, screens inside a picture, moving panels)."""

import cv2
import numpy as np
import pytest

from atelier import project  # noqa: F401
from atelier.core import photos
from atelier.views import moving_panels, projected, registered, shaken, staged_prints, staging

W, H = 320, 180


@pytest.fixture(scope="module")
def names(film):
    return sorted(photos.FILES)[:8]


def near(a, b):
    return float(np.abs(a.astype(int) - b).mean())


class Still:
    """a view that shows one flat colour"""

    ns = ["x"]

    def __init__(s, v=200):
        s.v = v

    def image(s, t, d, W, H, under=None):
        return np.full((H, W, 3), s.v, np.uint8)


# ---------------------------------------------------------------- the stage itself
def test_staging_answers_plainly(names, film):
    s = staging.Staging()
    s.step = 0.5
    assert s.beat(0.25) == 0 and s.beat(1.25) == 2 and s.base(W, H) is None
    assert s.framing(names[0], 300, 200, W, H, (0.2, 0.3)) == (0.2, 0.3, 9.0), "a forced centre frees the zoom"
    assert s.framing(names[0], 300, 200, W, H) == photos.framing(names[0], 1.5)
    assert (s.flat(8, 4, (1, 2, 3), 7) == (1, 2, 3)).all() and (s.backdrop(8, 4, 0.0) == staging.NIGHT).all()
    assert (s.backdrop(8, 4, 0.0, ((9, 9, 9), (1, 1, 1)), seed=3) == 9).all()
    p = s.print_of(names[0], 100)
    assert p.shape[0] == 100 + 2 * 3 and tuple(p[0, 0]) == staging.CREAM, "a paper border around the whole photo"
    assert s.print_of(names[0], 100, 40).shape == (106, 46, 3), "wp crops it"
    assert s.cache_path("a.png") == f"{film}/work/staged/a.png"
    o = np.zeros((H, W, 3), np.uint8)
    assert s.lay(o, np.full((40, 60, 3), 255, np.uint8), W / 2, H / 2) is o and o[H // 2, W // 2].tolist() == [255, 255, 255]


def test_push_in_moves_forward_or_pans(names):
    v = staging.PushIn(names[0], z=(1.0, 1.3), anchor=(0.5, 0.5))
    start, end = v.image(0.0, 4.0, W, H), v.image(4.0, 4.0, W, H)
    assert start.shape == (H, W, 3) and near(start, end) > 1
    assert near(cv2.resize(start[H // 8 : -H // 8, W // 8 : -W // 8], (W, H)), end) < near(start, end), "the end is the middle of the start, enlarged"
    pan = staging.PushIn(names[0], z=(1.5, 1.5), pan=((0.2, 0.5), (0.8, 0.5)))
    assert near(pan.image(0.0, 4.0, W, H), pan.image(4.0, 4.0, W, H)) > 1
    assert v.ns == [names[0]]


def test_closing_bars_narrow_the_frame(names):
    v = staging.ClosingBars(names[0], 0.5, (0.5, 0.5), closing=(0, 2))
    assert v.image(0.25, 4.0, W, H)[0].any(), "open at beat 0"
    closed = v.image(0.25 + 2 * 0.5, 4.0, W, H)
    h = int((H - W / 2.35) / 2)
    assert not closed[:h].any() and not closed[H - h :].any() and closed[h + 2 : H - h - 2].any()


def test_a_shock_shakes_then_calms_down():
    o = np.zeros((H, W, 3), np.uint8)
    cv2.circle(o, (W // 2, H // 2), 30, (255, 255, 255), -1)
    assert shaken.shake(o, 0.0) is o and shaken.shake(o, 1.2) is o
    assert near(shaken.shake(o, 0.05), o) > near(shaken.shake(o, 0.9), o) > 0
    v = shaken.Shaken(staging.PushIn("x"), 0.5, (2,))
    v.v = Still()
    assert v.ns == ["x"] and (v.image(0.5, 4.0, W, H) == 200).all(), "nothing before the first stroke"


# ---------------------------------------------------------------- prints
def test_standing_prints_arrive_on_the_beats(names):
    v = staged_prints.StandingPrints([names[0], names[1]], 0.5, every=2)
    night = np.array(staging.RED)  # the default backdrop shows the first of the tones
    first, both = v.image(0.25, 6.0, W, H), v.image(3.0, 6.0, W, H)
    covered = lambda o: (np.abs(o.astype(int) - night).sum(2) > 30).mean(0)  # noqa: E731
    assert covered(first)[: W // 2].mean() > 0.5 and covered(first)[-W // 4 :].mean() < 0.05, "the first one is there, alone"
    assert covered(both)[-W // 3 :].mean() > 0.3


def test_balance_beam_tips_and_drops_one(names):
    v = staged_prints.BalanceBeam(names[:3], 0.5, fall=4)
    a, b, c = v.image(0.25, 6.0, W, H), v.image(1.25, 6.0, W, H), v.image(0.25 + 6 * 0.5, 6.0, W, H)
    assert a.shape == (H, W, 3) and near(a, b) > 1 and near(b, c) > 1
    assert staged_prints.BalanceBeam(names[:1], 0.5).image(1.0, 6.0, W, H).shape == (H, W, 3), "one print alone"


def test_photo_train_leaves_when_pushed(names):
    v = staged_prints.PhotoTrain(names[:3], 0.5, trials=2, every=1)
    s = staging.Staging()
    a = s.read(names[0], s.read_width(W))
    whole = s.show(a, W, H, *s.framing(names[0], a.shape[1], a.shape[0], W, H)[:2], 1.0)
    assert near(v.image(0.0, 8.0, W, H), whole) < 1, "before the first push: the photo, full frame"
    assert near(v.image(3.0, 8.0, W, H), whole) > 5
    assert v.rails(W, H) is v.rails(W, H) and tuple(v.rails(W, H)[0, 0]) == staging.TURQUOISE


# ---------------------------------------------------------------- registered photos
class Poses:
    """the registered files are given, flat images of increasing brightness"""

    def aligned(s, ns, L, **k):
        files = [s.cache_path(f"test_pose_{i}.png") for i in range(len(ns))]
        for i, f in enumerate(files):
            cv2.imwrite(f, np.full((300, 400, 3), 40 + 60 * i, np.uint8))
        return files


def test_living_photo_changes_pose_on_the_beat(names):
    class Living(Poses, registered.LivingPhoto):
        pass

    v = Living(names[:3], 0.5)
    assert v.pattern == [0, 1, 2, 1] and [v.pose(0.25 + k * 0.5 + 0.01) for k in range(5)] == [0, 1, 2, 1, 0]
    assert round(v.image(0.26, 4.0, W, H).mean()) == 40 and round(v.image(0.76, 4.0, W, H).mean()) == 100
    whole = Living(names[:3], 0.5, whole=True).image(0.26, 4.0, W, H)
    assert tuple(whole[2, 2]) == staging.NIGHT and tuple(whole[H // 2, W // 2]) == (40, 40, 40), "shown whole, as a print on the backdrop"


def test_cast_panels_come_one_per_beat(names):
    class Cast(Poses, registered.CastPanels):
        pass

    v = Cast(names[:2], [(0.3, 0.5, 0.4), (0.7, 0.5, 0.4)], 0.5)
    early, late = v.image(0.3, 4.0, W, H), v.image(2.5, 4.0, W, H)
    assert tuple(early[5, W - 5]) == staging.NIGHT, "the second panel is still dark"
    assert tuple(late[5, W - 5]) == staging.TURQUOISE and (late[H // 2, 3 * W // 4] == late[H // 2, 3 * W // 4][0]).all()
    f = v.aligned(v.ns, 100)[0]
    assert registered.head_crop(f, 0.5, 0.5, 0.5, 30, 40).shape == (40, 30, 3)


def test_two_point_lock_keeps_the_two_points_in_place():
    def scene(dx):
        a = np.full((300, 400, 3), 120, np.uint8)
        cv2.circle(a, (150 + dx, 100), 6, (0, 0, 255), -1)
        cv2.circle(a, (150 + dx, 220), 6, (255, 0, 0), -1)
        return a

    class Lock(registered.TwoPointLock):
        def read(s, n, L):
            return scene(0 if n == "a" else 60)

    pts = [((150 / 400, 100 / 300), (150 / 400, 220 / 300)), ((210 / 400, 100 / 300), (210 / 400, 220 / 300))]
    v = Lock(["a", "b"], pts, 0.5)
    first, second = v.image(0.26, 4.0, W, H), v.image(0.76, 4.0, W, H)
    red = lambda o: np.argwhere((o[..., 2] > 200) & (o[..., 0] < 60)).mean(0)  # noqa: E731
    assert np.abs(red(first) - red(second)).max() < 1.0, "the red point did not move, though the second photo is shifted"


def test_pinned_frame_registers_the_cardboard(tmp_path):
    r = np.random.default_rng(1)
    card = cv2.GaussianBlur(r.integers(0, 255, (300, 400, 3)).astype(np.uint8), (0, 0), 1.2)

    class Pinned(registered.PinnedFrame):
        def read(s, n, L):
            return card if n == "a" else cv2.warpAffine(card, np.float32([[1, 0, 9], [0, 1, -6]]), (400, 300), borderMode=cv2.BORDER_REFLECT)

        def cache_path(s, name):
            return f"{tmp_path}/{name}"

    whole = [(0.05, 0.05), (0.95, 0.05), (0.95, 0.95), (0.05, 0.95)]
    hole = [(0.4, 0.4), (0.6, 0.4), (0.6, 0.6), (0.4, 0.6)]
    v = Pinned(["a", "b"], 0.5, [[(whole, 255)]] * 2, whole, hole)
    F = v.prepare(h=240)
    a, b = cv2.imread(F[0]), cv2.imread(F[1])
    assert a.shape == (240, int(240 * 0.76), 3) and near(a[30:-30, 30:-30], b[30:-30, 30:-30]) < 12, "the shifted photo is brought back onto the first"
    assert v.prepare(h=240) == F and v.image(1.0, 4.0, W, H).shape == (H, W, 3)


# ---------------------------------------------------------------- screens inside a picture
def test_cinema_hall_ends_on_what_it_projects(names):
    v = projected.CinemaHall(names[0], Still(), 0.5, (0.4, 0.3, 0.6, 0.5), (0.38, 0.28, 0.62, 0.52), black=(0, 1), opens=(1, 2), advance=(2, 4))
    hall = v.image(0.0, 6.0, W, H)
    assert near(hall, staging.PushIn(names[0], z=(1.0, 1.0)).image(0.0, 6.0, W, H)) < 40 and not (hall == 200).all()
    assert (v.image(0.25 + 5 * 0.5, 6.0, W, H) == 200).all(), "the screen fills the frame"
    back = projected.CinemaHall(
        names[0], Still(), 0.5, (0.4, 0.3, 0.6, 0.5), (0.38, 0.28, 0.62, 0.52), black=(0, 1), opens=(1, 2), advance=(2, 4), direction=-1
    )
    assert (back.image(0.0, 6.0, W, H) == 200).all(), "in reverse, it starts on the screen"


def test_wall_projection_lights_the_wall_then_goes_to_it():
    class Street(projected.WallProjection):
        def picture(s, name, W, H):
            return np.full((H, W, 3), 60, np.uint8)

    v = Street(Still(), 0.5, advance=(2, 4))
    start, lit, end = v.image(0.25, 6.0, W, H), v.image(0.25 + 1.6 * 0.5, 6.0, W, H), v.image(0.25 + 5 * 0.5, 6.0, W, H)
    cx, cy = int(0.5 * W), int(0.37 * H)
    assert start[cy, cx].mean() < 70 < lit[cy, cx].mean() and lit[H - 5, 5].mean() < 70, "the picture appears on the wall only"
    assert (end[10:-10, 10:-10] > 150).all(), "then fills the frame"


# ---------------------------------------------------------------- moving panels
def test_pushed_partition_moves_on_the_beats_and_gives_way(names):
    v = moving_panels.PushedPartition(names[0], 0.5, (0.0, 0.5, 0.5), (0.5, 1.0, 0.5), moves=(0.5, 0.3), end=3)
    bar = lambda o: np.argwhere((np.abs(o[H // 2].astype(int) - staging.RED).sum(1) < 12))[:, 0].mean()  # noqa: E731
    assert abs(bar(v.image(0.25, 4.0, W, H)) - 0.5 * W) < 2 and abs(bar(v.image(1.2, 4.0, W, H)) - 0.3 * W) < 2
    end = v.image(0.25 + 3 * 0.5 + 1.2, 4.0, W, H)
    assert near(end, v.push(names[0], 0.25 + 3 * 0.5 + 1.2, 4.0, W, H, (1.0, 1.04))) < 1, "at the end, the whole photo"


def test_photo_keyboard_presses_a_key_on_its_note(names):
    v = moving_panels.PhotoKeyboard([[names[0], names[1]], [names[2]], [names[3]]], 0.5, [(1, 0), (2, 0)])
    idle, down, next_ = v.image(0.3, 4.0, W, H), v.image(0.25 + 0.5 + 0.02, 4.0, W, H), v.image(0.25 + 1.0 + 0.3, 4.0, W, H)
    assert tuple(idle[H // 2, W // 6]) == staging.CREAM, "a key that has not played yet is blank"
    assert not (down[0, 10 : W // 3 - 10] == idle[0, 10 : W // 3 - 10]).all(), "the key goes down"
    assert near(down[H // 2 - 20 : H // 2 + 20, 20:80], next_[H // 2 - 20 : H // 2 + 20, 20:80]) > 2, "and changes photo on its next note"
    assert v.key(names[0], 50, 80, 0.6) is v.key(names[0], 50, 80, 0.6) and moving_panels.key_picture(photos.photo, names[0], 50, 80, 0.6).shape == (80, 50, 3)
