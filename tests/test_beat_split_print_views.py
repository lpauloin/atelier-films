"""Shared views that came out of the colour-plates and ivory-cartouche themes: panels, beat-driven cuts, prints, carved walls, checks."""

import cv2
import numpy as np
import pytest

from atelier import project  # noqa: F401
from atelier.compose import recent
from atelier.core import photos
from atelier.framing import shot_checks, subject_crop
from atelier.grading import dimming
from atelier.views import beat_cuts, carved_openings, dive_through, look_hooks, print_shots, split_grid, title_card, turning_plate, whole_portrait

W, H = 320, 180


@pytest.fixture(scope="module")
def names(film):
    return sorted(photos.FILES)[:8]


def far(a, b):
    return float(np.abs(a.astype(int) - b.astype(int)).mean())


class Noted:
    """a look that notes the captions it is asked for"""

    def caption(s, o, t, re, **place):
        s.__dict__.setdefault("captions", []).append((t, re, place))
        return o


# ---------------------------------------------------------------- memory, crop, dimming, checks
def test_recent_keeps_the_last_results_and_forgets_the_oldest():
    r, made = recent.Recent(), []
    make = lambda k: lambda: made.append(k) or k * 10  # noqa: E731
    assert [r.get(k, make(k), 2) for k in (1, 2, 1, 3, 2)] == [10, 20, 10, 30, 20]
    assert made == [1, 2, 3, 2] and list(r.items) == [3, 2], "1 was used again, so 2 was the oldest when 3 came; then 2 was made again"
    assert recent.frozen({"b": [1, (2, 3)], "a": None}) == (("a", None), ("b", (1, (2, 3))))
    assert hash(recent.frozen([{"x": [1]}]))


def test_subject_crop_hands_its_window_to_the_check(names):
    a = photos.photo(names[0], 400)
    seen = []
    o = subject_crop.subject_crop(a, names[0], W, H, 1.0, (0.5, 0.5), seen.append)
    x0, y0, x1, y1 = seen[0]
    assert o.shape == (H, W, 3) and 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1
    closer = subject_crop.subject_crop(a, names[0], W, H, 2.0, (0.5, 0.5), seen.append)
    assert seen[1][2] - seen[1][0] == pytest.approx((x1 - x0) / 2) and far(o, closer) > 2
    assert far(subject_crop.subject_crop(a, names[0], W, H, 2.0, (0.2, 0.5)), closer) > 2, "the anchor moves the crop"


def test_closing_fade_and_nightfall():
    o = np.full((H, W, 3), 200, np.uint8)
    assert dimming.closing_fade(o, 1.0, 10.0, 2.0) is o, "untouched before the last seconds"
    assert 60 < dimming.closing_fade(o, 8.75, 10.0, 2.0).mean() < 140 and dimming.closing_fade(o, 9.75, 10.0, 2.0).max() == 0
    assert np.array_equal(dimming.nightfall(o, 0.0, 0.0), o)
    night = dimming.nightfall(o, 1.0, 3.0)
    assert night.mean() < 150 and night[..., 2].mean() > night[..., 0].mean(), "darker, and warm (BGR)"
    assert night[int(H * 0.62), W // 2].sum() > night[5, 5].sum(), "the glow is around the hearth"


class Shot:
    def __init__(s, view, t0, t1, label=None):
        s.view, s.t0, s.t1, s.label = view, t0, t1, label


def test_runs_of_the_same_form_and_names():
    L = [Shot(f, i, i + 1) for i, f in enumerate("aaaaabbbcccc")]
    assert [(f, p.t0) for f, p in shot_checks.same_form_runs(L, lambda p: p.view)] == [("a", 0), ("c", 8)]
    assert [(f, p.t0) for f, p in shot_checks.same_form_runs(L, lambda p: p.view, limit=2)] == [("a", 0), ("b", 5), ("c", 8)]

    class V:
        n, ns, nr = "A", ("B", "C"), "D"

    assert shot_checks.names_of(V()) == ["A", "B", "C", "D"] and shot_checks.names_of(object()) == []


def test_label_faults_reports_brief_labels_and_faces_under_a_label():
    held = [Shot("wide", 0.0, 1.0), Shot("wide", 1.0, 2.0)]
    long = [Shot("wide", 2.0, 8.0), Shot("blind", 8.0, 12.0)]
    for group, text in ((held, "short"), (long, "long")):
        for p in group:
            p.label = (text, group)
    faults = shot_checks.label_faults(
        held + long + [Shot("wide", 12.0, 20.0)],
        lambda p: p.label,
        lambda text: (0, 0, 100, 50),  # the label sits in the top-left corner
        lambda p: [(0.0, 0.0, 1.0, 1.0)] if p.view == "wide" else None,
        lambda p: [(0.05, 0.05, 0.1, 0.1), (0.8, 0.8, 0.9, 0.9)],
        W=1000,
        H=500,
    )
    assert [f[:2] for f in faults if f[0] == "brief"] == [("brief", "short")] and faults[0][3] == pytest.approx(2.0)
    assert [(f[1], f[2].t0) for f in faults if f[0] == "near"] == [("short", 0.0), ("short", 1.0), ("long", 2.0)], "the shot that cannot say is skipped"
    none = shot_checks.label_faults(
        long, lambda p: p.label, lambda text: (600, 0, 700, 50), lambda p: [(0, 0, 1, 1)], lambda p: [(0.05, 0.05, 0.1, 0.1)], 1000, 500
    )
    assert none == []


def test_look_hooks_crop_reads_and_checks(names):
    class Look(look_hooks.LookHooks):
        def __init__(s):
            s.read_at, s.checked = [], []

        def read(s, n, L):
            s.read_at.append(L)
            return photos.photo(n, L)

        def check(s, n, f, what=""):
            s.checked.append((n, what))

    look = Look()
    assert look.crop(names[0], W, H, what="Here").shape == (H, W, 3)
    assert look.read_at == [int(W * 1.5)] and look.checked == [(names[0], "Here")]
    look.crop(names[0], W, H, L=200)
    assert look.read_at[-1] == 200 and look.base(W, H) is None


# ---------------------------------------------------------------- panels
def test_lifting_strips_reveal_the_photo_from_left_to_right(names):
    class Strips(Noted, split_grid.LiftingStrips):
        colours = ((0, 0, 255), (0, 255, 0), (255, 0, 0))

    v = Strips(names[0], (0.3, 0.6), step=0.5)
    start = v.image(0.0, 6.0, W, H)
    assert start[H // 2, 10].tolist() == [0, 0, 255] and start[H // 2, W // 2].tolist() == [0, 255, 0] and start[H // 2, W - 10].tolist() == [255, 0, 0]
    photo = v.picture(W, H)
    during = v.image(0.25 + 0.5 + 0.3, 6.0, W, H)
    assert np.array_equal(during[:, : int(0.3 * W) - 2], photo[:, : int(0.3 * W) - 2]) and during[5, W - 10].tolist() == [255, 0, 0], (
        "the first strip is gone, the last not yet"
    )
    assert far(v.image(5.5, 6.0, W, H), photo) < 12, "at the end the whole photo, moving forward a little"
    assert v.captions[-1][2] == dict(x=0.5, y=0.74, T=0.085, centre=True)


def test_squeezed_panels_never_leave_the_screen_empty(names):
    v = split_grid.SqueezedPanels(names[:3], step=0.5, every=1)
    first = v._prep(W, H)[0][0]
    start, end = v.image(0.0, 6.0, W, H), v.image(5.0, 6.0, W, H)
    assert np.array_equal(start, first[:, :W]) or far(start, first[:, (first.shape[1] - W) // 2 :][:, :W]) < 40
    ground = (end == 250).all(2).all(0)
    assert 2 <= ground.sum() <= 8, "two thin gaps between three panels"
    gaps = np.flatnonzero(ground)
    assert abs(gaps[0] - W / 3) < 6 and abs(gaps[-1] - 2 * W / 3) < 6

    class Unequal(split_grid.SqueezedPanels):
        weights = (0.6, 0.2, 0.2)

    wide = Unequal(names[:3], step=0.5, every=1).image(5.0, 6.0, W, H)
    assert abs(np.flatnonzero((wide == 250).all(2).all(0))[0] - 0.6 * W) < 6


def test_squeezed_panels_with_other_anchors_are_prepared_again(names):
    """the memory key held only the names: a second view of the same photos with other anchors got the first one's panels"""
    recent.SHARED.items.clear()
    a = split_grid.SqueezedPanels(names[:2], anchors={names[0]: (0.1, 0.1)}, zs={names[0]: 2.0})._prep(W, H)
    b = split_grid.SqueezedPanels(names[:2], anchors={names[0]: (0.9, 0.9)}, zs={names[0]: 2.0})._prep(W, H)
    assert a is not b and far(a[0][0], b[0][0]) > 2
    assert split_grid.SqueezedPanels(names[:2], anchors={names[0]: (0.9, 0.9)}, zs={names[0]: 2.0})._prep(W, H) is b


def test_popping_grid_fills_from_the_corners_to_the_middle(names):
    class Grid(split_grid.PoppingGrid):
        def word_tile(s, cw, ch):
            return np.full((ch, cw, 3), (0, 0, 255), np.uint8)

    v = Grid(names[:5], names[5], step=0.4, every=1, tr="WORD")
    back = v.image(0.0, 6.0, W, H)
    one = v.image(0.25 + 0.3, 6.0, W, H)
    changed = np.argwhere(np.abs(one.astype(int) - back).sum(2) > 0)
    assert changed[:, 0].max() < H / 2 and changed[:, 1].max() < W / 3 + 4, "the first tile is the top-left one"
    full = v.image(0.25 + 6 * 0.4 + 0.3, 6.0, W, H)
    assert full[H // 4, W // 6].tolist() != [0, 0, 255] and full[3 * H // 4, W // 6].tolist() == [0, 0, 255], (
        "the word is the middle tile of the list: the fourth of six"
    )
    assert split_grid.SPIRAL[9][-1] == 4, "nine tiles end on the centre"


# ---------------------------------------------------------------- on the beat
def test_beat_cuts_follow_the_shots_and_settle(names):
    a, b = names[0], names[1]
    v = beat_cuts.BeatCuts([(a, 2), (b, 1)], step=0.5)
    settled_a = v.finish(v.crop(a, W, H))
    assert far(v.image(0.25 + 0.9, 3.0, W, H), settled_a) < 0.5, "settled before the cut"
    assert far(v.image(0.25, 3.0, W, H), settled_a) > 1.0, "it arrives too close"
    settled_b = v.finish(v.crop(b, W, H))
    assert far(v.image(0.25 + 1.4, 3.0, W, H), settled_b) < 0.5
    assert far(v.image(0.25 + 1.5 + 0.01, 3.0, W, H), settled_b) > 1.0, "when the plans are over the last photo arrives once more…"

    class Held(beat_cuts.BeatCuts):
        rewind = True

    assert far(Held([(a, 2), (b, 1)], step=0.5).image(0.25 + 1.5 + 0.01, 3.0, W, H), settled_b) < 0.5, "…unless the view stays on its last plan"
    anchored = beat_cuts.BeatCuts([(a, 1, (0.1, 0.1))], step=0.5, anchors={a: (0.9, 0.9)})
    assert anchored.image(1.0, 3.0, W, H).shape == (H, W, 3)


def test_beat_cuts_check_the_photo_as_it_arrives(names):
    class Guarded(beat_cuts.BeatCuts):
        seen = []

        def check(s, n, f, what=""):
            s.seen.append(what)

    recent.SHARED.items.clear()
    Guarded([(names[0], 1)]).image(1.0, 3.0, W, H)
    assert "Loop (punch)" in Guarded.seen and "Loop" in Guarded.seen


def test_pushed_walk_pushes_the_previous_photo_aside(names):
    v = beat_cuts.PushedWalk(names[:3], step=0.5)
    still0, still1 = v.image(0.25 + 0.45, 3.0, W, H), v.image(0.25 + 0.95, 3.0, W, H)
    mid = v.image(0.25 + 0.5 + 0.08, 3.0, W, H)
    assert far(mid, still0) > 3 and far(mid, still1) > 3
    assert far(v.image(0.25 + 0.1, 3.0, W, H), still0) > 0.3, "the photo drifts while it is shown"
    back = beat_cuts.PushedWalk(names[:3], step=0.5, direction=-1).image(0.25 + 0.5 + 0.08, 3.0, W, H)
    assert far(back, mid) > 3


def test_sway_on_beat_swings_one_way_then_the_other(names):
    v = beat_cuts.SwayOnBeat(names[0], step=0.5, amp=6.0)
    left, right = v.image(0.25 + 0.4, 4.0, W, H), v.image(0.25 + 0.9, 4.0, W, H)
    assert far(left, right) > 3
    assert np.array_equal(left, v.image(0.25 + 1.4, 4.0, W, H)), "every other beat the same tilt"
    closer = beat_cuts.SwayOnBeat(names[0], step=0.5, amp=0.0, notches=(1.0, 1.5))
    assert far(closer.image(0.5, 4.5, W, H), closer.image(4.0, 4.5, W, H)) > 3


def test_settling_steps(names):
    n = names[0]
    z = [beat_cuts.settling_steps(n, 1.5, t, 0.5, 2, (1.0, 1.2, 1.4), anchor=(0.3, 0.6))[2] for t in (0.25, 1.0, 1.25, 2.2, 2.25, 9.0)]
    assert (
        z[0] == z[1] == 1.0
        and z[2] == pytest.approx(1.2 * 1.03)
        and z[3] == pytest.approx(1.2)
        and z[4] == pytest.approx(1.4 * 1.03)
        and z[5] == pytest.approx(1.4)
    )
    cx, cy, _ = beat_cuts.settling_steps(n, 1.5, 9.0, 0.5, 2, (1.0, 1.2, 1.4), anchor=(0.3, 0.6))
    assert (cx, cy) == pytest.approx((0.3, 0.6)), "at the last step the camera is on the anchor"
    assert beat_cuts.settling_steps(n, 1.5, 0.0, 0.5, 2, (1.0, 1.2, 1.4), anchor=(0.3, 0.6))[:2] == (0.5, 0.5)


# ---------------------------------------------------------------- prints
def test_fitted_print_fits_and_has_a_border(names):
    a = photos.photo(names[0], 600)
    p = print_shots.fitted_print(a, 100, 80, border=0.05, colour=(1, 2, 3))
    b = 5
    assert p.shape[1] - 2 * b <= 80 and p.shape[0] - 2 * b <= 100 and (p.shape[1] - 2 * b == 80 or p.shape[0] - 2 * b == 100)
    assert p[0, 0].tolist() == [1, 2, 3] and p[-1, -1].tolist() == [1, 2, 3]
    assert print_shots.fitted_print(a, 100, 80, finish=lambda x: x * 0, border=0.05)[50, 40].tolist() == [0, 0, 0]


def test_snapshot_freezes_into_a_print(names):
    class Snap(Noted, print_shots.Snapshot):
        pass

    v = Snap(names[0], step=0.5, click=2)
    before = v.image(0.25, 6.0, W, H)
    assert np.array_equal(before, v.finish(v.crop(names[0], W, H))), "full frame until the click"
    flash, after = v.image(1.26, 6.0, W, H), v.image(3.0, 6.0, W, H)
    assert flash.mean() > after.mean() + 40, "a flash on the click"
    table = v.table(0.5, W, H)
    assert (
        far(after[:, :6], table[:, :6]) < 12
        and far(after[H // 2 - 20 : H // 2 + 20, W // 2 - 20 : W // 2 + 20], table[H // 2 - 20 : H // 2 + 20, W // 2 - 20 : W // 2 + 20]) > 8
    )
    assert v.captions[-1][0] == pytest.approx(3.0 - 0.25 - 1.0 - 0.25) and v.captions[-1][2]["centre"] is True


def test_snapshot_without_a_click_opens_on_the_print(names):
    """click = 0 divided by zero during the first quarter of a second"""
    v = print_shots.Snapshot(names[0], click=0)
    assert v.image(0.0, 6.0, W, H).shape == (H, W, 3)

    class Quiet(print_shots.Snapshot):
        flash_without_click = False

    assert Quiet(names[0], click=0).image(0.26, 6.0, W, H).mean() < v.image(0.26, 6.0, W, H).mean() - 20, (
        "the look chooses whether the print still arrives in a flash"
    )


def test_side_print_leaves_room_for_its_caption(names):
    class Side(Noted, print_shots.SidePrint):
        pass

    lit = lambda o, v: np.argwhere(np.abs(o.astype(int) - v.backdrop(names[0], W, H)).sum(2) > 150)[:, 1].mean()  # noqa: E731
    right, left, alone = Side(names[0], tr="x"), Side(names[0], tr="x", side="g"), Side(names[0])
    assert lit(right.image(2.0, 4.0, W, H), right) > W / 2 + 20 > W / 2 - 20 > lit(left.image(2.0, 4.0, W, H), left)
    assert abs(lit(alone.image(2.0, 4.0, W, H), alone) - W / 2) < 20
    assert right.captions[-1][2]["x"] == pytest.approx(0.24) and left.captions[-1][2]["x"] == pytest.approx(0.76)


def test_album_spread_lays_the_prints_one_by_one(names):
    v = print_shots.AlbumSpread(names[:4], step=0.5)
    back = v.image(0.0, 8.0, W, H)
    covered = [float((np.abs(v.image(t, 8.0, W, H).astype(int) - back).sum(2) > 60).mean()) for t in (0.6, 1.6, 4.0)]
    assert 0.02 < covered[0] < covered[1] < covered[2]


def test_booth_strip_reveals_a_frame_per_beat(names):
    v = print_shots.BoothStrip(names[:4], step=0.5, ang=0.0)
    o = v.image(0.25 + 0.5 + 0.4, 6.0, W, H)
    grey = (np.abs(o.astype(int) - (226, 230, 232)).sum(2) < 12).mean(0)
    assert grey[: W // 2].sum() < grey[W // 2 :].sum() and grey[W // 2 :].max() > 0.3, "the two frames on the right are not exposed yet"
    assert (np.abs(v.image(5.0, 6.0, W, H).astype(int) - (226, 230, 232)).sum(2) < 12).mean() < 0.02


# ---------------------------------------------------------------- plate, portrait, openings
def test_turning_plate_turns_by_notches_and_reports_faces_outside(names, monkeypatch):
    class Plate(turning_plate.TurningPlate):
        out = []

        def frieze(s, w, h):
            return np.full((h, w, 3), (0, 255, 0), np.uint8)

        def outside(s, box):
            s.out.append(tuple(box[:2]))

    v = Plate(names[0], step=0.5, notch=60.0)
    assert v.angle(-0.1) == -60.0 and v.angle(0.49) == pytest.approx(0.0, abs=0.5) and v.angle(0.99) == pytest.approx(60.0, abs=0.5)
    assert Plate(names[0], step=0.5, direction=-1).angle(0.99) == pytest.approx(-60.0, abs=0.5)
    o = v.image(1.0, 4.0, W, H)
    assert o[int(H * 0.03), 10].tolist() == [0, 255, 0] and o[H - int(H * 0.03), 10].tolist() == [0, 255, 0], "the frieze, top and bottom"
    assert far(o, v.image(1.3, 4.0, W, H)) > 1
    monkeypatch.setitem(photos.IDX, names[1], dict(photos.IDX.get(names[1], {}), faces=[[0.45, 0.45, 0.1, 0.1], [0.0, 0.0, 0.1, 0.1]]))
    Plate(names[1], r=0.3).image(1.0, 4.0, W, H)
    assert set(Plate.out) == {(0.0, 0.0)}, "only the face in the corner is outside the disc"


def test_whole_portrait_cuts_nothing(names):
    tall = next(n for n in names if photos.photo(n, 200).shape[0] > photos.photo(n, 200).shape[1])
    a = photos.photo(tall, 2 * H)
    wide = whole_portrait.widened(a, W, H)
    assert wide.shape == (round(H * 1.06), int(W * 1.06), 3)
    k = H * 1.06 / a.shape[0]
    small = cv2.resize(a, (round(a.shape[1] * k), round(H * 1.06)), interpolation=cv2.INTER_AREA)
    x0 = (wide.shape[1] - small.shape[1]) // 2
    inner = slice(x0 + small.shape[1] // 4, x0 + 3 * small.shape[1] // 4)
    assert far(wide[:, inner], small[:, small.shape[1] // 4 : 3 * small.shape[1] // 4]) < 2, "the photo itself in the middle"
    assert whole_portrait.widened(a, W, H, x=0.3).shape == wide.shape
    v = whole_portrait.WholePortrait(tall, black=2.0)
    assert v.image(1.0, 10.0, W, H).shape == (H, W, 3) and v.image(9.75, 10.0, W, H).max() == 0


def test_dive_through_ends_on_the_second_photo(names):
    class Dive(dive_through.DiveThrough):
        def opening(s, nr):
            m = np.zeros((90, 160), np.float32)
            cv2.circle(m, (100, 40), 15, 1.0, -1)
            return m, (0.62, 0.45)

    v = Dive(names[0], names[1])
    assert v.n == names[1], "the shot is known by the photo it ends on"
    first = cv2.resize(photos.photo(names[0], 2 * W), (W, H))
    assert far(v.image(0.0, 5.0, W, H), first) < 25, "it opens on the first photo"
    assert np.array_equal(v.image(5.0, 5.0, W, H), v.crop(names[1], W, H, 1.0)), "and ends exactly on the second"
    with pytest.raises(NotImplementedError):
        dive_through.DiveThrough(names[0], names[1]).image(0.0, 5.0, W, H)


def test_arch_and_shifted_masks():
    m = carved_openings.arch(20, 40)
    assert m.shape == (40, 20) and m[39, 0] == 255 and m[0, 0] == 0 and m[1, 10] == 255, "square at the bottom, round at the top"
    s = carved_openings.shifted(m, 5, 0)
    assert s[30, :5].max() == 0 and np.array_equal(s[:, 5:], m[:, :15])


def test_niche_wall_lights_its_niches_one_by_one(names):
    niches = [(n, (0.5, 0.5), 1.0) for n in names[1:4]]
    v = carved_openings.NicheWall(names[0], niches, step=0.5)
    G = v.geom(W, H)
    assert len(G) == 3 and all(h == int(w * 1.4) for _, _, w, h in G) and G[0][0] < G[1][0] < G[2][0]
    assert len(carved_openings.NicheWall(names[0], niches * 2, rows=2).geom(W, H)) == 6
    empty, one, all_lit = (v.image(t, 6.0, W, H) for t in (0.0, 0.25 + 0.5 + 0.45, 5.0))
    inside = lambda o, i: o[G[i][1] + G[i][3] // 2 - 5 : G[i][1] + G[i][3] // 2 + 5, G[i][0] + G[i][2] // 2 - 5 : G[i][0] + G[i][2] // 2 + 5]  # noqa: E731
    assert far(inside(one, 0), inside(empty, 0)) > 5 and far(inside(one, 2), inside(empty, 2)) < 3
    assert far(inside(all_lit, 2), inside(empty, 2)) > 5
    assert v.caption_at()["y"] == 0.905 and carved_openings.NicheWall(names[0], niches, rows=2).caption_at()["T"] == 0.040


def test_turning_shaft_turns_inside_a_still_wall(names):
    class Shaft(carved_openings.TurningShaft):
        out = []

        def faces(s):
            return [(0.45, 0.45, 0.55, 0.55), (0.0, 0.0, 0.1, 0.1)]

        def outside(s, box):
            s.out.append(box)

    v = Shaft(names[0], r=0.3, turns=0.5, rock_wall=names[1])
    a, b = v.image(0.0, 6.0, W, H), v.image(3.0, 6.0, W, H)
    assert np.array_equal(a[:, :20], b[:, :20]), "the wall does not move"
    assert far(a[H // 2 - 30 : H // 2 + 30, W // 2 - 30 : W // 2 + 30], b[H // 2 - 30 : H // 2 + 30, W // 2 - 30 : W // 2 + 30]) > 3
    assert set(Shaft.out) == {(0.0, 0.0, 0.1, 0.1)}


def test_plate_title_snaps_its_name_in(names):
    class Title(title_card.PlateTitle):
        def frieze(s, w, h):
            return np.full((h, w, 3), (0, 255, 0), np.uint8)

    v = Title("Name", "its translation", names[0], day="day one", step=0.5)
    red = lambda o: (o[..., 2] > 150) & (o[..., 0] < 90) & (o[..., 1] < 90)  # noqa: E731
    green = lambda o: ((o[..., 1] > 200) & (o[..., 0] < 60) & (o[..., 2] < 60)).sum()  # noqa: E731
    start, snap, settled = v.image(0.2, 6.0, W, H), v.image(0.32, 6.0, W, H), v.image(3.0, 6.0, W, H)
    plate = np.argwhere(red(settled))
    assert len(plate) > 200 and abs(plate[:, 1].mean() - W / 2) < 6
    assert red(snap).sum() > 0 and np.ptp(np.argwhere(red(snap))[:, 1]) > np.ptp(plate[:, 1]), "it arrives larger than it settles"
    assert green(start) == 0 and green(settled) > 50, "the frieze comes last"
    assert v.plate_size("NAME", 0.17, "big", H)[0] > v.plate_size("NAME", 0.08, "big", H)[0]
