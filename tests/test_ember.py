"""The ember theme and what it is made of: transitions aimed at a point, fire, water, photos held on a point, nested zoom, slabs, faces, mosaic by levels, ember map, sky spots."""

import math
import os
import types

import cv2
import numpy as np
import pytest

from atelier import wipes
from atelier.compose import easing
from atelier.core import photos
from atelier.grading import fire_colours
from atelier.image import sky_spots
from atelier.maps import ember_map
from atelier.terrain.elevation import tile_name
from atelier.text import glyphs
from atelier.views import anchored, cooling_slabs, face_travel, full_frame, nested_zoom, photo_mosaic
from atelier.wipes import camera_moves, openings, water
from atelier.wipes import fire as fire_wipes

W, H = 320, 180


def flat(v, w=W, h=H):
    return np.full((h, w, 3), v, np.uint8)


def pattern(seed, w=W, h=H):
    """an image with details everywhere, the same for a given seed"""
    r = np.random.default_rng(seed)
    a = cv2.resize(r.integers(0, 255, (h // 6, w // 6, 3)).astype(np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(a, (0, 0), 1.2)


@pytest.fixture(scope="module")
def names(film):
    return sorted(photos.FILES)[:8]


A, B = pattern(1), pattern(2)


# ---------------------------------------------------------------- helpers
def test_step_between_is_the_smoothstep_of_an_interval():
    assert easing.step_between(0.5, 0.0, 1.0) == 0.5 and easing.step_between(-3, 0, 1) == 0 and easing.step_between(9, 0, 1) == 1
    assert np.allclose(easing.step_between(np.float32([2.0, 2.5, 3.0]), 2, 3), [0, 0.5, 1])


def test_bind_gives_a_shot_transition_with_its_settings():
    seen = {}

    def wipe(A, B, e, x, t=None, k=1):
        seen.update(x=x, t=t, k=k, e=e)
        return A

    tr = wipes.bind(wipe, 0.3, k=5)
    assert tr(None, None, A, B, 7.0, 0.4, W, H) is A and seen == dict(x=0.3, t=None, k=5, e=0.4)
    wipes.bind(wipe, 0.3, timed=True)(None, None, A, B, 7.0, 0.4, W, H)
    assert seen["t"] == 7.0, "timed: the time of the film is passed on"
    assert (wipes.bind(wipe, 0.3, after=lambda o: o * 0)(None, None, A, B, 0, 0, W, H) == 0).all(), "after: applied to the frame"


# ---------------------------------------------------------------- camera moves
@pytest.mark.parametrize("angle", [0.0, 180.0, -90.0, 37.0])
def test_whip_along_leaves_one_image_and_arrives_on_the_other(angle):
    assert np.array_equal(camera_moves.whip_along(A, B, 0.0, angle), A) and np.array_equal(camera_moves.whip_along(A, B, 1.0, angle), B)
    mid = camera_moves.whip_along(A, B, 0.5, angle)
    assert mid.shape == A.shape and np.abs(np.diff(mid.astype(int), axis=1)).mean() < np.abs(np.diff(A.astype(int), axis=1)).mean(), "blurred while it moves"


def test_whip_along_moves_the_way_the_camera_goes():
    left, right = flat(0), flat(0)
    left[:, : W // 2], right[:, W // 2 :] = 255, 255
    early = camera_moves.whip_along(flat(200), flat(20), 0.5, 0.0)
    assert early[:, : W // 4].mean() > early[:, -W // 4 :].mean(), "camera to the right: the first image leaves by the left, the next comes from the right"
    late = camera_moves.whip_along(flat(200), flat(20), 0.5, 180.0)
    assert late[:, : W // 4].mean() < late[:, -W // 4 :].mean()


def test_push_in_rushes_to_a_point_and_opens_the_next_image_from_it():
    p = (0.3, 0.6, 0.7, 0.4)
    assert np.array_equal(camera_moves.push_in(A, B, 0.0, *p), A) and np.array_equal(camera_moves.push_in(A, B, 1.0, *p), B)
    a, b = flat(200), flat(20)
    mid = camera_moves.push_in(a, b, 0.5, 0.5, 0.5, 0.5, 0.5).astype(int)
    assert mid[H // 2, W // 2].mean() < mid[2, 2].mean(), "the next image opens from the point"
    back = camera_moves.push_in(a, b, 0.5, 0.5, 0.5, 0.5, 0.5, -1).astype(int)
    assert back[H // 2, W // 2].mean() > back[2, 2].mean(), "pulling back: it closes on the point instead"


def test_match_landmarks_brings_two_points_onto_their_twins():
    a = flat(0)
    cv2.circle(a, (int(0.30 * W), int(0.5 * H)), 4, (255, 255, 255), -1)
    cv2.circle(a, (int(0.50 * W), int(0.5 * H)), 4, (255, 255, 255), -1)
    pA, pB = [(0.30, 0.5), (0.50, 0.5)], [(0.20, 0.5), (0.80, 0.5)]
    assert np.array_equal(camera_moves.match_landmarks(a, B, 0.0, pA, pB), a) and np.array_equal(camera_moves.match_landmarks(a, B, 1.0, pA, pB), B)
    o = camera_moves.match_landmarks(a, flat(0), 0.62, pA, pB, crossfade=(0.9, 0.95))
    xs = np.argwhere(o[H // 2, :, 0] > 100)[:, 0]
    left, right = xs[xs < W // 2].mean(), xs[xs >= W // 2].mean()
    assert abs(left - 0.20 * W) < 3 and abs(right - 0.80 * W) < 3, "the camera has advanced until the landmarks lie on those of the next image"


def test_reframe_glides_between_two_framings_of_one_photo():
    big = pattern(5, 640, 360)
    fa = cv2.resize(big[20:290, 40:520], (W, H), interpolation=cv2.INTER_AREA)
    fb = cv2.resize(big[60:330, 120:600], (W, H), interpolation=cv2.INTER_AREA)
    a, b = object(), object()
    first, last = camera_moves.reframe(a, b, fa, fb, 0.0, 0.0, W, H), camera_moves.reframe(a, b, fa, fb, 0.0, 1.0, W, H)
    assert np.abs(first.astype(int) - fa).mean() < 2 and np.abs(last.astype(int) - fb).mean() < 2, "it starts on one framing and ends on the other"
    mid = camera_moves.reframe(a, b, fa, fb, 0.0, 0.5, W, H).astype(int)
    blend = (fa.astype(int) + fb) // 2
    sharp = lambda o: np.abs(np.diff(o, axis=1)).mean()  # noqa: E731
    assert sharp(mid) > sharp(blend) * 1.15, "halfway it is one sharp image, not two images laid over each other"
    c, d = object(), object()
    assert camera_moves.reframe(c, d, flat(80), flat(90), 0.0, 0.5, W, H).shape == (H, W, 3), "nothing to match: a plain dissolve, no failure"


# ---------------------------------------------------------------- openings
def test_light_spread_opens_the_next_image_from_a_point():
    a, b = flat(20), flat(220)
    o = openings.from_light(a, b, 0.35, 0.25, 0.5).astype(int)
    assert o[H // 2, W // 4].mean() > 150 > o[H // 2, W - 3].mean(), "bright near the point, still the first image far from it"
    assert openings.from_light(a, b, 1.0, 0.25, 0.5).mean() > 200
    assert np.array_equal(openings.light_spread(a, b, 0.5, 0.5, 0.5), openings.light_spread(a, b, 0.5, 0.5, 0.5))


def test_portal_enters_an_area_where_the_next_image_already_is():
    a, b = flat(30), flat(210)
    assert np.array_equal(openings.portal(a, b, 0.0, 0.4, 0.5, 0.08, 0.12), a) and np.array_equal(openings.portal(a, b, 1.0, 0.4, 0.5, 0.08, 0.12), b)
    o = openings.portal(a, b, 0.4, 0.4, 0.5, 0.08, 0.12).astype(int)
    assert o[2, 2].mean() < 60 < o.max(), "the next image shows inside the area only"
    two = openings.portal(a, b, 0.3, 0.3, 0.5, 0.05, 0.08, second=(0.2, 0.0)).astype(int)
    one = openings.portal(a, b, 0.3, 0.3, 0.5, 0.05, 0.08).astype(int)
    assert two.sum() > one.sum(), "a second area shows the same image"
    tinted = openings.portal(a, b, 0.3, 0.4, 0.5, 0.08, 0.12, tint=(255, 0, 0)).astype(int)
    assert tinted[..., 0].max() - tinted[..., 2].max() > 20, "seen through a blue glass at first"


def test_outline_portal_and_the_lenses_of_a_drifting_view(names, monkeypatch):
    a, b = flat(30), flat(210)
    square = [[(100, 60), (140, 60), (140, 100), (100, 100)], [(180, 60), (220, 60), (220, 100), (180, 100)]]
    assert np.array_equal(openings.outline_portal(a, b, 0.0, square), a) and np.array_equal(openings.outline_portal(a, b, 1.0, square), b)
    o = openings.outline_portal(a, b, 0.3, square).astype(int)
    assert o[2, 2].mean() < 60 < o.max()
    seen = {}
    monkeypatch.setattr(openings, "outline_portal", lambda A, B, e, outlines, tint, arrival: seen.update(q=outlines) or A)
    view = full_frame.DriftFrame(names[0])
    shot = types.SimpleNamespace(view=view, t0=10.0, t1=14.0)
    openings.lens_portal(names[0], [[(0.5, 0.5), (0.6, 0.5), (0.6, 0.6)]])(shot, None, a, b, 12.0, 0.2, W, H)
    im = photos.photo(names[0], min(view.read_max, int(W * view.read_factor)))
    s, tx, ty = full_frame.drift_placement(names[0], im.shape[1], im.shape[0], 2.25 / 4.5, W, H, "forward", None, 1.0)
    assert seen["q"][0][0] == pytest.approx((0.5 * im.shape[1] * s + tx, 0.5 * im.shape[0] * s + ty)), "the outlines follow the drift of the view"


def test_drift_placement_is_what_drift_draws(names):
    a = photos.photo(names[0], 600)
    for direction in ("forward", "back", "left", "right", "rise"):
        s, tx, ty = full_frame.drift_placement(names[0], a.shape[1], a.shape[0], 0.3, W, H, direction)
        o = cv2.warpAffine(
            a, np.float32([[s, 0, tx], [0, s, ty]]), (W, H), flags=cv2.INTER_AREA if s < 0.6 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        assert np.array_equal(o, full_frame.drift(a, names[0], 0.3, W, H, direction))
        assert tx <= 0 and ty <= 0 and s * a.shape[1] + tx >= W - 1e-6, "the photo always fills the frame"


# ---------------------------------------------------------------- water, fire
def test_waterline_drowns_one_image_and_withdraws_on_the_other():
    a, b = flat(200), flat(60)
    assert np.array_equal(water.waterline(a, b, 0.0), a) and np.array_equal(water.waterline(a, b, 1.0), b)
    rising = water.waterline(a, b, 0.25, 1.0).astype(int)
    assert np.array_equal(rising[2], a[2]) and rising[-3].mean() < 190, "the water comes from the bottom; above the line, the image is untouched"
    under = water.waterline(a, b, 0.5, 1.0).astype(int)
    assert under[..., 0].mean() > under[..., 2].mean() + 20, "fully under water: blue, the reds are gone"
    assert not np.array_equal(water.waterline(a, b, 0.3, 1.0), water.waterline(a, b, 0.3, 1.4)), "the ripples move with the time"


def test_fire_tint_removes_olive_and_nothing_else():
    olive = np.full((4, 4, 3), (20, 150, 160), np.uint8)
    o = fire_colours.tint(olive)
    assert o[0, 0, 1] < 110 and o[0, 0, 2] >= 160, "a dull fire loses its green and keeps its red"
    sky = np.full((4, 4, 3), (200, 150, 90), np.uint8)
    assert np.array_equal(fire_colours.tint(sky), sky), "what is not fire (blue present) is left alone"
    assert fire_colours.tint(olive.astype(np.float32)).dtype == np.float32 and np.array_equal(fire_colours.tint(olive, 0.0), olive)
    assert (
        fire_colours.EMBER.shape == (1024, 3)
        and fire_colours.EMBER[0].sum() == 0
        and fire_colours.EMBER[-1, 2] == 255
        and (np.diff(fire_colours.EMBER[:, 2]) >= 0).all()
    ), "from black to pale yellow, red rising"


def test_burn_and_ember_fade_never_mix_at_their_ends():
    assert np.array_equal(fire_wipes.burn(A, B, 0.0), A) and np.array_equal(fire_wipes.burn(A, B, 1.0), B)
    half = fire_wipes.burn(flat(120), flat(120), 0.5).astype(int)
    assert (half[..., 2] - half[..., 0]).max() > 80, "the front glows red"
    f = fire_wipes.flame_field(W, H)
    assert f[-2].mean() < f[2].mean() and fire_wipes.flame_field(W, H) is f, "the fire starts at the bottom; the field is kept"
    assert np.array_equal(fire_wipes.ember_fade(A, B, 0.0), A) and np.array_equal(fire_wipes.ember_fade(A, B, 1.0), B)
    assert fire_wipes.ember_fade(A, B, 0.46).max() == 0, "black between the two: never a double image"
    dying = fire_wipes.ember_fade(flat(200), B, 0.3).astype(int)
    assert dying[0, 0, 2] > dying[0, 0, 1] > dying[0, 0, 0], "it reddens as it goes out"


# ---------------------------------------------------------------- views
class Dots(anchored.AnchoredSeries):
    """three synthetic photos of different sizes, each with a white dot where its subject is"""

    SIZES = [(600, 400), (500, 500), (800, 450)]

    def read(s, i, W):
        w, h = s.SIZES[i]
        a = np.full((h, w, 3), 40 + 40 * i, np.uint8)
        cv2.circle(a, (int(s.p[i][1] * w), int(s.p[i][2] * h)), 6, (255, 255, 255), -1)
        return a


SERIES = [("a", 0.3, 0.5, 0.2), ("b", 0.6, 0.4, 0.3), ("c", 0.5, 0.6, 0.25)]


def dot(o):
    ys, xs = np.nonzero(o[..., 0] > 235)
    return xs.mean(), ys.mean()


@pytest.mark.parametrize("settings", [dict(mode="crossfade"), dict(mode="crossfade", rise=True), dict(mode="crossfade", approach=True, weights=[1, 2, 1])])
def test_anchored_series_moves_the_subject_smoothly_and_never_shows_an_edge(settings):
    v = Dots(SERIES, passing=0.6, **settings)
    d = 9.0
    e, X, Y, L, dim = v.plan(d, W, H)
    for t in (0.4, 1.2, 3.9, 4.6, 8.0, 8.8):  # away from the passages, one photo shows: its subject is where the plan says
        j = int(t * anchored.FPS)
        x, y = dot(v.image(t, d, W, H))
        assert abs(x - X[j]) < 3 and abs(y - Y[j]) < 3
    assert np.abs(np.diff(X)).max() < W / 100 and np.abs(np.diff(Y)).max() < H / 100, "the point slides gently from one photo to the next: no jump"
    for i, (n, ax, ay, ta) in enumerate(SERIES):
        seen = (e[i] > 0) & ((e[i + 1] < 1) if i + 1 < len(SERIES) else True)
        sc = np.exp(L[seen]) / (ta * dim[i][1])
        assert (X[seen] - ax * dim[i][0] * sc <= 1e-6).all() and (X[seen] + (1 - ax) * dim[i][0] * sc >= W - 1e-6).all(), (
            "each photo covers the frame while it shows"
        )
    if settings.get("rise"):
        back = lambda L: -np.minimum(np.diff(L), 0).sum()  # noqa: E731
        plain = Dots(SERIES, passing=0.6, mode="crossfade").plan(d, W, H)[3]
        assert np.diff(L).min() > -0.02 and back(L) < back(plain) / 3 and L[-1] > L[0], "rise: one long move forward, with next to no step back"


def test_anchored_series_target_holds_the_point_in_place():
    v = Dots(SERIES, passing=0.6, mode="crossfade", target=(0.4, 0.45))
    P = np.array([dot(v.image(t, 8.0, W, H)) for t in np.linspace(0.1, 7.9, 12)])
    assert np.abs(P[:, 0] - 0.4 * W).max() < 2.5 and np.abs(P[:, 1] - 0.45 * H).max() < 2.5
    halo = Dots(SERIES, passing=0.6).image(2.67, 8.0, W, H)
    assert halo.shape == (H, W, 3) and halo.dtype == np.uint8


def test_nested_zoom_falls_from_the_wide_photo_to_the_target(names, monkeypatch):
    wide = np.full((400, 600, 3), 60, np.uint8)
    close = np.full((400, 600, 3), 200, np.uint8)
    cv2.circle(close, (300, 200), 30, (0, 0, 255), -1)
    monkeypatch.setattr(photos, "photo", lambda n, w: {"wide": wide, "close": close}[n])
    k = 0.25
    levels = [dict(photo="wide"), dict(photo="close", link=nested_zoom.link([[k, 0, 1600 * 0.375], [0, k, 1600 * 2 / 3 * 0.375]]), fade=(0.6, 1.1))]
    v = nested_zoom.NestedZoom(levels, (0.5, 0.5), end=1.5, atmosphere=None)
    first, last = v.image(0.0, 6.0, W, H), v.image(6.0, 6.0, W, H)
    assert abs(int(first[5, 5, 0]) - 60) < 3, "it starts in the wide photo"
    assert last[H // 2, W // 2, 2] > 200 and last[H // 2, W // 2, 0] < 40, "it ends on the target of the last photo, in the middle of the frame"
    assert abs(int(last[3, 3, 0]) - 200) < 6, "the last photo has taken the whole frame"
    hot = nested_zoom.NestedZoom(levels, (0.5, 0.5), end=1.5).image(5.0, 6.0, W, H)
    assert hot.shape == (H, W, 3) and not np.array_equal(hot, v.image(5.0, 6.0, W, H)), "over a fire: gas, embers and heat are added"
    assert np.allclose(nested_zoom.link([[1, 0, 5], [0, 1, 7]]), [[1, 0, 5], [0, 1, 7], [0, 0, 1]])


def test_whole_layout_crops_nothing_and_cooling_slabs_cool(names):
    for R in ([1.5], [1.5, 0.67], [1.5, 1.5, 0.67], [1.5, 1.33, 1.78, 0.75]):
        C = cooling_slabs.whole_layout(R, 1600, 900, 0.02)
        assert all(abs(w / h - r) < 0.02 for (x, y, w, h), r in zip(C, R)), "every photo keeps its shape"
        assert all(x >= 0 and y >= 0 and x + w <= 1600 and y + h <= 900 for x, y, w, h in C)
        boxes = [(x, y, x + w, y + h) for x, y, w, h in C]
        assert not any(a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3] for i, a in enumerate(boxes) for b in boxes[i + 1 :]), (
            "no photo over another"
        )
    v = cooling_slabs.CoolingSlabs(names[0], names[1], names[2])
    hot, cold = v.image(0.25, 4.0, W, H).astype(int), v.image(3.5, 4.0, W, H).astype(int)
    assert (hot[..., 2] - hot[..., 0]).mean() > (cold[..., 2] - cold[..., 0]).mean() + 5, "it arrives in ember colours and cools into the photo"
    assert v.image(0.0, 4.0, W, H).mean() < 15, "nothing yet at the very start but the first glow of the cracks"


def test_face_travel_passes_along_the_faces_then_shows_the_whole_photo(names, monkeypatch):
    n = names[0]
    monkeypatch.setitem(
        photos.IDX,
        n,
        dict(photos.IDX.get(n, {}), faces=[[0.15, 0.4, 0.06, 0.1], [0.8, 0.42, 0.06, 0.1]], people=[[0.1, 0.35, 0.15, 0.5], [0.75, 0.38, 0.15, 0.5]]),
    )
    seen = []
    real = cv2.warpAffine
    monkeypatch.setattr(face_travel.cv2, "warpAffine", lambda a, M, *k, **kw: seen.append((a.shape, M.copy())) or real(a, M, *k, **kw))
    v = face_travel.FaceTravel(n)
    for t in (0.1, 1.4, 2.8, 5.9):
        assert v.image(t, 6.0, W, H).shape == (H, W, 3)
    centre = [(W / 2 - M[0, 2]) / M[0, 0] / shape[1] for shape, M in seen]
    zoom = [M[0, 0] for shape, M in seen]
    assert centre[0] < centre[1] < centre[2], "the camera travels from the face on the left to the one on the right"
    assert zoom[3] < zoom[0] and abs(centre[3] - 0.5) < 0.02, "then it pulls back to the whole photo"
    back = face_travel.FaceTravel(n, direction=-1)
    seen.clear()
    back.image(0.1, 6.0, W, H)
    assert (W / 2 - seen[0][1][0, 2]) / seen[0][1][0, 0] / seen[0][0][1] > 0.5, "direction=-1: from the right"


def test_levelled_mosaic_builds_its_levels_once_and_pulls_back(film, names, monkeypatch):
    monkeypatch.setattr(photo_mosaic.LevelledMosaic, "folder", "work/mosaic_test")
    v = photo_mosaic.LevelledMosaic(names[1], names[0], G=8, hold=0.5, end=0.5)
    assert set(v.pool(avoid=[names[2]])) <= set(photos.FILES) - {names[2]}
    v.prepare()
    d = f"{film}/work/mosaic_test"
    J = photo_mosaic._mosaic_meta(d)
    assert J["G"] == 8 and J["levels"][0][:2] == [0, 8] and J["levels"][-1][2] > J["levels"][0][2], (
        "level 0 holds every tile, the last ones only the middle, larger"
    )
    assert np.load(d + "/offset.npy").shape == (8, 8, 3) and cv2.imread(d + "/target.png").shape[:2] == (8 * 18, 8 * 32)
    first, last = v.image(0.3, 8.0, W, H), v.image(7.9, 8.0, W, H)
    start = photos.photo(names[0], 480)
    h = int(start.shape[1] * 9 / 16)
    y = max(0, (start.shape[0] - h) // 2)
    assert np.abs(first.astype(int) - cv2.resize(start[y : y + h], (W, H), interpolation=cv2.INTER_AREA)).mean() < 12, (
        "it starts on the departure photo, full frame"
    )
    target = cv2.resize(cv2.imread(d + "/target.png"), (W, H), interpolation=cv2.INTER_AREA).astype(int)
    assert np.abs(last.astype(int) - target).mean() < np.abs(first.astype(int) - target).mean(), "pulled back, the tiles draw the target"


# ---------------------------------------------------------------- ember map
@pytest.fixture(scope="module")
def tiles(tmp_path_factory):
    """one invented elevation tile: a cone 1500 m high on a plain at 100 m, a flat lake at 30 m in a corner"""
    d = tmp_path_factory.mktemp("tiles")
    n = 600
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    z = 100 + 1400 * np.clip(1 - np.hypot(xx - 300, yy - 300) / 120, 0, 1)
    z[:150, :150] = 30
    cv2.imwrite(f"{d}/{tile_name(10, 20)}", z.astype(np.float32))
    return str(d)


def test_ember_map_relief_water_and_flow(tiles):
    la, lo, k = ember_map.frame((10.5, 20.5, 111.0), W, H)
    assert k == pytest.approx(111.0 / W) and la[0, 0] > la[-1, 0] and lo[0, 0] < lo[0, -1], "north up, east right"
    x, y = ember_map.to_xy(10.5, 20.5, (10.5, 20.5, 111.0), W, H)
    assert (x, y) == (W / 2, H / 2)
    h = ember_map.relief(np.float32([[10.5, 10.9, 55.0]]), np.float32([[20.5, 20.1, 3.0]]), tiles)
    assert h[0, 0] > 1400 and abs(h[0, 1] - 30) < 1 and h[0, 2] == 0, "the summit, the lake, and the sea where there is no tile"
    o, lake = ember_map.background((10.5, 20.5, 111.0), W, H, tiles)
    assert o[H // 2, W // 2].sum() > o[H // 2, 5].sum() + 150, "the higher, the hotter"
    assert lake.any() and not lake[H // 2, W // 2]
    route = ember_map.Route([("PORT", 10.2, 20.2, None), ("SUMMIT", 10.5, 20.5, "1 500 m"), ("LAKE", 10.8, 20.8, None)], {0: [(10.25, 20.45)]})
    S, d, ue = route.trace
    assert (
        ue[0] == 0
        and ue[-1] == 1
        and 0 < ue[1] < 1
        and (np.diff(d) >= 0).all()
        and route.km_lon == pytest.approx(ember_map.KM_LON * math.cos(math.radians(10.5)))
    )
    v = ember_map.EmberMap(route, 0, 2, [(10.5, 20.5, 111.0), (10.6, 20.6, 90.0)], tiles)
    early, late = v.image(1.0, 8.0, W, H).astype(int), v.image(7.5, 8.0, W, H).astype(int)
    assert late[..., 2].sum() > early[..., 2].sum(), "the flow has advanced: more lava on the map"
    assert v.camera(0.0) == pytest.approx((10.5, 20.5, 111.0)) and v.camera(1.0) == pytest.approx((10.6, 20.6, 90.0))
    assert ember_map.EmberMap(route, 0, 1, [(10.5, 20.5, 111.0)], tiles).image(2.0, 4.0, 2800, 1574).shape == (1574, 2800, 3), (
        "above 2600 pixels the relief is computed at half size"
    )


def test_headroom_keeps_the_accents_of_capitals():
    plain, roomy = glyphs.word_mask("CAÑÓN", glyphs.DIN, 60), glyphs.word_mask("CAÑÓN", glyphs.DIN, 60, 0.32)
    assert roomy.shape[0] == plain.shape[0] + int(60 * 0.32) and roomy.shape[1] == plain.shape[1]
    assert np.array_equal(roomy[int(60 * 0.32) :][5:], plain[5:]), "the text itself has not moved in its mask"
    a = glyphs.shadowed(flat(40), "CAÑÓN", 0.1, 0.4, 0.3, headroom=0.32)
    b = glyphs.shadowed(flat(40), "CAÑÓN", 0.1, 0.4, 0.3)
    top = lambda o: np.argwhere(o[..., 0] > 200)[:, 0].min()  # noqa: E731
    assert top(a) <= top(b), "with headroom the accent rises above the line instead of being cut"


# ---------------------------------------------------------------- sky spots
def test_sky_spots_are_found_in_the_sky_only_and_filled():
    a = np.full((800, 1200, 3), (215, 190, 170), np.uint8)
    a[560:] = (40, 60, 50)  # the ground
    a[300:560, 500:560] = (35, 40, 45)  # someone standing against the sky
    cv2.circle(a, (250, 140), 9, (196, 172, 153), -1)  # a spot in the open sky
    cv2.circle(a, (575, 320), 7, (196, 172, 153), -1)  # the same right beside the person
    a = cv2.GaussianBlur(a, (0, 0), 2.5)
    m = sky_spots.mask(a)
    assert m.shape == a.shape[:2] and m[140, 250] == 1 and m[700, 600] == 0 and m[400, 530] == 0
    assert m[320, 575] == 0 or sky_spots.mask(a, fine=True)[320, 575] == 1, "a large blurred spot beside a silhouette is left alone"
    o = sky_spots.clean(a, passes=2)
    assert abs(int(o[140, 250, 0]) - 215) < 10 < abs(int(a[140, 250, 0]) - 215) and np.array_equal(o[650:], a[650:]), (
        "the spot is filled from the sky around it; the ground is untouched"
    )


def test_the_ember_theme_registers_its_transitions_and_binds_the_others():
    from atelier.core import engine
    from atelier.themes import ember

    assert {"burn", "ember_fade", "smoke", "ash"} <= set(engine.EXTRA)
    for tr in (ember.whip(90.0), ember.push(0.4, 0.5), ember.light(0.5, 0.4), ember.water, ember.landmarks([(0.3, 0.5), (0.5, 0.5)], [(0.2, 0.5), (0.8, 0.5)])):
        assert tr(None, None, A, B, 1.0, 0.5, W, H).shape == (H, W, 3)
    red = ember.lava(ember.light(0.5, 0.5))(None, None, flat((20, 150, 160)), flat((20, 150, 160)), 0.0, 0.5, W, H)
    assert red[..., 1].mean() < 130, "lava: the frame goes through the fire tint"
    f = ember.Film("CLIP", 2, 3, stab=False, cy=0.0)
    assert os.path.basename(f.folder()) == "CLIP_2_3" and isinstance(f, ember.clip_view.StabilisedClip)
