"""Place-name plates and labels held over several shots."""

import numpy as np
import pytest

from atelier import project  # noqa: F401
from atelier.core import engine
from atelier.text import held_label, plates

W, H = 320, 180
FONT = next(iter(engine.POLICES))


def flat(v=120):
    return np.full((H, W, 3), v, np.uint8)


def a_plate(w=60, h=30, v=250):
    return np.full((h, w, 3), v, np.uint8), np.full((h, w), 255, np.uint8)


# ---------------------------------------------------------------- when and where
def test_presence_rises_then_falls():
    assert plates.presence(0.0, 5.0) == 0 and plates.presence(1.0, 5.0) == 1 and plates.presence(1.0, 0.0) == 0
    assert 0 < plates.presence(0.1, 5.0) < plates.presence(0.2, 5.0) < 1
    assert plates.presence(1.0, 0.125) == pytest.approx(0.5), "linear over the last quarter second"
    assert plates.presence(0.3, 5.0, delay=0.3) == 0 and plates.presence(1.0, 0.0, pad=0.05) == pytest.approx(0.2)
    assert plates.presence(0.2, 5.0, rise=0.4, power=1) == pytest.approx(0.5)


def test_corner_places_and_slides():
    assert plates.corner(W, H, 60, 30) == (int(W * 0.03), int(H * 0.955 - 30)), "bottom left by default"
    assert plates.corner(W, H, 60, 30, "d", True) == (int(W * 0.97 - 60), int(H * 0.045))
    assert plates.corner(W, H, 60, 30, "c")[0] == 130 and plates.corner(W, H, 60, 30, "c", y=0.5)[1] == 75
    assert plates.corner(W, H, 60, 30, "c", centre=None)[0] == plates.corner(W, H, 60, 30, "d")[0], "a look without centred plates"
    assert plates.corner(W, H, 60, 30, "x", centre="*")[0] == 130 and plates.corner(W, H, 60, 30, "d", centre="*")[0] == int(W * 0.97 - 60)
    assert plates.corner(W, H, 60, 30, "g", e=0.0)[0] == 0 and plates.corner(W, H, 60, 30, "d", e=0.0)[0] == int(W * 0.97 - 60 + W * 0.03)
    assert plates.corner(W, H, 60, 30, "g", e=0.0, slide=0.5)[0] < 0
    assert plates.corner_box(60, 30, W, H, 5, "d") == (int(W * 0.97 - 60) + 5, int(H * 0.955 - 30) + 5, int(W * 0.97) - 5, int(H * 0.955 - 30) + 25)


# ---------------------------------------------------------------- pastes
def test_lay_pastes_with_a_shadow_and_clips():
    img, al = a_plate()
    o = plates.lay(flat(), img, al, 100, 50)
    assert (o[50:80, 100:160] == 250).all() and o[81, 130].max() < 120 and (o[20, 20] == 120).all(), "the plate, its shadow below, the rest untouched"
    assert o[81, 130].max() < plates.lay(flat(), img, al, 100, 50, ombre=0.1)[81, 130].max()
    assert (plates.lay(flat(), img, al, 100, 50, ombre=0)[81, 130] == 120).all()
    half = plates.lay(flat(), img, al, 100, 50, 0.5, 0)
    assert (half[60, 120] == 185).all()
    f = flat()
    assert plates.lay(f, img, al, 100, 50, 0.0) is f and (f == 120).all()
    assert plates.lay(flat(), img, al, W - 20, H - 10).shape == (H, W, 3) and (plates.lay(flat(), img, al, W + 5, 5) == 120).all()


def test_lay_float_needs_room_for_its_shadow():
    p, al = np.full((30, 60, 3), 250, np.float32), np.ones((30, 60), np.float32)
    o = plates.lay_float(flat(), p, al, 100, 50, 1.0, 4)
    assert (o[50:80, 100:160] == 250).all() and o[84, 130].max() < 120
    edge = plates.lay_float(flat(), p, al, 2, 50, 1.0, 4)
    assert (edge[50:80, 2:62] == 250).all() and (edge[84, 30] == 120).all(), "no shadow when it would leave the frame"
    assert (plates.lay_float(flat(), p, al, 100, 50, 0.5, 4, ombre=0)[60, 120] == 185).all()


def test_shadow_paste_goes_through_the_engine_paste(film):
    img, m = a_plate()
    o = plates.shadow_paste(flat(), img, m, 100, 50, 10, 3.0, 0.5, -10, -6)
    assert (o[55:75, 105:155] == 250).all() and o[82, 130].max() < o[49, 130].max() < 120, "shadow all around, heavier below"
    faint = plates.shadow_paste(flat(), img, m, 100, 50, 10, 3.0, 0.5, -10, -6, opacity=0.5)
    assert 120 < faint[60, 120].max() < 250


def test_corner_label_is_the_whole_pipeline():
    img, al = a_plate()
    drawn = []

    def art():
        drawn.append(1)
        return img, al

    f = flat()
    assert plates.corner_label(f, art, 0.0, 5.0) is f and not drawn, "not there yet: the plate is not even drawn"
    o = plates.corner_label(flat(), art, 1.0, 5.0)
    x, y = plates.corner(W, H, 60, 30)
    assert drawn and (o[y : y + 30, x : x + 60] == 250).all()
    late = plates.corner_label(flat(), (img, al), 0.5, 5.0, "d", True, timing=(0.3, 0.4, 0.25, 0.05))
    cols = np.where((late > 200).all(2).any(0))[0]
    assert cols.min() > W // 2 and (late[:40] > 125).any() and late.max() < 250, "on the right, at the top, still coming in"


# ---------------------------------------------------------------- plates without art
def test_colour_plate_opens_from_the_left(film):
    o = flat()
    w, h = plates.colour_plate(o, "CAMP", 0.1, 0.5, 0.2, FONT, (0, 0, 200), (255, 255, 255), opa=1.0)
    assert (w, h) == plates.colour_plate_size("CAMP", 0.2, FONT, H)
    box = o[90 : 90 + h, 32 : 32 + w]
    assert ((box == (0, 0, 200)).all(2) | (box[..., 0] > 0)).all() and (box == 255).all(2).any(), "the plate and white letters inside"
    assert (o[:, :32] == 120).all() and (o[:, 32 + w :] == 120).all()
    part = flat()
    plates.colour_plate(part, "CAMP", 0.1, 0.5, 0.2, FONT, (0, 0, 200), e=0.5, opa=1.0)
    assert (part[:, 32 + w // 2 + 1 :] == 120).all() and (part[95, 34] == (0, 0, 200)).all()
    closed = flat()
    assert plates.colour_plate(closed, "CAMP", 0.1, 0.5, 0.2, FONT, e=0.0) == (w, h) and (closed == 120).all()
    centred = flat()
    plates.colour_plate(centred, "CAMP", 0.5, 0.5, 0.2, FONT, (0, 0, 200), centre=True, opa=1.0)
    cols = np.where((centred != 120).any(2).any(0))[0]
    assert abs((cols.min() + cols.max()) / 2 - W / 2) <= 1


def test_band_slides_in_and_stays_in_the_frame():
    assert (plates.band(flat(), "CAMP", 0.3, 5.0, (200, 0, 0)) == 120).all() and (plates.band(flat(), "", 2.0, 5.0, (200, 0, 0)) == 120).all()
    o = plates.band(flat(), "CAMP", 2.0, 5.0, (200, 0, 0))
    blue = np.argwhere((o == (200, 0, 0)).all(2))
    assert len(blue) and blue[:, 1].min() >= int(W * 0.045) and blue[:, 0].max() <= int(H * 0.90)
    assert (o == (246, 240, 228)[::-1]).all(2).any() and (o == (255, 255, 255)).all(2).any() and (o == 0).all(2).any(), "letters, border, shadow"
    moving = plates.band(flat(), "CAMP", 0.4, 5.0, (200, 0, 0))
    assert np.argwhere((moving == (200, 0, 0)).all(2))[:, 1].max() < blue[:, 1].max()


# ---------------------------------------------------------------- held labels
class Shot:
    def __init__(s, t0, t1, dessus=None):
        s.t0, s.t1, s.dessus = t0, t1, dessus


def group():
    return [Shot(10.0, 12.0), Shot(12.0, 13.5), Shot(13.5, 17.0)]


@pytest.mark.parametrize("rule", [held_label.from_first_shot, held_label.on_the_clock, held_label.summed_durations])
def test_the_three_rules_count_over_the_whole_group(rule):
    S = group()
    assert rule(S, 0, 0.5, 1.5) == pytest.approx((0.5, 6.5))
    assert rule(S, 1, 1.0, 0.5) == pytest.approx((3.0, 4.0))
    assert rule(S, 2, 3.5, 0.0) == pytest.approx((7.0, 0.0))


def test_hold_draws_over_every_shot_of_the_group():
    seen = []
    S = group()
    S[1].dessus = lambda o, t, re: o + ["first"]
    assert held_label.hold(S, lambda o, a, b: seen.append((a, b)) or o + ["label"], start=0.25, end=0.5) is S
    assert S[1].dessus([], 1.0, 0.5) == ["first", "label"] and seen[-1] == pytest.approx((2.75, 3.5))
    assert S[0].dessus([], 0.0, 2.0) == ["label"] and seen[-1] == pytest.approx((-0.25, 6.5))
    T = group()
    T[1].dessus = lambda o, t, re: o + ["first"]
    held_label.hold(T, lambda o, a, b: o + ["label"], held_label.on_the_clock, over=False)
    assert T[1].dessus([], 1.0, 0.5) == ["label"], "over=False replaces what the shot had"
    one = Shot(0.0, 1.0)
    assert held_label.as_list(one) == [one] and held_label.as_list(S) is S
