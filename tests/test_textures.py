"""The procedural textures: noise, thumbnails, papers, cloths, stone, relief, lacquer, pigment, night lights."""

import math

import numpy as np
import pytest

from atelier import project  # noqa: F401
from atelier.textures import cloth, engraving, lacquer, night_lights, noise, paper, pigment, stone, vignette

W, H = 160, 90


# ---------------------------------------------------------------- noise
def test_cells_are_seeded_smooth_and_centred():
    a = noise.cells(W, H, 8, 3)
    assert a.shape == (H, W) and a.dtype == np.float32 and -0.75 < a.min() < -0.2 and 0.2 < a.max() < 0.75
    assert np.array_equal(a, noise.cells(W, H, 8, 3)) and not np.array_equal(a, noise.cells(W, H, 8, 4))
    assert np.abs(np.diff(noise.cells(W, H, 40, 3), axis=1)).mean() < np.abs(np.diff(a, axis=1)).mean(), "a larger cell is smoother"


def test_cells01_is_another_generator():
    b = noise.cells01(W, H, 8, 3)
    assert b.shape == (H, W) and b.dtype == np.float32 and 0.3 < b.mean() < 0.7
    assert not np.allclose(b - 0.5, noise.cells(W, H, 8, 3), atol=0.01), "not the same draws: the two are not interchangeable"


# ---------------------------------------------------------------- thumbnails
def test_oval_vignette():
    v = vignette.oval(W, H, 0.5)
    assert v.shape == (H, W, 1) and v.dtype == np.float32
    assert v[H // 2, W // 2, 0] == pytest.approx(1, abs=0.001) and v[0, 0, 0] == pytest.approx(0.5, abs=0.001)
    assert v[0, W // 2, 0] > v[H // 2, 0, 0], "flattened: top and bottom darken less than the sides"
    assert vignette.oval(W, H, 0.5) is v


def test_multiplier_vignette_full_and_on_a_grid():
    full = vignette.multiplier_u8(W, H, 0.34, 1.3)
    assert full.shape == (H, W, 3) and full.dtype == np.uint8
    assert full[H // 2, W // 2, 0] >= 254 and full[0, 0, 0] == int((1 - 0.34) * 255)
    coarse = vignette.multiplier_u8(W * 4, H * 4, 0.34, 1.3, (W, H))
    assert coarse.shape == (H * 4, W * 4, 3) and abs(int(coarse[0, 0, 0]) - int(full[0, 0, 0])) <= 2
    assert (vignette.multiplier_u8(W, H, 0.0, 1.0) == 255).all()


# ---------------------------------------------------------------- papers
@pytest.mark.parametrize("sheet", [paper.aged, paper.grained, paper.contoured])
def test_sheets_are_seeded_and_take_their_colour(sheet):
    a = sheet(W, H, 2, colour=(200, 220, 230))
    assert a.shape == (H, W, 3) and a.dtype == np.uint8 and sheet(W, H, 2, colour=(200, 220, 230)) is a
    assert not np.array_equal(a, sheet(W, H, 3, colour=(200, 220, 230))), "another seed, another sheet"
    centre = a[H // 3 : 2 * H // 3, W // 3 : 2 * W // 3].reshape(-1, 3).mean(0)
    assert np.abs(centre - (200, 220, 230)).max() < 14, "the colour asked for, in the middle"
    blue = sheet(W, H, 2, colour=(230, 200, 150))[H // 2, W // 2]
    assert blue[0] > blue[2]


def test_aged_paper_browns_at_the_edges_and_contours_draw_lines():
    a = paper.aged(W, H, 1)
    assert a[:3].mean() < a[H // 2 - 5 : H // 2 + 5, W // 2 - 5 : W // 2 + 5].mean() - 30
    g = paper.grained(W, H, 1)
    assert g[:3].mean() < g[H // 2 - 5 : H // 2 + 5].mean(), "slightly darker edges"
    plain, lined = paper.contoured(640, 360, 3, strength=0), paper.contoured(640, 360, 3, strength=40)
    assert (plain == (248, 246, 243)).all()
    dark = (lined.astype(int).sum(2) < plain.astype(int).sum(2) - 30).mean()
    assert 0.002 < dark < 0.4, "thin lines on a white page"


# ---------------------------------------------------------------- cloths
def test_weave_grain_multiplies_gently():
    g = cloth.weave_grain(W, H)
    assert g.shape == (H, W, 1) and 0.85 <= g.min() and g.max() <= 1.1 and abs(float(g.mean()) - 1) < 0.01
    o = np.full((H, W, 3), 200, np.uint8)
    b = cloth.grain_over(o)
    assert b.dtype == np.uint8 and not np.array_equal(b, o) and np.abs(b.astype(int) - 200).max() <= 30
    assert np.array_equal(cloth.grain_over(o, 7), b) and not np.array_equal(cloth.grain_over(o, 8), b)


def test_damask_weaves_its_motif_tone_on_tone():
    d = cloth.damask(200, 120, 720, (30, 40, 120), (60, 90, 200))
    assert d.shape == (120, 200, 3) and d.dtype == np.float32
    assert np.abs(np.median(d.reshape(-1, 3), 0) - (30, 40, 120)).max() < 12, "mostly the ground colour"
    assert d[..., 2].max() > 150, "the motif shows in its own colour"
    small = cloth.damask(200, 120, 360, (30, 40, 120), (60, 90, 200))
    assert not np.array_equal(small, d), "the pattern follows the height of the frame"


# ---------------------------------------------------------------- stone and relief
def test_tuff_has_its_colour_and_horizontal_strata():
    s = stone.tuff(H, W)
    assert s.shape == (H, W, 3) and s.dtype == np.float32 and 0 <= s.min() and s.max() <= 255
    assert np.abs(s.reshape(-1, 3).mean(0) - (150, 186, 210)).max() < 8
    assert stone.tuff(H, W) is s and not np.array_equal(stone.tuff(H, W, 6), s)
    plain = stone.tuff(360, 640, 5, 1.0, (100, 100, 100), (30, 0, 0))
    rows, columns = plain[..., 0].mean(1).std(), plain[..., 0].mean(0).std()
    assert rows > columns * 1.5, "the strata run along the rows"


def square():
    c = np.zeros((H, W), np.float32)
    c[30:60, 50:110] = 1
    return c


def test_carve_darkens_the_hollow_and_lights_the_far_edge():
    o = engraving.carve(np.full((H, W, 3), 150, np.float32), square(), -math.pi / 2, 4)  # light from the top
    assert o[45, 80].mean() == pytest.approx(150 * 0.52, abs=1), "the bottom of the hollow"
    assert o[31, 80].mean() < o[45, 80].mean() < o[58, 80].mean(), "shadow under the top edge, rim of light at the bottom"
    assert o[10, 10].mean() == pytest.approx(150)
    assert np.array_equal(engraving.shifted(square(), 5, 0)[:, 5:], square()[:, :-5])


def test_emboss_lights_the_near_edge_and_casts_a_shadow_outside():
    o = engraving.emboss(np.full((H, W, 3), 150, np.float32), square(), -math.pi / 2, 6)
    assert o[31, 80].mean() > 150, "bright rim on the light side"
    assert o[63, 80].mean() < 150, "shadow below, outside the shape"
    assert o[45, 80].mean() == pytest.approx(150, abs=1)


# ---------------------------------------------------------------- lacquer, pigment
def test_lacquer_wears_through_cinnabar_and_gold():
    top, under = np.full((H, W, 3), 15, np.uint8), np.full((H, W, 3), 255, np.uint8)
    untouched, v = lacquer.wear_through(top, under, np.full((H, W), -1.0, np.float32), W, H)
    assert np.allclose(untouched, 15) and v.shape == (H, W)
    gone, _ = lacquer.wear_through(top, under, np.full((H, W), 9.0, np.float32), W, H)
    assert np.allclose(gone, 255)
    depth = np.tile(np.linspace(0, 2.4, W, dtype=np.float32), (H, 1))
    o, _ = lacquer.wear_through(top, under, depth, W, H, cinnabar=(0, 0, 200), gold=(0, 200, 200))
    red = (o[..., 2] > 80) & (o[..., 1] < 60)
    gold = (o[..., 2] > 80) & (o[..., 1] > 80) & (o[..., 0] < 60)
    assert red.any() and gold.any() and np.nonzero(red)[1].mean() < np.nonzero(gold)[1].mean(), "cinnabar first, gold deeper"
    assert lacquer.strata(W, H).shape == (H, W) and 0 < lacquer.strata(W, H).min() and lacquer.strata(W, H).max() < 1.1
    leaf = lacquer.gold_leaf(W, H, (10, 100, 200))
    assert leaf.shape == (H, W, 3) and leaf[..., 2].mean() > leaf[..., 1].mean() > leaf[..., 0].mean()
    assert np.array_equal(lacquer.blend(top, under, np.ones((H, W))), under)


def test_gild_fills_the_mask_and_uneven_keeps_the_picture():
    o = np.full((H, W, 3), 20, np.uint8)
    g = pigment.gild(o, square(), gold=(0, 150, 200), light=(100, 220, 250))
    assert (g[10, 10] == 20).all() and g[45, 80, 2] > 150 and g[45, 80, 0] < 110
    assert g[30:60, 50:110].std() > 3, "cloudy, not flat"
    assert np.array_equal(pigment.gild(o, np.dstack([square()] * 3), gold=(0, 150, 200), light=(100, 220, 250)), g)
    a = np.full((H, W, 3), (40, 90, 160), np.uint8)
    u = pigment.uneven(a)
    assert u.dtype == np.uint8 and not np.array_equal(u, a) and np.abs(u.astype(int) - a).mean() < 8
    assert np.abs(pigment.uneven(a, strength=0.0).astype(int) - a).max() <= 1


# ---------------------------------------------------------------- night lights
def test_night_lights_drift_with_the_distance():
    a = night_lights.drifting(W, H, 0.0)
    assert a.shape == (H, W, 3) and a.dtype == np.float32
    assert np.array_equal(a, night_lights.drifting(W, H, 0.0)) and not np.array_equal(a, night_lights.drifting(W, H, 0.5))
    assert not np.array_equal(a, night_lights.drifting(W, H, 0.0, 2)), "another seed, other lights"
    empty = night_lights.drifting(W, H, 0.0, count=0)
    assert empty[0, 0, 0] < empty[-1, 0, 0] and np.abs(empty[:, 0] - empty[:, -1]).max() < 1e-3, "without lights, the gradient of the sky"
    assert a.mean() > empty.mean()
    red = night_lights.drifting(W, H, 0.0, lights=((0, 0, 255),), shares=(1.0,), sky=((0, 0, 0), (0, 0, 0)))
    assert red[..., 2].max() > 20 and red[..., 0].max() == 0
