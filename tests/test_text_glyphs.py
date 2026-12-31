"""Text rasterisers, captions, runes and strokes shared by the themes."""

import numpy as np
import pytest

from atelier import project  # noqa: F401
from atelier.core import engine
from atelier.text import captions, casing, glyphs, strokes

W, H = 320, 180
FONT = next(iter(engine.FONTS))  # any font the engine knows


def flat(v=60):
    return np.full((H, W, 3), v, np.uint8)


# ---------------------------------------------------------------- fonts and masks
def test_named_and_variable_fonts():
    assert glyphs.named_font(40, "din").size == 40 and glyphs.named_font(40.9).size == 40, "the size is truncated"
    with pytest.raises(KeyError):
        glyphs.named_font(40, "unknown")
    light, heavy = glyphs.variable_font(glyphs.CINZEL, 60, 400), glyphs.variable_font(glyphs.CINZEL, 60, 900)
    assert heavy.getlength("MONT") > light.getlength("MONT") and glyphs.variable_font(glyphs.CINZEL, 60, 900) is heavy
    assert glyphs.variable_font(glyphs.DIN, 30).getlength("A") > 0, "a font without axes is used as it is"


def test_tight_mask_is_cropped_sideways_and_cap_lines_find_the_capitals():
    m = glyphs.tight_mask("HIH", FONT, 40)
    cols = np.where(m.max(0) > 40)[0]
    assert cols.min() <= 6 and cols.max() >= m.shape[1] - 7, "a few pixels of margin on each side"
    assert m.shape[1] < glyphs.tight_mask("HIHIH", FONT, 40).shape[1]
    top, bottom = glyphs.cap_lines(FONT, 40, False, "H")
    low = glyphs.cap_lines(FONT, 40, True, "H")[1]
    assert 0 <= top < bottom <= m.shape[0] and low > bottom, "descenders go lower than capitals"
    assert glyphs.cap_lines(FONT, 40, False)[0] < top, "by default the accents of capitals count"
    assert glyphs.tight_mask("HIH", FONT, 40) is m


def test_tracked_mask_spreads_the_letters():
    close, wide = glyphs.tracked_mask("COL", 40, 0.0, glyphs.DIN), glyphs.tracked_mask("COL", 40, 0.5, glyphs.DIN)
    assert wide.shape[1] == close.shape[1] + 60 and wide.shape[0] == 60
    assert glyphs.tracked_mask("COL", 40, 0.0, glyphs.CINZEL, 800).sum() > glyphs.tracked_mask("COL", 40, 0.0, glyphs.CINZEL, 400).sum()


def test_cropped_text_and_its_outline():
    img, al = glyphs.cropped("Ab", FONT, 40, (10, 20, 200))
    assert img.shape[:2] == al.shape and (img == (10, 20, 200)).all() and al.max() == 255
    assert al[2:-2].max(1).min() > 0 and al[:, 2:-2].max(0).max() > 0, "cropped to the ink, 2 pixels of margin"
    out, al2 = glyphs.cropped("Ab", FONT, 40, (10, 20, 200), (255, 255, 255), 3)
    assert al2.shape[1] > al.shape[1] and al2.sum() > al.sum(), "the outline widens the letters"
    assert (out[al2 == 255].reshape(-1, 3) == (255, 255, 255)).all(1).any() and (out == (10, 20, 200)).all(2).any()


def test_stickers_have_a_hard_shadow():
    rgb, a = glyphs.sticker("TANA", 40, (255, 255, 255), (0, 0, 0))
    assert rgb.shape[:2] == a.shape and a.shape[0] == 60 + 40 and 0 <= a.min() and a.max() == 1.0
    assert ((a == 1) & (rgb.max(2) == 0)).any(), "the shadow is opaque black"
    plain, a0 = glyphs.sticker("TANA", 40, (255, 255, 255), None)
    assert a0.sum() < a.sum()
    assert glyphs.sticker("TANA", 40, (255, 255, 255), (0, 0, 0)) is not None and glyphs.sticker("TANA", 40, (255, 255, 255), (0, 0, 0))[0] is rgb
    small = glyphs.paint_sticker("A", 10, (255, 255, 255), (0, 0, 0))[1]
    assert glyphs.sticker("A", 10, (255, 255, 255), (0, 0, 0))[1].sum() > small.sum(), "the kept sticker moves its shadow by 2 pixels at least"
    lined = glyphs.paint_sticker("TANA", 40, (255, 255, 255), None, contour=(0, 0, 255))
    assert lined[1].sum() > a0.sum() and lined[0][..., 2].max() == 255


def test_dot_grid_draws_the_text_in_cells():
    g = glyphs.dot_grid("HI", 5, lambda size: glyphs.named_font(size, "din"))
    assert g.dtype == bool and g.shape[0] == round(5 * 34 / 20)
    rows = np.where(g.any(1))[0]
    assert 3 <= rows.max() - rows.min() + 1 <= 6, "capitals about h rows high"
    assert glyphs.dot_grid("HI", 5, lambda size: glyphs.named_font(size, "din"), 0.05).sum() > g.sum(), "a lower threshold inks more cells"


def test_spaced_text_anchors_halo_and_clipping():
    width = glyphs.spaced_width("COL", 30, FONT)
    assert glyphs.spaced_width("COL", 30, FONT, 0.5) == pytest.approx(width + 30) and glyphs.spaced_width("", 30, FONT) == pytest.approx(-0.0)
    lit = lambda o: np.where((o == 255).all(2).any(0))[0]  # noqa: E731
    left = lit(glyphs.spaced(flat(), "COL", 160, 90, 30, FONT, (255, 255, 255), "lm"))
    mid = lit(glyphs.spaced(flat(), "COL", 160, 90, 30, FONT, (255, 255, 255), "mm"))
    right = lit(glyphs.spaced(flat(), "COL", 160, 90, 30, FONT, (255, 255, 255), "rm"))
    assert left.min() >= 158 and right.max() <= 162 and abs((mid.min() + mid.max()) / 2 - 160) < 4
    halo = glyphs.spaced(flat(), "COL", 160, 90, 30, FONT, (0, 0, 0), halo=(255, 255, 255))
    assert halo.max() > 150 and halo.min() < 30, "light around dark letters"
    o = flat()
    assert glyphs.spaced(o, "COL", 5000, 90, 30, FONT) is o and (o == 60).all(), "out of the frame: nothing"
    assert glyphs.spaced(flat(), "COL", 310, 5, 30, FONT, (255, 255, 255)).shape == (H, W, 3), "clipped at the edges"
    faint = glyphs.spaced(flat(), "COL", 160, 90, 30, FONT, (255, 255, 255), alpha=0.3)
    assert 60 < faint.max() < 130


def test_ink_and_written_mask():
    m = glyphs.written_mask(W, H, "COL", 0.5, 0.5, 0.3, FONT)
    assert m.shape == (H, W) and m.dtype == np.float32 and m.max() == 1.0 and m.min() == 0.0
    cols = np.where(m.max(0) > 0.5)[0]
    assert abs((cols.min() + cols.max()) / 2 - W / 2) < 6, "centred on x"
    assert np.where(glyphs.written_mask(W, H, "COL", 0.5, 0.5, 0.3, FONT, centre=False).max(0) > 0.5)[0].min() >= W // 2 - 2
    o = flat(200)
    assert glyphs.ink(o, (m * 255).astype(np.uint8), (0, 0, 0), 1.0) is o and o.min() == 0 and o.max() == 200
    assert glyphs.ink(flat(200), np.full((H, W), 255, np.uint8), (0, 0, 0), 0.5).max() == 100


# ---------------------------------------------------------------- captions
def test_writer_carries_the_defaults_of_a_look(monkeypatch):
    calls = []
    monkeypatch.setattr(captions, "write_text", lambda o, *a, **k: calls.append((a, k)) or o)
    word = captions.writer("lum", 0.06, (1, 2, 3), 0.04, shadow=0.5)
    word("o", "txt", 0.1, 0.2, 0.05)
    assert calls[-1] == (("txt", 0.1, 0.2, 0.05, "lum"), dict(colour=(1, 2, 3), t=9.0, out=9.0, spacing=0.06, centre=False, step=0.04, shadow=0.5))
    word("o", "txt", 0.1, 0.2, 0.05, "ital", 1.0, 2.0, centre=True, shadow=0.9, colour=(9, 9, 9))
    assert calls[-1] == (("txt", 0.1, 0.2, 0.05, "ital"), dict(colour=(9, 9, 9), t=1.0, out=2.0, spacing=0.06, centre=True, step=0.04, shadow=0.9))
    captions.writer("big", 0.04, (0, 0, 0), 0.03, centred=False)("o", "txt", 0.1, 0.2, 0.05, centre=True)
    assert calls[-1][1]["centre"] is False and "shadow" not in calls[-1][1], "flush left whatever the call says; the engine's own shadow"


def test_drop_cap_enlarges_and_colours_the_first_letter():
    calls = []

    def write(o, s, x, y, T, name, t, remaining, colour=None):
        calls.append((s, x, T, t, colour))
        return o

    captions.drop_cap(write, flat(), "Once", 0.1, 0.5, 0.06, 2.0, 3.0, FONT, 2.0, (0, 0, 200))
    (first, x0, T0, t0, c0), (rest, x1, T1, t1, c1) = calls
    assert (first, rest) == ("O", "nce") and T0 == 0.12 and T1 == 0.06 and c0 == (0, 0, 200) and c1 is None
    assert t1 == pytest.approx(1.88) and x1 == pytest.approx(0.1 + engine.text_width("O", FONT, 0.12) * H / W + 0.004)


def test_spoken_lines_stack_and_follow_each_other(monkeypatch):
    calls = []
    monkeypatch.setattr(captions, "write_text", lambda o, s, x, y, T, name, **k: calls.append((s, y, k["t"], k["out"])) or o)
    captions.spoken("o", ["one", "two"], 3.0, 2.0)
    assert calls == [("one", pytest.approx(0.915 - 0.074 * 1.2), pytest.approx(2.4), 1.85), ("two", 0.915, pytest.approx(1.3), 1.85)]
    calls.clear()
    captions.spoken("o", ["one", "two"], 3.0, 2.0, top=0.2, T=0.1)
    assert [c[1] for c in calls] == [0.2, pytest.approx(0.32)], "from the top, the first line stays"


def test_corner_name_and_two_languages(monkeypatch):
    calls = []
    monkeypatch.setattr(captions, "write_text", lambda o, s, *a, **k: calls.append((s, a, k)) or o)
    captions.corner_name("o", "le camp", 1.0, 2.0)
    assert calls[-1][0] == "LE CAMP" and calls[-1][2]["t"] == 0.6 and calls[-1][2]["out"] == 1.9 and calls[-1][2]["centre"] is False
    calls.clear()
    captions.two_languages("o", "ilıca", "the spring", 1.0, 2.0, upper=casing.turkish_upper)
    assert [c[0] for c in calls] == ["İLICA", "the spring"] and calls[1][1][1] > calls[0][1][1], "the translation below"
    calls.clear()
    captions.two_languages("o", "", "alone", 1.0, 2.0)
    assert [c[0] for c in calls] == ["alone"]


def test_captions_really_write(film):
    o = captions.spoken(flat(), ["hello"], 5.0, 5.0)
    assert (o > 200).all(2).any() and o.shape == (H, W, 3)


def test_runes():
    assert casing.runes("Été à") == "ᛖᛏᛖ ᛫ ᚨ" and casing.runes("a-1") == "ᚨ", "accents dropped, a dot between words, the rest left out"


# ---------------------------------------------------------------- strokes
def bar():
    m = np.zeros((40, 80), np.uint8)
    m[15:24, 10:70] = 1  # a thick horizontal bar
    m[5:35, 36:44] = 1  # crossed by a vertical one
    return m


def test_thin_leaves_lines_one_pixel_wide():
    sk = strokes.thin(bar())
    assert sk.dtype == np.uint8 and sk.shape == (40, 80) and set(np.unique(sk)) == {0, 1}
    assert 60 < sk.sum() < 110 and (sk <= bar()).all(), "a cross of thin lines inside the bars"
    assert sk[:, 20].sum() == 1 and sk[10, :].sum() == 1
    clean = strokes.thin(bar(), staircase=True)
    assert clean.sum() <= sk.sum() and (clean <= sk).all()
    assert strokes.thin(np.zeros((5, 5))).sum() == 0


def test_hand_order_starts_on_the_left_and_visits_everything():
    sk = strokes.thin(bar())
    path = strokes.hand_order(sk)
    assert len(path) == sk.sum() == len(set(path))
    assert path[0][1] == min(p[1] for p in path), "from the left end"
    steps = [max(abs(a[0] - b[0]), abs(a[1] - b[1])) for a, b in zip(path, path[1:])]
    assert sum(s > 1 for s in steps) <= 3, "the pen is lifted only to pick up another stroke"


def test_font_strokes_follow_the_letters():
    S = strokes.font_strokes("L.", glyphs.DIN, h=120, width=4.0)
    assert len(S) == 2 and all(s.shape[1] == 3 for s in S), "the letter, then its dot as a bead"
    xs = np.concatenate([s[:, 0] for s in S])
    assert -2.3 < xs.min() < xs.max() < 2.3 and S[0][:, 0].min() < S[1][:, 0].min(), "sorted from left to right, within the width asked"
    assert (S[0][:, 2] > 0).all() and len(S[1]) == 3
