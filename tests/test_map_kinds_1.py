"""Three map kinds that came out of the themes: the cut-out map, the embroidered map (and its stitches), the board-game map.

Their exact rendering is guarded by the trial montages (tests/test_references.py); here, what each piece promises.
The coastline is a square island given to the maps in place of the Natural Earth file: no data folder needed.
"""

import json

import cv2
import numpy as np
import pytest

from atelier import project  # noqa: F401
from atelier.maps import board_game_map, coastlines, cutout_map, embroidered_map
from atelier.textures import embroidery
from atelier.maps.projection import Equirectangular

W, H = 320, 180


@pytest.fixture
def island(monkeypatch):
    """a square island around (10.5, 106.5), as the only coast of the world"""
    ring = np.array([(106.0, 10.0), (107.0, 10.0), (107.0, 11.0), (106.0, 11.0), (106.0, 10.0)])
    monkeypatch.setattr(coastlines, "rings", lambda *zone: [ring])
    return ring


def near(image, colour, gap=30):
    """the pixels of the image close to this colour, as (y, x) rows"""
    return np.argwhere(np.abs(image.astype(int) - np.array(colour)).max(axis=2) < gap)


# ---------------------------------------------------------------- cut-out map
def test_sample_journey_is_a_loop():
    j = cutout_map.journey()
    assert j["route"][0] == j["route"][-1] == "TANA" and set(j["route"]) == set(j["places"])
    assert j["places"]["ITASY"] == (747, 1109) and j["centre"] == (640, 1150) and j["height"] == 2160


def test_plate_grows_stays_inside_and_is_written_last():
    blank = lambda: np.full((H, W, 3), 90, np.uint8)  # noqa: E731
    assert (cutout_map.plate(blank(), "TSINGY", 100, 100, 12, (200, 30, 30), e=0.01) == 90).all(), "too small to be drawn"
    half, whole = cutout_map.plate(blank(), "TSINGY", 100, 100, 24, (200, 30, 30), e=0.5), cutout_map.plate(blank(), "TSINGY", 100, 100, 24, (200, 30, 30))
    blue = lambda o: near(o, (200, 30, 30))  # noqa: E731
    assert 0 < len(blue(half)) < len(blue(whole)) and blue(whole)[:, 0].max() < 100, "above its point"
    green = cutout_map.plate(blank(), "TSINGY", 100, 100, 24, (200, 30, 30), ink=(0, 255, 0))
    assert len(near(green, (0, 255, 0))) > 20 and len(near(whole, (0, 255, 0))) == 0, "the name, in its ink"
    assert len(near(cutout_map.plate(blank(), "TSINGY", 100, 100, 24, (200, 30, 30), e=0.5, ink=(0, 255, 0)), (0, 255, 0))) == 0, (
        "written once the plate is whole"
    )
    corner = cutout_map.plate(blank(), "MORONDAVA", W - 2, 3, 12, (200, 30, 30))
    assert blue(corner)[:, 1].max() <= 0.97 * W + 1 and blue(corner)[:, 0].min() >= int(0.04 * H)


def test_leg_dashes_stop_where_the_leg_has_got_to():
    o = np.zeros((60, 400, 3), np.uint8)
    cutout_map.leg_dashes(o, (10, 30), (390, 30), 0.5, 6, (255, 255, 255))
    lit = np.argwhere(o[30, :, 0] > 250)[:, 0]
    assert lit.min() <= 11 and 190 < lit.max() <= 206, "half of the leg"
    assert 5 < (np.diff(lit) > 1).sum() < 12, "dashes, not a line"


class Trip(cutout_map.CutoutRoute):
    journey = dict(
        island="land.png", height=H, centre=(50, 50), vehicle="cart", places={"A": (20, 50), "B": (50, 50), "C": (80, 50)}, route=["A", "B", "C", "A"]
    )
    drawn = []

    def vehicle(s, name):
        s.drawn.append(name)
        return np.full((8, 8, 3), 255, np.float32), np.ones((8, 8), np.float32)


@pytest.fixture
def land(film):
    a = np.zeros((100, 100, 4), np.uint8)
    cv2.circle(a, (50, 50), 45, (60, 160, 90, 255), -1)
    cv2.imwrite(f"{film}/land.png", a)
    return f"{film}/land.png"


def test_island_is_cut_paper_on_a_plain_sea(land):
    o = cutout_map.island(land, W, H, 1.0, 50, 50, (170, 170, 30))
    assert tuple(o[H // 2, W // 2]) == (60, 160, 90) and tuple(o[2, 2]) == (170, 170, 30)
    shadow = o[H // 2 + 46, W // 2 + 2]
    assert shadow[0] < 170 and tuple(o[H // 2 - 47, W // 2]) == (170, 170, 30), "a shadow below the land, none above"
    assert cutout_map.island(land, W, H, 2.0, 50, 50, (170, 170, 30))[H // 2, W // 2 + 70, 1] == 160, "twice as large"


def test_cutout_route_draws_the_leg_of_the_day(land):
    v = Trip("C", zoom=1.0)
    assert v.i == 2 and Trip("A").i == 3, "a stop met twice: its last visit"
    assert v.colour == Trip.sea and v.veh == "cart" and v.base(W, H) is None
    start, end = v.image(0.0, 6.0, W, H), v.image(6.0, 6.0, W, H)
    assert start.shape == (H, W, 3) and Trip.drawn[-1] == "cart"
    line = lambda o: near(o[H // 2 - 3 : H // 2 + 4], Trip.line, 25)[:, 1]  # noqa: E731
    xa, xb, xc = (int(W / 2 + (x - 50)) for x in (20, 50, 80))
    assert ((line(start) > xa) & (line(start) < xb)).any(), "the leg travelled before is there from the start"
    assert ((line(end) > xb + 8) & (line(end) < xc - 8)).sum() > ((line(start) > xb + 8) & (line(start) < xc - 8)).sum(), "today's leg gets drawn"
    assert len(near(end, Trip.reached, 20)) > len(near(start, Trip.reached, 20)), "the stop reached lights up"
    assert len(near(end, Trip.plate_reached, 20)) > 30 and len(near(start, Trip.plate_reached, 20)) == 0, "and its name pops up"
    assert len(near(start, Trip.plate_left, 20)) > 30 and len(near(end, Trip.plate_left, 20)) == 0, "the name of the stop left goes away"


# ---------------------------------------------------------------- stitches
def test_line_width_keeps_its_proportion():
    assert [embroidery.line_width(t, 1) for t in (1, 2, 5)] == [1, 2, 5] and embroidery.line_width(3, 0.5) == 3
    assert embroidery.line_width(2, 3.0) > embroidery.line_width(2, 1.5) >= 2


def test_layer_keeps_colour_order_and_shadow_of_each_stitch():
    B = embroidery.Layer(80, 60)
    thin = 4.0 * 60 / 720  # thicknesses are those of a 720-line frame
    B.stitch(10, 30, 70, 30, (10, 200, 90), thin, order=0.2)
    B.stitch(40, 5, 40, 55, (200, 20, 90), thin, order=0.7)
    L = B.done()
    assert {k: v.shape for k, v in L.items()} == dict(c=(60, 80, 3), a=(60, 80), o=(60, 80), om=(60, 80))
    assert L["a"][30, 20] > 200 and L["a"][10, 10] == 0 and L["o"][30, 20] == pytest.approx(0.2) and L["o"][10, 40] == pytest.approx(0.7)
    assert L["o"][2, 2] == 9, "nothing sewn there"
    cloth = lambda: np.full((60, 80, 3), 240, np.float32)  # noqa: E731
    first, both = embroidery.lay(cloth(), L, 0.5), embroidery.lay(cloth(), L, 1.0)
    assert first[30, 20, 1] < 235 and first[10, 40, 0] > 200 and both[10, 40, 2] < 150, "the second stitch comes later"


def test_satin_word_is_sewn_from_left_to_right():
    p = embroidery.satin_word("Soie", 24, (40, 30, 190), "bask")
    assert p.ndim == 3 and p.shape[2] == 4 and p[..., 3].max() > 200 and p[..., 2].max() > p[..., 0].max(), "premultiplied BGRA, in the thread's colour"
    outlined = embroidery.satin_word("Soie", 24, (40, 30, 190), "bask", outline=(255, 255, 255))
    assert outlined[..., 3].sum() > p[..., 3].sum()
    cloth = lambda: np.full((80, 160, 3), 230, np.float32)  # noqa: E731
    none, half, whole = (embroidery.put_word(cloth(), p, 80, 40, e) for e in (0.0, 0.5, 1.0))
    changed = lambda o: np.argwhere(np.abs(o - 230).max(2) > 20)[:, 1]  # noqa: E731
    assert len(changed(none)) == 0 and changed(half).max() < changed(whole).max() and changed(half).min() == changed(whole).min()
    assert embroidery.put_word(cloth(), p, -500, 40).min() == 230, "outside the frame: nothing"


def test_needle_and_sparkle_are_drawn_on_the_frame():
    o = embroidery.needle(np.full((H, W, 3), 90, np.uint8), W / 2, H / 2, 0.0, 60, 8.0, 0.4)
    steel = np.argwhere(o.min(2) > 150)
    assert len(steel) and steel[:, 1].max() <= W / 2 + 2 and steel[:, 1].min() < W / 2 - 40, "the needle lies behind its tip"
    assert (o.max(2) < 80).any(), "its shadow"
    lit = embroidery.sparkle(np.full((H, W, 3), 90, np.uint8), 100, 60, 12, 1.0)
    assert (
        lit[60, 100].min() > 240
        and lit[60, 106].min() > lit[66, 106].min()
        and (embroidery.sparkle(np.full((9, 9, 3), 90, np.uint8), 4, 4, 1, 1.0) == 90).all()
    )


# ---------------------------------------------------------------- embroidered map
class Hoop(embroidered_map.Drawing):
    """a drawing whose cloth is plain and whose motifs are already cut out"""

    def picture(s, name, star=None):
        return np.full((90, 160, 3), (200, 215, 225), np.uint8) if name == "silk" else np.full((90, 90, 3), 255, np.uint8)

    def cut_out(s, a, holes=0.030):
        return a.astype(np.float32) / 255, np.ones(a.shape[:2], np.float32)


def stops():
    return [dict(vi="Nam", pos=(10.3, 106.3), magnifier=True, both=True), dict(vi="Bắc", pos=(10.8, 106.8), magnifier=True), dict(vi="Đông", pos=(10.5, 108.0))]


def test_sample_frame_and_drawing_defaults():
    f = embroidered_map.frame()
    assert f["centre"] == (10.8, 107.05) and f["xy"] == (880, 356) and f["scale"] == 112.0 and f["coast_zone"] == (5, 16, 100, 112)
    C = embroidered_map.Drawing(stops(), [0, 1, 2], flights=[(1, 2)])
    assert (C.bordered_cloth, C.mo, C.c, C.xy, C.scale, C.ou, C.et) == ("silk", "motifs", (10.8, 107.05), (880, 356), 112.0, 105.0, (0.884, 0.884, 0.03, -0.1))
    assert C.flights == {(1, 2)} and C.layout == (), "the sample layout leaves the cache key as it was"
    own = embroidered_map.Drawing(stops(), [0, 1], centre=(1.0, 2.0), west=None, star=None, sample=dict(f, frame=(0, 0, 1280, 720)))
    assert own.c == (1.0, 2.0) and own.ou is None and own.et is None and own.rect == (0, 0, 1280, 720) and own.layout
    with pytest.raises(NotImplementedError):
        C.picture("motifs", C.et)


def test_drawing_projects_like_the_shared_projection():
    C = embroidered_map.Drawing(stops(), [0, 1, 2], magnifier=(10.5, 106.5, 300.0, 300, 400, 150))
    x, y = C.proj(11.3, 108.2)
    assert (x, y) == pytest.approx(tuple(C.projection()(11.3, 108.2)[0]), abs=1e-9)
    la, lo = C.projection().inverse(x, y)
    assert (la, lo) == pytest.approx((11.3, 108.2))
    assert C.proj_inset(10.5, 106.5) == (300, 400) and C.magnifier().inverse(300, 400) == pytest.approx((10.5, 106.5))
    assert isinstance(C.magnifier(), Equirectangular)


def test_bent_leg_joins_its_ends_and_sags_on_one_side():
    P = embroidered_map.bent_leg((0, 0), (100, 0), 1.0, 0.1)
    assert P.shape == (160, 2) and tuple(P[0]) == (0, 0) and tuple(P[-1]) == (100, 0) and P[80, 1] == pytest.approx(5, abs=0.1)
    assert embroidered_map.bent_leg((0, 0), (100, 0), -1.0, 0.1)[80, 1] == pytest.approx(-5, abs=0.1)


def test_backstitch_sews_whole_stitches_and_gives_its_head():
    P = np.stack([np.linspace(20, 300, 50), np.full(50, 90.0)], 1)
    cloth = lambda: np.full((H, W, 3), 230, np.float32)  # noqa: E731
    o = cloth()
    x, y, angle, phase = embroidered_map.backstitch(o, P, 0.5, 1.0, False, False, False)
    assert x == pytest.approx(160, abs=1) and y == pytest.approx(90) and angle == pytest.approx(0) and phase == pytest.approx(12, abs=0.6)
    red = lambda o: near(o, embroidered_map.THREAD, 40)[:, 1]  # noqa: E731
    assert 150 < red(o).max() < 165, "sewn up to the head"
    done = cloth()
    assert embroidered_map.backstitch(done, P, 1.0, 1.0, False, False, False) is None and red(done).max() > 285
    gold = cloth()
    embroidered_map.backstitch(gold, P, 1.0, 1.0, True, False, False)
    yellow = np.unique(near(gold, embroidered_map.GOLD_THREAD, 40)[:, 1])
    assert len(red(gold)) == 0 and (np.diff(yellow) > 1).sum() >= 10, "a flight is sewn in gold, with looser stitches"
    blue = cloth()
    embroidered_map.backstitch(blue, P, 1.0, 1.0, False, False, True, thread=(200, 60, 20))
    embroidered_map.knot(blue, 160, 40, 6, thread=(200, 60, 20))
    assert len(near(blue, (200, 60, 20), 40)[:, 0]) and near(blue, (200, 60, 20), 40)[:, 0].min() < 46


def test_embroidered_map_fills_the_land_and_sews_the_route(island):
    C = Hoop(stops(), [0, 1, 2], flights={(1, 2)}, magnifier=(10.5, 106.5, 300.0, 318, 432, 174), centre=(10.5, 107.0), scale=200.0, west=None, star=None)
    W, H = 480, 270  # under 270 lines the knots of the stops have no radius left
    Z = embroidered_map.cloth(C, W, H)
    assert embroidered_map.cloth(C, W, H) is Z and Z["s"].shape == (H, W, 3) and Z["ga"].shape == (H, W) and Z["tb"].shape == (H, W, 4)
    k = H / 720
    inside, at_sea = (np.int32(np.array(C.proj(la, lo)) * k) for la, lo in ((10.5, 106.5), (10.5, 108.6)))
    patch = lambda a, p: a[p[1] - 4 : p[1] + 5, p[0] - 4 : p[0] + 5]  # noqa: E731
    assert patch(Z["ga"], inside).mean() > 150 > patch(Z["ga"], at_sea).mean(), "stitches fill the island, waves are sparse"
    assert Z["tb"][int(432 * k), int(318 * k), 3] == pytest.approx(1) and Z["tb"][5, W - 5, 3] == 0, "the hoop"
    v = embroidered_map.EmbroideredMap(C, 0, 2, sew=True, titles=[("Miền Nam", "le sud")] * 2)
    assert v.form == "Map" and len(v.legs(W, H)) == 2 and v.legs(W, H)[1][2] is True and v.legs(W, H)[1][1] is None
    bare, start, end = v.image(0.0, 8.0, W, H), v.image(2.5, 8.0, W, H), v.image(8.0, 8.0, W, H)
    assert end.shape == (H, W, 3) and end.dtype == np.uint8
    green = lambda o: len(near(patch(o, inside), (128, 176, 150), 45))  # noqa: E731
    assert green(bare) < green(end), "the land is embroidered at the start"
    thread = lambda o: len(near(o, embroidered_map.THREAD, 45))  # noqa: E731
    assert thread(bare) < thread(start) < thread(end), "the red thread advances"
    assert len(near(end, embroidered_map.GOLD_THREAD, 40)) > len(near(start, embroidered_map.GOLD_THREAD, 40)), "then the flight, in gold"
    later = embroidered_map.EmbroideredMap(C, 1, 2)
    assert thread(later.image(0.0, 8.0, W, H)) > thread(bare), "the legs before the first one asked for are already sewn"


# ---------------------------------------------------------------- board-game map
class Paint(board_game_map.Look):
    def put(s, o, img, al, cx, cy, h, ang=0.0, alpha=1.0):
        k = h / img.shape[0]
        w, h = max(1, int(img.shape[1] * k)), max(1, int(h))
        x, y = int(cx - w / 2), int(cy - h / 2)
        if 0 <= x and 0 <= y and x + w <= o.shape[1] and y + h <= o.shape[0]:
            a = cv2.resize(al, (w, h))[..., None] / 255.0
            o[y : y + h, x : x + w] = (o[y : y + h, x : x + w] * (1 - a) + cv2.resize(img, (w, h)) * a).astype(np.uint8)
        return o


TRIP = [("Nam", (10.3, 106.3), []), ("Bắc", (10.8, 106.8), [(10.4, 106.7)]), ("Đông", (10.5, 108.0), [])]


def test_board_projection_is_the_shared_one():
    P = board_game_map.projection(10.5, 107.0, 200, 400, 250)
    assert P(10.5, 107.0) == (200.0, 125.0) and P(11.0, 107.0) == (200.0, 25.0) and P(10.5, 108.0)[0] > 390
    assert all(type(v) is float for v in P(10.2, 106.1))


def test_track_puts_every_stop_on_a_square():
    P = board_game_map.projection(10.5, 107.0, 200, 400, 250)
    T = board_game_map.track(TRIP, 21, P)
    assert T["centres"].shape == (21, 2) and len(T["angles"]) == 21 and T["stations"] == {0: 0, 1: T["stations"][1], 2: 20}
    for rank, (_, pos, _) in enumerate(TRIP):
        assert tuple(T["centres"][T["stations"][rank]]) == pytest.approx(P(*pos), abs=1e-6)
    steps = np.hypot(*np.diff(T["centres"][T["stations"][1] :], axis=0).T)
    assert steps.max() - steps.min() < 0.15 * steps.mean(), "equal spacing along a leg"
    assert len(T["curve"]) == 2 and T["curve"][0].shape == (2 * 160 + 1, 2), "a smooth curve through the waypoint"


def test_look_must_say_how_drawings_are_made():
    look = board_game_map.Look()
    assert look.squares == [look.red, look.yellow, look.turquoise, look.cream, look.orange] and look.dark_squares == (look.red, look.turquoise)
    flat = np.zeros((4, 4, 3), np.uint8)
    assert look.paint(flat, None, 88, 1, 0.06) is flat
    with pytest.raises(NotImplementedError):
        look.put(flat, flat, flat[..., 0], 2, 2, 2)
    with pytest.raises(NotImplementedError):
        look.drawings("drawings")
    assert board_game_map.sample_layout()["uplands"] == {"from": 10.6, "over": 1.4}


def test_board_is_painted_then_played(island, tmp_path):
    out = f"{tmp_path}/board"
    stations = {0: ("Nam", "", None, (0, -30), 14), 1: ("", "", None, (0, 0), 14), 2: ("Đông", "", None, (0, 30), 14)}
    T = board_game_map.paint_board(out, TRIP, stations, (10.5, 107.0), 200, 400, 250, squares=21, width=18, look=Paint())
    vivid, pale, rank = (cv2.imread(out + s, cv2.IMREAD_UNCHANGED) for s in ("_vivid.png", "_pale.png", "_rank.png"))
    assert vivid.shape == (250, 400, 3) and rank.dtype == np.uint16
    J = json.load(open(out + ".json"))
    assert (J["W"], J["H"], len(J["centres"]), J["stations"]) == (400, 250, 21, {"0": 0, "1": T["stations"][1], "2": 20})
    look = Paint()
    land, sea = vivid[int(125 - 0.3 * 200), int(200 - 0.9 * 200 * np.cos(np.radians(10.5)))], vivid[240, 390]
    assert np.abs(land.astype(int) - look.lowland).max() < 40 and np.abs(sea.astype(int) - look.sea[2]).max() < 60, "the island and the open sea"
    seen = set(np.unique(rank) // 900)
    assert {1, 21} <= seen and len(seen - {0}) >= 15, "each square has its rank (the narrowest may be lost)"
    x, y = (int(v) for v in T["centres"][0])
    assert tuple(vivid[y, x]) == look.cream and tuple(vivid[y, x + 16]) == look.red and tuple(pale[y, x + 16]) == look.pale_ring, "the medallion of a stop"
    assert np.abs(vivid.astype(int) - pale).sum() > 0

    goal = next(q for q in range(4, 9) if q not in T["stations"].values())
    n = board_game_map.play(f"{tmp_path}/game", out, [(1, goal, 2, 0.5)], 8, 0.5, die=(0.5, 3, (100.0, 80.0)), pawns=2)
    G = json.load(open(f"{tmp_path}/game.json"))
    assert n == G["n"] == len(G["pawns"]) == len(G["die"]) == len(G["rank"]) == int(np.ceil((8 * 0.5 + 0.9) * 30))
    assert G["pawns"][0][0][:2] == pytest.approx(np.array(J["centres"][0]) + (-34, 22)), "at a stop the pawns stand side by side"
    assert G["pawns"][-1][0][:2] == pytest.approx(J["centres"][goal]) and G["pawns"][-1][1][:2] == pytest.approx(J["centres"][goal]), "both reach the square"
    assert max(p[0][2] for p in G["pawns"]) > 0.3 and G["pawns"][-1][0][2] == 0, "it jumps, then rests"
    assert G["rank"][0] == 1 and G["rank"][-1] == goal + 1 and G["die"][0] is None
    w, qx, qy, qz = G["die"][-1][3:]
    up = np.array(board_game_map.FACE_UP[3], float)
    q, v = np.array([qx, qy, qz]), up
    turned = v + 2 * np.cross(q, np.cross(q, v) + w * v)
    assert turned == pytest.approx((0, 0, 1), abs=1e-6), "the value thrown ends up on top"


def test_board_frames_are_played_at_thirty_frames_a_second(tmp_path):
    for i in range(5):
        cv2.imwrite(f"{tmp_path}/{i:04d}.jpg", np.full((36, 64, 3), i * 40, np.uint8))
    v = board_game_map.BoardFrames(str(tmp_path))
    level = lambda o: round(float(o.mean()) / 40)  # noqa: E731
    assert [level(v.image(t, 4.0, 64, 36)) for t in (0.0, 1 / 30, 0.1, 9.0)] == [0, 1, 3, 4]
    assert v.image(0.0, 4.0, 128, 72).shape == (72, 128, 3) and v.base(64, 36) is None
    q = board_game_map.quaternion((0, 0, 2), np.pi)
    assert q == pytest.approx((0, 0, 0, 1)) and board_game_map.quaternion_product(q, q) == pytest.approx((-1, 0, 0, 0))
