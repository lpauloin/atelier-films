"""Fixes found while the map classes moved out of the themes: what a cache key must hold, what every view must offer."""

import numpy as np

from atelier import project  # noqa: F401
from atelier.maps import engraved_map, friends_map, painted_map, pictograms

W, H = 160, 90
MEMO = {}


class Route(painted_map.PaintedRoute):
    """two stages painted side by side, kept in one memo shared by every instance, as the themes do"""

    trip = dict(places={"a": ((0.3, 0.5),), "b": ((0.9, 0.5),), "c": ((1.5, 0.5),)}, route=[["a", "b"], ["b", "c"]], links={})

    def painting(s, S):
        Wm = S * 16 // 9
        back = np.full((S, Wm, 3), 220, np.uint8)
        full = back.copy()
        stage = np.zeros((S, Wm), np.uint8)
        full[: S // 4, : Wm // 2], stage[: S // 4, : Wm // 2] = (200, 0, 0), 1
        full[: S // 4, Wm // 2 :], stage[: S // 4, Wm // 2 :] = (0, 200, 0), 2
        return back, full, stage, None

    def dashes(s, m, P, ep, step):
        pictograms.dashed_route(m, P, (255, 255, 255), ep, step)

    def remember(s, key, make, size):
        if key not in MEMO:
            MEMO[key] = make()
        return MEMO[key]


def test_two_routes_of_the_same_day_keep_their_own_paleness():
    """the base of a route holds the past stages at `pale`: it was kept under a key without it, and the second route got the first one's"""
    MEMO.clear()
    pale = Route(2, pale=0.42).image(0.0, 10.0, W, H)[10, 10].astype(int)
    full = Route(2, pale=1.0).image(0.0, 10.0, W, H)[10, 10].astype(int)
    assert abs(pale - [212, 128, 128]).max() <= 3 and abs(full - [200, 0, 0]).max() <= 3
    assert len(MEMO) == 2
    Route(2, pale=0.42).image(1.0, 10.0, W, H)
    assert len(MEMO) == 2, "the same route is still computed once"


def test_every_map_view_can_be_prepared():
    """`montage.prepare` calls base(W, H) on every view"""
    for cls in (painted_map.PaintedMap, painted_map.PaintedRoute, engraved_map.EngravedMap, friends_map.FriendsMap):
        assert cls.base(object.__new__(cls), W, H) is None
