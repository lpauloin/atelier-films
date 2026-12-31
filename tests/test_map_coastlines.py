"""The coastline reader (atelier/maps/coastlines.py), on a tiny shapefile written here: no data folder needed."""

import struct

import cv2
import numpy as np
import pytest

from atelier import paths
from atelier.maps import coastlines


def shapefile(path, records):
    """Write a minimal shapefile: `records` = [(shape type, [ring, …])], a ring being a list of (longitude, latitude)."""
    body = b""
    for number, (kind, rings) in enumerate(records, 1):
        points = [p for ring in rings for p in ring]
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        starts = np.cumsum([0] + [len(r) for r in rings])[:-1]
        content = struct.pack("<i4d2i", kind, min(xs), min(ys), max(xs), max(ys), len(rings), len(points))
        content += struct.pack(f"<{len(rings)}i", *starts) + b"".join(struct.pack("<2d", *p) for p in points)
        body += struct.pack(">2i", number, len(content) // 2) + content
    header = struct.pack(">i5i", 9994, 0, 0, 0, 0, 0) + struct.pack(">i", (100 + len(body)) // 2) + struct.pack("<2i", 1000, 5) + bytes(64)
    assert len(header) == 100
    open(path, "wb").write(header + body)


def square(lon, lat, side, n=5):
    """A closed square ring with n points per side."""
    t = np.linspace(0, side, n, endpoint=False)
    return (
        [(lon + v, lat) for v in t]
        + [(lon + side, lat + v) for v in t]
        + [(lon + side - v, lat + side) for v in t]
        + [(lon, lat + side - v) for v in t]
        + [(lon, lat)]
    )


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A data folder whose coastline is: an island with a lake, a far continent, and a line that is not a polygon."""
    (tmp_path / "coastlines").mkdir()
    island, lake = square(8.0, 41.0, 2.0), square(8.5, 41.5, 0.5)
    continent = square(100.0, -40.0, 60.0, 40)
    shapefile(tmp_path / "coastlines" / "ne_10m_land.shp", [(5, [island, lake]), (3, [[(0, 0), (1, 1)]]), (5, [continent])])
    monkeypatch.setattr(paths, "DATA", str(tmp_path))
    coastlines.land_polygons.cache_clear()
    coastlines.rings.cache_clear()
    yield tmp_path
    coastlines.land_polygons.cache_clear()
    coastlines.rings.cache_clear()


def test_reads_polygons_only(world):
    P = coastlines.read_polygons(str(world / "coastlines" / "ne_10m_land.shp"))
    assert len(P) == 2, "the line (type 3) is skipped"
    box, rings = P[0]
    assert box == (8.0, 41.0, 10.0, 43.0) and [len(r) for r in rings] == [21, 21], "an outline and its hole"
    assert rings[0].shape == (21, 2) and tuple(rings[0][0]) == (8.0, 41.0) and tuple(rings[1][0]) == (8.5, 41.5)
    assert P[1][0] == (100.0, -40.0, 160.0, 20.0) and len(P[1][1][0]) == 161


def test_land_is_read_once_and_only_when_asked(world):
    assert coastlines.land_polygons.cache_info().currsize == 0, "nothing is read at import"
    assert coastlines.land_polygons() is coastlines.land_polygons()
    assert coastlines.land_polygons.cache_info().misses == 1


def test_rings_of_a_zone(world):
    corsica = coastlines.rings(41.0, 43.2, 8.0, 10.0)
    assert [len(r) for r in corsica] == [21, 21], "the island and its lake, whole; the far continent is left out"
    assert coastlines.rings(41.0, 43.2, 8.0, 10.0) is corsica, "kept in memory"
    assert coastlines.rings(-80.0, -70.0, 0.0, 10.0) == []
    # a continent that only partly lies near the zone: kept whole when less than half of it is near, cut otherwise
    whole = coastlines.select((-45.0, -35.0, 95.0, 105.0), near=(-45.0, -30.0, 95.0, 110.0))
    assert [len(r) for r in whole] == [161]
    cut = coastlines.select((-45.0, 25.0, 95.0, 165.0), near=(-45.0, 25.0, 95.0, 150.0))
    assert len(cut) == 1 and 80 < len(cut[0]) < 161 and cut[0][:, 0].max() < 150.0
    assert len(coastlines.select((-45.0, 25.0, 95.0, 165.0), near=(-45.0, 25.0, 95.0, 150.0), crop=False)[0]) == 161, "crop=False keeps every ring whole"
    assert coastlines.select((-45.0, -35.0, 95.0, 105.0), near=(-41.0, -39.9, 99.0, 100.1)) == [], "fewer than 4 points near: not drawn"
    other = [((0.0, 0.0, 1.0, 1.0), [np.array(square(0.0, 0.0, 1.0))])]
    assert len(coastlines.select((0.0, 1.0, 0.0, 1.0), polygons=other)) == 1, "other polygons than the land of the world"


def test_missing_file_says_what_to_download(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "DATA", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="naturalearthdata.com") as e:
        coastlines.coastline_file()
    assert str(tmp_path) in str(e.value) and "ne_10m_land" in str(e.value)


def test_land_mask_distance_and_shoreline():
    W, H = 320, 180
    island = np.array([(100.0, 60.0), (220.0, 60.0), (220.0, 120.0), (100.0, 120.0)])
    far = island + (5000.0, 0.0)
    m = coastlines.land_mask([island, far], W, H)
    assert m.shape == (H, W) and m.dtype == np.uint8 and m[90, 160] == 255 and m[10, 10] == 0
    assert abs(int((m > 127).sum()) - 120 * 60) < 400, "the island, and nothing of the ring that is off screen"
    d = coastlines.coast_distance(m)
    assert d.shape == (H // 4, W // 4) and d[90 // 4, 160 // 4] == 0, "0 on land"
    assert d[90 // 4, 60 // 4] == pytest.approx(40 * 1080 / H, rel=0.15), "40 pixels west of the shore, counted in pixels of a 1080-line image"
    inland = coastlines.coast_distance(m, inland=True)
    assert inland[10 // 4, 10 // 4] == 0 and inland[90 // 4, 160 // 4] > 0
    line = coastlines.band(d, 240.0, 12.0)
    assert line.max() == pytest.approx(1.0, abs=0.2) and line[90 // 4, 160 // 4] == 0 and line[2, 2] == 0
    sea = np.full((H, W, 3), 200.0, np.float32)
    o = coastlines.shoreline(sea, m, (0, 0, 0), 1.0, 1.5)
    assert o[60, 160].max() < 100, "the shore is stroked"
    assert np.allclose(o[90, 160], 200) and np.allclose(o[10, 10], 200), "inland and out at sea, nothing changes"
    wide = coastlines.land_mask([far - (5000.0 - W, 0.0)], W, H, around=1, limit=3)
    assert wide.sum() == 0 and cv2.countNonZero(coastlines.land_mask([island], W, H, around=1, limit=3)) == cv2.countNonZero(m)
