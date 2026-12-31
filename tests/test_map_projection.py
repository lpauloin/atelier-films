"""The projections shared by every map (atelier/maps/projection.py): known values, round trips, and the names terrain/region.py gives them."""

import math

import numpy as np
import pytest

from atelier.maps import projection
from atelier.maps.projection import AzimuthalEquidistant, Equirectangular, RasterFrame, UTMFrame, View


def test_equirectangular_puts_its_centre_where_asked():
    T = Equirectangular(45.0, 5.0, 100.0, 960.0, 540.0)
    assert np.allclose(T([45.0], [5.0]), [[960.0, 540.0]])
    north, east = T([46.0], [5.0])[0], T([45.0], [6.0])[0]
    assert north[1] == pytest.approx(440.0) and north[0] == pytest.approx(960.0), "one degree north: `scale` pixels up"
    assert east[0] - 960.0 == pytest.approx(100.0 * math.cos(math.radians(45.0))), "longitudes are squeezed by the cosine of the latitude"
    assert Equirectangular(45.0, 5.0, 100.0, 0.0, 0.0, squeeze=0.5)([45.0], [7.0])[0][0] == pytest.approx(100.0)
    assert T([44.0, 45.0, 46.0], [4.0, 5.0, 6.0]).shape == (3, 2)


def test_equirectangular_round_trip():
    g = np.random.default_rng(1)
    T = Equirectangular(-12.3, 130.4, 37.5, 800.0, 300.0)
    la, lo = g.uniform(-60, 60, 200), g.uniform(100, 160, 200)
    p = T(la, lo)
    back = T.inverse(p[:, 0], p[:, 1])
    assert np.allclose(back[0], la, atol=1e-9) and np.allclose(back[1], lo, atol=1e-9)
    lat, lon = T.inverse(800.0, 300.0)
    assert float(lat) == pytest.approx(-12.3) and float(lon) == pytest.approx(130.4)


def test_fit_shows_every_point_inside_the_margin():
    la, lo = [45.76, 43.30, 43.70, 41.93], [4.84, 5.37, 7.27, 8.74]
    for W, H, margin in ((480, 270, 0.22), (1920, 1080, 0.1), (600, 900, 0.0)):
        T = Equirectangular.fit(la, lo, W, H, margin)
        p = T(la, lo)
        assert p[:, 0].min() >= W * margin - 1e-6 and p[:, 0].max() <= W * (1 - margin) + 1e-6
        assert p[:, 1].min() >= H * margin - 1e-6 and p[:, 1].max() <= H * (1 - margin) + 1e-6
        touches = min(p[:, 0].min() - W * margin, p[:, 1].min() - H * margin)
        assert touches == pytest.approx(0, abs=1e-6), "the trip fills the image in one direction"
        assert np.allclose(p.min(0) + p.max(0), [W, H]), "and is centred"
    assert T.squeeze == pytest.approx(math.cos(math.radians(np.mean(la))))
    single = Equirectangular.fit([10.0], [20.0], 400, 300)  # a single place: no division by zero
    assert np.allclose(single([10.0], [20.0]), [[200.0, 150.0]])


def test_azimuthal_distances_from_the_centre_are_true():
    T = AzimuthalEquidistant(70.0, 15.0)
    x, y = T(np.array([70.0, 71.0, 70.0, 90.0]), np.array([15.0, 15.0, 16.0, 0.0]))
    assert abs(x[0]) < 1e-6 and abs(y[0]) < 1e-6, "the centre is the origin"
    assert abs(x[1]) < 1e-6 and y[1] == pytest.approx(-projection.EARTH_RADIUS * math.radians(1.0)), "one degree north: 111 km up (y grows southwards)"
    assert x[2] > 0 and x[2] == pytest.approx(projection.EARTH_RADIUS * math.radians(1.0) * math.cos(math.radians(70.0)), rel=1e-3)
    assert math.hypot(x[3], y[3]) == pytest.approx(projection.EARTH_RADIUS * math.radians(20.0)), "the pole is 20 degrees away"


def test_azimuthal_round_trip():
    g = np.random.default_rng(2)
    T = AzimuthalEquidistant(62.0, -12.0)
    la, lo = g.uniform(35, 88, 300), g.uniform(-60, 50, 300)
    back = T.inverse(*T(la, lo))
    assert np.allclose(back[0], la, atol=1e-7) and np.allclose(back[1], lo, atol=1e-7)
    lat, lon = T.inverse(0.0, 0.0)
    assert float(lat) == 62.0 and float(lon) == -12.0


def test_utm_known_points():
    e, n = projection.utm(0.0, 3.0, 3.0)  # on the equator and the central meridian
    assert (e, n) == (500000.0, 0.0)
    e, n = projection.utm(27.7045, 85.3075, 87.0)  # Kathmandu's Durbar square in UTM zone 45, from a published conversion
    assert abs(e - 333130) < 60 and abs(n - 3065620) < 60
    assert [projection.zone_meridian(lo) for lo in (83.9, -85.5, 2.3, -0.1)] == [81.0, -87.0, 3.0, -3.0]
    e, n = projection.utm(np.array([10.0, 20.0]), np.array([3.0, 4.0]), 3.0)
    assert e.shape == (2,) and e[0] == 500000.0 and e[1] > 500000.0 and n[1] > n[0]


def test_utm_frame_round_trip():
    F = UTMFrame((11.538, -85.622))
    assert F.meridian == -87.0 and F.metres_per_degree == (110800.0, round(111320.0 * math.cos(math.radians(11.538))))
    assert np.allclose(F.xy(*F.origin), (0, 0), atol=1e-6) and F.O == projection.utm(11.538, -85.622, -87.0)
    g = np.random.default_rng(3)
    x, y = g.uniform(-40000, 40000, 500), g.uniform(-40000, 40000, 500)
    a, b = F.xy(*F.geo(x, y))
    assert np.hypot(a - x, b - y).max() < 1e-3, "geo is the inverse of xy, to the millimetre"
    kx, ky = F.km(11.6, -85.7)
    mx, my = F.xy(11.6, -85.7)
    assert (kx, ky) == (mx / 1000, my / 1000)
    assert F.utm(11.6, -85.7, -81.0) == projection.utm(11.6, -85.7, -81.0), "another central meridian on request"


def test_the_region_uses_the_shared_frame():
    """terrain/region.py keeps its names; they are the shared ones"""
    from atelier.terrain import region

    assert region.utm is projection.utm and region.zone_meridian is projection.zone_meridian
    assert issubclass(region.Region, UTMFrame) and region.Region.geo is UTMFrame.geo
    R = region.Region("somewhere", (28.5305, 83.8779), meridian=81.0)
    assert R.O == (781629.3731729672, 3159350.910771302)  # the base camp in UTM zone 44, to the last digit


def test_raster_frame():
    F = RasterFrame(-20.0, 157.0, -102.0, -5.0, 14.0)
    assert F.size == (12642, 6928) and F.bounds == [-20.0, 157.0, -102.0, -5.0]
    assert F.pixels(-20.0, -5.0) == (0.0, 0.0), "the north-west corner is the first pixel"
    x, y = F.pixels(np.array([0.0, 157.0]), np.array([0.0, -102.0]))
    assert (
        x[0] == pytest.approx(20000 / 14)
        and y[0] == pytest.approx(-5000 / 14)
        and x[1] == pytest.approx(F.size[0], abs=1)
        and y[1] == pytest.approx(F.size[1], abs=1)
    )
    small = RasterFrame(0.0, 1.0, 0.0, 0.5, 100.0)  # 10 x 5 pixels of 100 m over an elevation grid of 50 m
    columns, rows = small.elevation_samples({"STEP": 50.0, "X0": -100.0, "Y1": 600.0})
    assert columns.shape == rows.shape == (5, 10) and columns.dtype == np.float32
    assert columns[0, 0] == pytest.approx(3.0) and rows[0, 0] == pytest.approx(3.0), "the centre of the first pixel is 150 m east and south of the grid corner"
    assert columns[0, 1] - columns[0, 0] == pytest.approx(2.0) and rows[1, 0] - rows[0, 0] == pytest.approx(2.0)


def test_view():
    V = View(np.array([100.0, 50.0]), 2.0, 480, 270)
    assert np.allclose(V([100.0, 50.0]), [240.0, 135.0]), "the centre of the camera is the middle of the screen"
    assert np.allclose(V(np.array([[110.0, 50.0], [100.0, 40.0]])), [[260.0, 135.0], [240.0, 115.0]])
    M = V.matrix(2)  # a map image drawn twice as large
    assert M.shape == (2, 3) and M.dtype == np.float32
    assert np.allclose(M @ np.array([200.0, 100.0, 1.0]), [240.0, 135.0]), "the same point, in the doubled image, lands on the same pixel"
