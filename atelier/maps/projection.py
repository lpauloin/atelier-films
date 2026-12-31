"""Map projections shared by every map: latitude and longitude to a plane, and a plane to the pixels of a frame.

A library, not a tool. One implementation of each projection used in Atelier:

- `Equirectangular`: degrees to pixels, longitudes squeezed by a cosine; the projection of the light maps
  (`light_map`, `itinerary`) and of the maps drawn by the styles. `Equirectangular.fit` frames a list of places.
- `AzimuthalEquidistant`: kilometres around a centre, right at high latitudes; the projection of `sea_chart`.
- `utm`, `UTMFrame`: metres east and north of an origin, in the UTM projection of a central meridian; the frame of
  a 3D region (`terrain/region.py`).
- `RasterFrame`: the pixels of a north-up map image laid over a rectangle of such a frame (`road_map`, `topo_map`).
- `View`: the camera of an animated map, from map pixels to screen pixels.

    from atelier.maps.projection import Equirectangular
    T = Equirectangular.fit([45.76, 43.30], [4.84, 5.37], 1920, 1080, margin=0.2)
    T([45.0], [5.0])         # array([[x, y]]) in pixels
    T.inverse(960.0, 540.0)  # (latitude, longitude) of the middle of the image

This module needs neither a film nor the engine. The values are those of the code it replaces, to the last bit:
the data already computed for the films depends on them.
"""

import math

import numpy as np

EARTH_RADIUS = 6371.0  # km
WGS84_A, WGS84_F = 6378137.0, 1 / 298.257223563  # the ellipsoid of the UTM projection: equatorial radius in metres, flattening


# ---------- degrees to pixels


class Equirectangular:
    """Latitude, longitude -> pixels: one degree of latitude is `scale` pixels, longitudes are squeezed by `squeeze`.

    The point (lat0, lon0) lands on the pixel (x0, y0); north is up. `squeeze` is the cosine of lat0 unless given.
    """

    def __init__(self, lat0, lon0, scale, x0, y0, squeeze=None):
        self.lat0, self.lon0, self.scale, self.x0, self.y0 = lat0, lon0, scale, x0, y0
        self.squeeze = math.cos(math.radians(lat0)) if squeeze is None else squeeze

    def __repr__(self):
        return f"Equirectangular(lat0={self.lat0}, lon0={self.lon0}, scale={self.scale}, x0={self.x0}, y0={self.y0}, squeeze={self.squeeze})"

    def __call__(self, lats, lons):
        """Return the pixels of the points, as an array of (x, y) rows."""
        return np.c_[(np.asarray(lons, float) - self.lon0) * self.squeeze * self.scale + self.x0, -(np.asarray(lats, float) - self.lat0) * self.scale + self.y0]

    def inverse(self, x, y):
        """Return the (latitude, longitude) of a pixel; numbers or arrays."""
        return self.lat0 - (np.asarray(y, float) - self.y0) / self.scale, self.lon0 + (np.asarray(x, float) - self.x0) / self.scale / self.squeeze

    @classmethod
    def fit(cls, lats, lons, W, H, margin=0.0):
        """Return the projection that shows all the points in a W x H image, leaving `margin` (a fraction) free on each side.

        Longitudes are squeezed by the cosine of the mean latitude: shapes are right in the middle of the map.
        """
        la, lo = np.asarray(lats, float), np.asarray(lons, float)
        c = math.cos(math.radians(la.mean()))
        dx = (lo.max() - lo.min()) * c
        dy = la.max() - la.min()
        k = min(W * (1 - 2 * margin) / max(dx, 1e-3), H * (1 - 2 * margin) / max(dy, 1e-3))  # pixels per degree of latitude
        return cls((la.max() + la.min()) / 2, (lo.max() + lo.min()) / 2, k, W / 2, H * 0.5, c)


# ---------- degrees to kilometres around a centre


class AzimuthalEquidistant:
    """Latitude, longitude -> (x, y) in km from a centre: distances and directions from the centre are true; north is up (y grows southwards)."""

    def __init__(self, lat0, lon0, radius=EARTH_RADIUS):
        self.lat0, self.lon0, self.radius = lat0, lon0, radius

    def __repr__(self):
        return f"AzimuthalEquidistant(lat0={self.lat0}, lon0={self.lon0}, radius={self.radius})"

    def __call__(self, lat, lon):
        """Return (x, y) in km; numbers or arrays."""
        la, lo, a0, o0 = np.radians(lat), np.radians(lon), math.radians(self.lat0), math.radians(self.lon0)
        c = np.arccos(np.clip(math.sin(a0) * np.sin(la) + math.cos(a0) * np.cos(la) * np.cos(lo - o0), -1, 1))  # angle from the centre
        k = np.where(c < 1e-9, 1.0, c / np.maximum(np.sin(c), 1e-9))
        return self.radius * k * np.cos(la) * np.sin(lo - o0), -self.radius * k * (math.cos(a0) * np.sin(la) - math.sin(a0) * np.cos(la) * np.cos(lo - o0))

    def inverse(self, x, y):
        """Return the (latitude, longitude) in degrees of a point given in km; numbers or arrays."""
        x, north, a0 = np.asarray(x, float), -np.asarray(y, float), math.radians(self.lat0)
        rho = np.hypot(x, north)
        c = rho / self.radius
        safe = np.maximum(rho, 1e-12)
        lat = np.arcsin(np.clip(np.cos(c) * math.sin(a0) + north * np.sin(c) * math.cos(a0) / safe, -1, 1))
        lon = math.radians(self.lon0) + np.arctan2(x * np.sin(c), safe * math.cos(a0) * np.cos(c) - north * math.sin(a0) * np.sin(c))
        return np.where(rho < 1e-12, self.lat0, np.degrees(lat)), np.where(rho < 1e-12, self.lon0, np.degrees(lon))


# ---------- degrees to metres: the UTM projection


def utm(la, lo, cm):
    """Return (easting, northing) in metres in the UTM projection of central meridian `cm` (WGS 84); numbers or arrays."""
    a, f = WGS84_A, WGS84_F
    e = f * (2 - f)
    ep = e / (1 - e)
    p = np.radians(la)
    l = np.radians(np.asarray(lo) - cm)
    N = a / np.sqrt(1 - e * np.sin(p) ** 2)
    T = np.tan(p) ** 2
    C = ep * np.cos(p) ** 2
    A = l * np.cos(p)
    M = a * (
        (1 - e / 4 - 3 * e * e / 64 - 5 * e**3 / 256) * p
        - (3 * e / 8 + 3 * e * e / 32 + 45 * e**3 / 1024) * np.sin(2 * p)
        + (15 * e * e / 256 + 45 * e**3 / 1024) * np.sin(4 * p)
        - (35 * e**3 / 3072) * np.sin(6 * p)
    )
    return 500000 + 0.9996 * N * (A + (1 - T + C) * A**3 / 6 + (5 - 18 * T + T * T + 72 * C - 58 * ep) * A**5 / 120), 0.9996 * (
        M + N * np.tan(p) * (A * A / 2 + (5 - T + 9 * C + 4 * C * C) * A**4 / 24 + (61 - 58 * T + T * T + 600 * C - 330 * ep) * A**6 / 720)
    )


def zone_meridian(lo):
    """Return the central meridian of the UTM zone that contains longitude `lo`."""
    return float(math.floor(lo / 6) * 6 + 3)


class UTMFrame:
    """Metres counted east (x) and north (y) from an origin, in the UTM projection of a central meridian.

    `origin`: latitude and longitude of the point (0, 0); `meridian`: the central meridian (default: the one of the
    origin's UTM zone); `metres_per_degree`: length of one degree of latitude and of longitude near the origin, the
    first guess of the inverse projection.
    """

    def __init__(self, origin, meridian=None, metres_per_degree=None):
        self.origin = (float(origin[0]), float(origin[1]))
        self.meridian = float(meridian) if meridian is not None else zone_meridian(self.origin[1])
        self.metres_per_degree = (
            tuple(float(v) for v in metres_per_degree) if metres_per_degree else (110800.0, round(111320.0 * math.cos(math.radians(self.origin[0]))))
        )
        self.O = utm(*self.origin, self.meridian)  # the origin in UTM metres

    def utm(self, la, lo, cm=None):
        """Return (easting, northing) in UTM metres; `cm`: another central meridian than the frame's."""
        return utm(la, lo, self.meridian if cm is None else cm)

    def xy(self, la, lo):
        """Latitude, longitude -> (x, y) in metres from the origin."""
        x, y = self.utm(la, lo)
        return x - self.O[0], y - self.O[1]

    def km(self, la, lo):
        """Latitude, longitude -> (x, y) in kilometres from the origin: the unit of camera flights."""
        x, y = self.utm(la, lo)
        return (x - self.O[0]) / 1000, (y - self.O[1]) / 1000

    def geo(self, x, y):
        """(x, y) in metres -> latitude, longitude: the inverse of `xy`, by five Newton steps (millimetre accuracy)."""
        m_lat, m_lon = self.metres_per_degree
        la = self.origin[0] + y / m_lat
        lo = self.origin[1] + x / m_lon
        for _ in range(5):
            a, b = self.xy(la, lo)
            la = la + (y - b) / m_lat
            lo = lo + (x - a) / m_lon
        return la, lo


# ---------- a plane to the pixels of an image


class RasterFrame:
    """A north-up map image laid over the rectangle x0..x1, y0..y1 (km, x east, y north) at `metres_per_pixel`."""

    def __init__(self, x0, x1, y0, y1, metres_per_pixel):
        self.x0, self.x1, self.y0, self.y1, self.m = x0, x1, y0, y1, metres_per_pixel

    def __repr__(self):
        return f"RasterFrame({self.x0}, {self.x1}, {self.y0}, {self.y1}, metres_per_pixel={self.m})"

    @property
    def size(self):
        """(width, height) of the image in pixels."""
        return int((self.x1 - self.x0) * 1000 / self.m), int((self.y1 - self.y0) * 1000 / self.m)

    @property
    def bounds(self):
        """[x0, x1, y0, y1] in km: what is written next to the image, for the tools that lay it on the terrain."""
        return [self.x0, self.x1, self.y0, self.y1]

    def pixels(self, x, y):
        """(x, y) in km -> (column, row) in the image; numbers or arrays."""
        return (x - self.x0) * 1000 / self.m, (self.y1 - y) * 1000 / self.m

    def elevation_samples(self, grid):
        """Return (columns, rows) of the elevation grid under the centre of every pixel, as two float32 images for `cv2.remap`.

        `grid`: the frame of the elevation, {"STEP": metres between two samples, "X0": west edge, "Y1": north edge} in metres.
        """
        W, H = self.size
        gx = ((self.x0 * 1000 + (np.arange(W) + 0.5) * self.m) - grid["X0"]) / grid["STEP"]
        gy = (grid["Y1"] - (self.y1 * 1000 - (np.arange(H) + 0.5) * self.m)) / grid["STEP"]
        return np.meshgrid(gx.astype(np.float32), gy.astype(np.float32))


class View:
    """The camera of an animated map: the map point `centre` is shown in the middle of a W x H screen, enlarged by `zoom`."""

    def __init__(self, centre, zoom, W, H):
        self.centre, self.zoom, self.W, self.H = centre, zoom, W, H

    def __call__(self, p):
        """Map points (one or an array of rows) -> screen pixels."""
        return (np.asarray(p) - self.centre) * self.zoom + np.array([self.W / 2, self.H / 2])

    def matrix(self, reduction=1):
        """Return the 2 x 3 matrix that brings a map image drawn `reduction` times larger than the map onto the screen (for `cv2.warpAffine`)."""
        c, z = self.centre, self.zoom
        return np.float32([[z / reduction, 0, self.W / 2 - c[0] * z], [0, z / reduction, self.H / 2 - c[1] * z]])
