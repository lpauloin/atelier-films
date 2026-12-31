"""A region of the world for 3D journeys: its data folder, its frame in metres, its terrain.

A region is a folder of `data/` (elevation `haut.npy`, ground image `sat.jpg`, trails) plus a frame: metres
counted east (x) and north (y) from a chosen origin — for the Annapurna, the base camp — in the UTM projection of
a central meridian. Every terrain tool works in this frame; camera flights use it in kilometres.

To declare a region, write `data/<name>/region.json`, then run `atelier elevation --region <name>`:

    {"origin": [11.538, -85.622],               latitude and longitude of the point (0, 0)
     "meridian": -87,                           UTM central meridian; default: the one of the origin's UTM zone
     "frame": [-12000, 12000, -10000, 10000],   X0, X1, Y0, Y1: the covered rectangle, in metres from the origin
     "step": 20,                                metres between two elevation samples
     "stages": {"Moyogalpa": [11.54, -85.70]},  places of the journey: latitude, longitude
     "days": [["D1", ["Moyogalpa", "Summit"]]], the trail, day by day, from stage to stage
     "return_days": ["D3"],                     the days of the way back; all the others are the way out
     "summits": {"Concepción": [11.538, -85.622, 1610]},   latitude, longitude, official altitude
     "satellite": [{"file": "TCI.tif", "east": 600000, "north": 1300020, "step": 10}],
                                                ground images in the same UTM projection: file, easting and northing
                                                of the north-west corner, metres per pixel
     "same_frame_as": "other"}                  same origin and meridian as the region "other"

Only `origin` (or `same_frame_as`) is required. Without a `region.json`, the three regions of the Nepal film
(`annapurna`, `route`, `route2`) keep their original values, written below.

The current region is the one given by the `--region` option of the tools, else by the `ATELIER_REGION`
environment variable, else `annapurna`.

    from atelier.terrain import region
    R = region.load()                 # or region.load("route")
    x, y = R.xy(28.4185, 83.8183)     # metres from the origin
    R.ground(x / 1000, y / 1000)      # ground altitude in km at a point given in km
"""

import json
import os

import numpy as np

from atelier import paths
from atelier.maps.projection import UTMFrame, utm, zone_meridian  # noqa: F401  (`utm` and `zone_meridian` are used through this module)

VARIABLE = "ATELIER_REGION"
DEFAULT = "annapurna"
KEYS = ("origin", "meridian", "frame", "step", "stages", "days", "return_days", "summits", "satellite", "same_frame_as", "metres_per_degree")
# the same keys in French are accepted too
FRENCH_KEYS = {
    "origine": "origin",
    "meridien": "meridian",
    "cadre": "frame",
    "pas": "step",
    "etapes": "stages",
    "jours": "days",
    "retour": "return_days",
    "sommets": "summits",
    "repere": "same_frame_as",
    "metres_par_degre": "metres_per_degree",
}

# The regions of the Nepal film, exactly as they were hard-coded in the tools. The data already computed
# (data/annapurna, data/route, data/route2) depends on them to the metre: do not change them.
_BASE_CAMP = (28.5305, 83.8779)
_NEPAL = {
    "annapurna": {
        "origin": _BASE_CAMP,
        "meridian": 81.0,  # UTM zone 44
        "metres_per_degree": (110800.0, 97900.0),
        "frame": (-17500.0, 30500.0, -32500.0, 19500.0),
        "step": 20.0,
        "stages": {
            "Kande": (28.29265, 83.8233),
            "Australian Camp": (28.30446, 83.8283),
            "Pothana": (28.31343, 83.83046),
            "Tolka": (28.35173, 83.82904),
            "Landruk": (28.37127, 83.82582),
            "New Bridge": (28.39853, 83.82557),
            "Jhinu": (28.40963, 83.82413),
            "Chhomrong": (28.4185, 83.81828),
            "Sinuwa": (28.43531, 83.8385),
            "Bamboo": (28.45702, 83.85693),
            "Dovan": (28.46988, 83.86994),
            "Himalaya": (28.48477, 83.88866),
            "Deurali": (28.49756, 83.89833),
            "Annapurna Base Camp": (28.53102, 83.87978),
            "Ghandruk": (28.37687, 83.80779),
            "Birethanti": (28.3095, 83.77482),
        },
        "days": [
            ("J2", ["Kande", "Australian Camp"]),
            ("J3", ["Australian Camp", "Pothana", "Tolka", "Landruk"]),
            ("J4", ["Landruk", "New Bridge", "Jhinu", "Chhomrong"]),
            ("J5", ["Chhomrong", "Sinuwa", "Bamboo"]),
            ("J6", ["Bamboo", "Dovan", "Himalaya"]),
            ("J7", ["Himalaya", "Deurali", "Annapurna Base Camp"]),
            ("J8", ["Annapurna Base Camp", "Deurali", "Himalaya", "Dovan", "Bamboo"]),
            ("J9", ["Bamboo", "Sinuwa", "Chhomrong"]),
            ("J10", ["Chhomrong", "Ghandruk"]),
            ("J11", ["Ghandruk", "Birethanti"]),
        ],
        "return_days": ["J8", "J9", "J10", "J11"],
        "summits": {
            "Annapurna I": (28.59581, 83.81992, 8091),
            "Machapuchare": (28.49798, 83.94588, 6993),
            "Annapurna South": (28.5184, 83.80634, 7219),
            "Hiunchuli": (28.51, 83.85, 6441),
            "Annapurna III": (28.58535, 83.98911, 7555),
            "Gangapurna": (28.60566, 83.96351, 7455),
            "Baraha Shikhar": (28.5783, 83.80073, 7647),
            "Singu Chuli": (28.58783, 83.88296, 6501),
            "Tharpu Chuli": (28.56172, 83.8897, 5695),
            "Annapurna II": (28.53497, 84.12182, 7937),
        },
        # Sentinel-2, tile 44RQS of 11 November 2020: north-west corner in UTM zone 44, 10 m per pixel
        "satellite": [{"file": "TCI.tif", "east": 699960, "north": 3200040, "step": 10}],
    },
    # the bus road Kathmandu -> Pokhara -> Kande, in the frame of the massif
    "route": {
        "same_frame_as": "annapurna",
        "frame": (-45000.0, 157500.0, -102000.0, 18000.0),
        "step": 50.0,
        "stages": {
            "Katmandou": (27.7105, 85.3125),
            "Galchhi": (27.795, 84.99),
            "Malekhu": (27.813, 84.83),
            "Mugling": (27.856, 84.558),
            "Dumre": (27.972, 84.412),
            "Damauli": (27.967, 84.28),
            "Pokhara": (28.208, 83.968),
            "Kande": (28.29265, 83.8233),
        },
    },
    # the way back: trail Ghandruk -> Birethanti, then the road to Kathmandu
    "route2": {
        "same_frame_as": "annapurna",
        "frame": (-45000.0, 157500.0, -102000.0, 18000.0),
        "step": 50.0,
        "stages": {
            "Birethanti": (28.3155, 83.771),
            "Pokhara": (28.210, 83.985),
            "Damauli": (27.967, 84.28),
            "Mugling": (27.856, 84.558),
            "Malekhu": (27.813, 84.83),
            "Katmandou": (27.7105, 85.3125),
        },
    },
}


def missing(path, tool=None, what=None):
    """Return the error to raise when a data file is missing: it names the file and the command that makes it."""
    return SystemExit(
        f"missing data: {path}"
        + (f"  ({what})" if what else "")
        + (f"\nmake it with: atelier {tool}" if tool else "")
        + f"\n(data folder: {paths.DATA}; move it with ATELIER_DATA)"
    )


class Region(UTMFrame):
    """A region: its folder in data/, its frame (origin, meridian), its extent, its stages, its terrain.

    The frame itself (`utm`, `xy`, `km`, `geo`, the origin `O`) is a `maps.projection.UTMFrame`."""

    def __init__(
        self,
        name,
        origin,
        meridian=None,
        frame=None,
        step=None,
        stages=None,
        days=None,
        return_days=None,
        summits=None,
        satellite=None,
        metres_per_degree=None,
        same_frame_as=None,
    ):
        UTMFrame.__init__(self, origin, meridian, metres_per_degree)
        self.name = name
        self.frame = tuple(float(v) for v in frame) if frame else None
        self.step = float(step) if step else None
        self.stages = {n: (float(v[0]), float(v[1])) for n, v in (stages or {}).items()}
        self.days = [(str(d), list(s)) for d, s in (days or [])]
        self.return_days = [str(d) for d in (return_days or [])]
        self.summits = {n: (float(v[0]), float(v[1]), v[2]) for n, v in (summits or {}).items()}
        self.satellite = [dict(s) for s in (satellite or [])]
        self.same_frame_as = same_frame_as
        for d, s in self.days:
            for n in s:
                if n not in self.stages:
                    raise SystemExit(f"region {name}: day {d} goes through '{n}', which is not one of its stages")

    def __repr__(self):
        return f"Region({self.name!r}, origin={self.origin}, meridian={self.meridian}, frame={self.frame}, step={self.step})"

    # ---------- the folder

    @property
    def folder(self):
        """The data folder of the region, ending with '/'."""
        return f"{paths.DATA}/{self.name}/"

    def file(self, name, tool=None, what=None):
        """Return the path of a file of the region; if it is missing, exit with a message naming it and the tool that makes it."""
        f = self.folder + name
        if not os.path.exists(f):
            raise missing(f, tool, what)
        return f

    # ---------- the frame

    @property
    def declared_frame(self):
        """(X0, X1, Y0, Y1) in metres; a clear message if the region declares none."""
        if not self.frame or not self.step:
            raise SystemExit(f"region {self.name}: 'frame' and 'step' are missing in {self.folder}region.json")
        return self.frame

    def grid(self, step=None):
        """Return the (x, y) of every elevation sample: columns from west to east, rows from north to south."""
        X0, X1, Y0, Y1 = self.declared_frame
        step = step or self.step
        return np.meshgrid(np.arange(X0, X1 + 1, step), np.arange(Y1, Y0 - 1, -step))

    # ---------- the terrain

    def elevation(self):
        """Return (altitudes in metres, rows from north to south; frame {PAS, X0, X1, Y0, Y1} in metres), read from haut.npy and cadre.json."""
        return elevation(self.folder, f"elevation --region {self.name}")

    def elevation_km(self, k=1):
        """Return (altitudes in km, step in km, x of the west edge, y of the north edge); `k`: one sample out of k. Kept in memory."""
        return elevation_km(self.folder, k, f"elevation --region {self.name}")

    def ground(self, x, y, smooth=False):
        """Return the ground altitude in km at the point (x, y) given in km.

        `smooth`: interpolated between samples; otherwise the altitude of the sample just north-west of the point."""
        h, p, x0, y1 = self.elevation_km()
        if smooth:
            import cv2

            return float(cv2.remap(h, np.float32([[(x - x0) / p]]), np.float32([[(y1 - y) / p]]), 1)[0, 0])
        i, j = int(np.clip((y1 - y) / p, 0, h.shape[0] - 1)), int(np.clip((x - x0) / p, 0, h.shape[1] - 1))
        return float(h[i, j])

    # ---------- the journey

    def days_of(self, way_back=False):
        """Return the names of the days of the way out, or of the way back."""
        return [d for d, _ in self.days if (d in self.return_days) == bool(way_back)]

    def describe(self):
        """Return the content of a region.json that would give this region again."""
        d = {
            "origin": list(self.origin),
            "meridian": self.meridian,
            "metres_per_degree": list(self.metres_per_degree),
            "frame": list(self.frame) if self.frame else None,
            "step": self.step,
            "stages": {n: list(v) for n, v in self.stages.items()},
            "days": [[d, s] for d, s in self.days],
            "return_days": self.return_days,
            "summits": {n: list(v) for n, v in self.summits.items()},
            "satellite": self.satellite,
            "same_frame_as": self.same_frame_as,
        }
        return {k: v for k, v in d.items() if v not in (None, [], {})}


_REGIONS = {}  # (data folder, name) -> Region
_ELEVATIONS = {}  # (region folder, k) -> elevation in km


def elevation(folder, tool=None):
    """Return (altitudes in metres, frame) of an elevation folder: haut.npy and cadre.json.

    `tool`: the command that makes them, for the message if they are missing."""
    for name, what in (("cadre.json", "the frame of the elevation"), ("haut.npy", "the elevation")):
        if not os.path.exists(folder + name):
            raise missing(folder + name, tool, what)
    return np.load(folder + "haut.npy"), json.load(open(folder + "cadre.json"))


def elevation_km(folder, k=1, tool=None):
    """Return (altitudes in km, step in km, x of the west edge, y of the north edge) of an elevation folder; `k`: one sample out of k. Kept in memory."""
    key = (folder, k)
    if key not in _ELEVATIONS:
        h, c = elevation(folder, tool)
        _ELEVATIONS[key] = (np.ascontiguousarray(h[::k, ::k]) / 1000 if k > 1 else h / 1000, c["PAS"] * k / 1000, c["X0"] / 1000, c["Y1"] / 1000)
    return _ELEVATIONS[key]


def current():
    """Return the name of the current region: the ATELIER_REGION variable, else annapurna."""
    return os.environ.get(VARIABLE) or DEFAULT


def known():
    """Return the names of the usable regions: those of Nepal and the folders of data/ that hold a region.json."""
    d = paths.DATA
    declared = [n for n in (sorted(os.listdir(d)) if os.path.isdir(d) else []) if os.path.isfile(f"{d}/{n}/region.json")]
    return sorted(set(declared) | set(_NEPAL))


def load(name=None):
    """Return the region `name` (the current one by default), read from data/<name>/region.json or from the built-in values."""
    name = name or current()
    key = (paths.DATA, name)
    if key not in _REGIONS:
        f = f"{paths.DATA}/{name}/region.json"
        if os.path.isfile(f):
            try:
                d = json.load(open(f, encoding="utf-8"))
            except ValueError as e:
                raise SystemExit(f"{f} is not a readable JSON file: {e}") from None
            if not isinstance(d, dict):
                raise SystemExit(f"{f} must hold a JSON object; possible keys: {', '.join(KEYS)}")
            d = {FRENCH_KEYS.get(k, k): v for k, v in d.items()}
            if set(d) - set(KEYS):
                raise SystemExit(f"{f}: unknown keys {sorted(set(d) - set(KEYS))}; possible keys: {', '.join(KEYS)}")
        elif name in _NEPAL:
            d = dict(_NEPAL[name])
        else:
            raise SystemExit(f"unknown region: {name}\nit needs {f} (see atelier/terrain/region.py); known regions: {', '.join(known())}")
        if d.get("same_frame_as"):
            if d["same_frame_as"] == name:
                raise SystemExit(f"{f}: a region cannot share its own frame ('same_frame_as')")
            base = load(d["same_frame_as"])
            d = {"origin": base.origin, "meridian": base.meridian, "metres_per_degree": base.metres_per_degree, **d}
        if "origin" not in d:
            raise SystemExit(f"{f}: 'origin' (latitude, longitude of the point 0, 0) or 'same_frame_as' (a region that has the same) is missing")
        try:
            _REGIONS[key] = Region(name, **d)
        except (TypeError, ValueError, IndexError, KeyError) as e:
            raise SystemExit(f"{f}: unreadable region description ({e}); the template is at the top of atelier/terrain/region.py") from None
    return _REGIONS[key]


def select(name=None):
    """Make `name` the current region of this process and of those it starts; return the current region."""
    if name:
        load(name)  # a clear message right away if it does not exist
        os.environ[VARIABLE] = name
    return load()


def add_option(parser, help=None):
    """Add the --region option to an argument parser; give its value to `select` afterwards."""
    parser.add_argument("--region", metavar="NAME", help=help or f"region: a folder of data/ (default: the {VARIABLE} variable, else {DEFAULT})")


def write_check_image(name, image):
    """Write the check image work/t/<name> in the current film folder and say so; do nothing outside a film folder."""
    import cv2

    film = os.path.abspath(os.environ.get("ATELIER_PROJECT") or os.environ.get("PROJET") or os.getcwd())
    if not os.path.isdir(film + "/work"):
        print(f"no check image: {film} is not a film folder (no work/)")
        return None
    os.makedirs(film + "/work/t", exist_ok=True)
    cv2.imwrite(f"{film}/work/t/{name}", image)
    print("check image:", f"{film}/work/t/{name}")
    return f"{film}/work/t/{name}"
