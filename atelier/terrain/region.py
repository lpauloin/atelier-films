"""A region of the world for 3D journeys: its data folder, its frame in metres, its terrain.

A region is a folder of `data/` (elevation `elevation.npy`, ground image `sat.jpg`, trails) plus a frame: metres
counted east (x) and north (y) from a chosen origin, in the UTM projection of a central meridian. Every terrain
tool works in this frame; camera flights use it in kilometres.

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
     "labels": {"Summit": "LE SOMMET"},         stage names as the film writes them over the flights
     "same_frame_as": "other",                  same origin and meridian as the region "other"
     "road": {…}}                               this region is a road driven along, not a massif walked: see below

Only `origin` (or `same_frame_as`) is required. Filled-in samples: `examples/regions/` (a massif and the two roads
that lead to it); copy one into `data/` to use it.

A road (`"road": {}` is enough) takes these optional settings, read by the road tools:

    "data_from": "other road"        the road whose elevation, frame, ground image and OpenStreetMap extract it shares
    "starts_at": "Stage"             the stage where the roadway starts (what comes before is not widened)
    "after_trail": {"from": "Stage", "from_altitude": 2022, "to": "Stage", "itinerary": "osrm_return.json"}
                                     the path starts on the trail of the massif, from one stage to another, then
                                     follows the OSRM itinerary (a file of the `data_from` road, or of this one)
    "ground_image": {"file": "s2.jpg", "west": 83.55, "north": 28.8, "width": 2.1, "height": 1.35}
                                     an assembled picture of the ground and the rectangle of degrees it covers
    "images": [{"file": "fine/45RTM.tif", "meridian": 87, "east": 199980, "north": 3200040, "step": 10, "region": "other"}]
                                     satellite images to stitch, each in its own UTM zone; "region": the folder that
                                     holds the file, when it is not this one. The first image covering a point wins
    "background": "background50.jpg" picture that fills what no image covers
    "spare_images": [{…}]            images of another date, as in "images": they replace the fog of the valleys
    "check_crops": [[12, -35]]       centres (x, y in km) of the crops of the check image
    "main_rivers": ["Trisuli"]       OpenStreetMap names of the rivers drawn wider

The other settings of a region are JSON files of its folder, read by `settings(name, file)`: `topo_map.json`,
`road_map.json`, `elevation_profile.json`.

The current region is the one given by the `--region` option of the tools, else by the `ATELIER_REGION`
environment variable.

    from atelier.terrain import region
    R = region.load("massif")         # or region.load(): the current region
    x, y = R.xy(28.4185, 83.8183)     # metres from the origin
    R.ground(x / 1000, y / 1000)      # ground altitude in km at a point given in km
"""

import json
import os

import numpy as np

from atelier import paths
from atelier.maps.projection import UTMFrame, utm, zone_meridian  # noqa: F401  (`utm` and `zone_meridian` are used through this module)

VARIABLE = "ATELIER_REGION"
KEYS = ("origin", "meridian", "frame", "step", "stages", "days", "return_days", "summits", "satellite", "labels", "same_frame_as", "metres_per_degree", "road")
ROAD_KEYS = ("data_from", "starts_at", "after_trail", "ground_image", "images", "background", "spare_images", "check_crops", "main_rivers")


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
        labels=None,
        road=None,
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
        self.labels = {str(n): str(v) for n, v in (labels or {}).items()}
        if road is not None and (not isinstance(road, dict) or set(road) - set(ROAD_KEYS)):
            raise ValueError(f"'road' takes the keys {', '.join(ROAD_KEYS)}")
        self.road = dict(road) if road is not None else None  # the settings of a road; None for a massif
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
        """Return (altitudes in metres, rows from north to south; frame {STEP, X0, X1, Y0, Y1} in metres), read from elevation.npy and frame.json."""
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
            "labels": self.labels,
            "same_frame_as": self.same_frame_as,
        }
        d = {k: v for k, v in d.items() if v not in (None, [], {})}
        return d if self.road is None else {**d, "road": self.road}


_REGIONS = {}  # (data folder, name) -> Region
_ELEVATIONS = {}  # (region folder, k) -> elevation in km


def elevation(folder, tool=None):
    """Return (altitudes in metres, frame) of an elevation folder: elevation.npy and frame.json.

    `tool`: the command that makes them, for the message if they are missing."""
    for name, what in (("frame.json", "the frame of the elevation"), ("elevation.npy", "the elevation")):
        if not os.path.exists(folder + name):
            raise missing(folder + name, tool, what)
    return np.load(folder + "elevation.npy"), json.load(open(folder + "frame.json"))


def elevation_km(folder, k=1, tool=None):
    """Return (altitudes in km, step in km, x of the west edge, y of the north edge) of an elevation folder; `k`: one sample out of k. Kept in memory."""
    key = (folder, k)
    if key not in _ELEVATIONS:
        h, c = elevation(folder, tool)
        _ELEVATIONS[key] = (np.ascontiguousarray(h[::k, ::k]) / 1000 if k > 1 else h / 1000, c["STEP"] * k / 1000, c["X0"] / 1000, c["Y1"] / 1000)
    return _ELEVATIONS[key]


def current():
    """Return the name of the current region: the ATELIER_REGION variable; exit with a message when no region was chosen."""
    name = os.environ.get(VARIABLE)
    if not name:
        raise SystemExit(
            f"no region chosen: give --region NAME to the tool, or set {VARIABLE} (known regions: {', '.join(known()) or 'none in ' + paths.DATA})"
        )
    return name


def known():
    """Return the names of the usable regions: the folders of data/ that hold a region.json."""
    d = paths.DATA
    return [n for n in (sorted(os.listdir(d)) if os.path.isdir(d) else []) if os.path.isfile(f"{d}/{n}/region.json")]


def load(name=None):
    """Return the region `name` (the current one by default), read from data/<name>/region.json."""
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
            if set(d) - set(KEYS):
                raise SystemExit(f"{f}: unknown keys {sorted(set(d) - set(KEYS))}; possible keys: {', '.join(KEYS)}")
        else:
            raise SystemExit(
                f"unknown region: {name}\nit needs {f} (see atelier/terrain/region.py; samples in examples/regions); known regions: {', '.join(known()) or 'none'}"
            )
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


def settings(name, file, data=None):
    """Return the settings `file` of the region `name`: the JSON object data/<name>/<file>, {} when the region has none.

    The JSON may say {"same_as": "other region"} to share the settings of another region. `data`: another data folder."""
    f = f"{data or paths.DATA}/{name}/{file}"
    if not os.path.isfile(f):
        return {}
    try:
        d = json.load(open(f, encoding="utf-8"))
    except ValueError as e:
        raise SystemExit(f"{f} is not a readable JSON file: {e}") from None
    if not isinstance(d, dict):
        raise SystemExit(f"{f} must hold a JSON object")
    return settings(d["same_as"], file, data) if d.get("same_as") and d["same_as"] != name else d


def is_road(name):
    """Return True if `name` is a region declared as a road (its region.json has a "road" key)."""
    return isinstance(name, str) and os.path.isfile(f"{paths.DATA}/{name}/region.json") and load(name).road is not None


def select(name=None):
    """Make `name` the current region of this process and of those it starts; return the current region."""
    if name:
        load(name)  # a clear message right away if it does not exist
        os.environ[VARIABLE] = name
    return load()


def add_option(parser, help=None):
    """Add the --region option to an argument parser; give its value to `select` afterwards."""
    parser.add_argument("--region", metavar="NAME", help=help or f"region: a folder of data/ (default: the {VARIABLE} variable)")


def write_check_image(name, image):
    """Write the check image work/t/<name> in the current film folder and say so; do nothing outside a film folder."""
    import cv2

    film = os.path.abspath(os.environ.get("ATELIER_PROJECT") or os.getcwd())
    if not os.path.isdir(film + "/work"):
        print(f"no check image: {film} is not a film folder (no work/)")
        return None
    os.makedirs(film + "/work/t", exist_ok=True)
    cv2.imwrite(f"{film}/work/t/{name}", image)
    print("check image:", f"{film}/work/t/{name}")
    return f"{film}/work/t/{name}"
