# Maps, and maps on 3D terrain

Every map lives in `atelier/maps/`. A map is either a **view** put in a shot of the montage (the 2D maps), or a
**texture** written once in the data folder and laid on real terrain by the 3D scenes (the terrain maps).

## Which map, when

| You want | Use | Kind |
|---|---|---|
| a trip told leg after leg, with a camera that follows the track | `light_map.LightMap` | view |
| a map that never moves, shown again each day, where a dot draws the route | `itinerary.RouteMap` | view |
| an old sea chart of Europe and the North Atlantic, with a cart, a longship, a sledge | `sea_chart.SeaMap` | view |
| a map in the graphic world of a theme (embroidered, engraved, painted…) | the map view of that theme, see [themes.md](themes.md) | view |
| roads, rivers and towns laid on the 3D terrain of a road | `atelier road_map` | texture |
| a topographic map (contours, trails, summits) laid on a 3D massif | `atelier topo_map` | texture |

The 2D maps only need the coastline file (see Data below). Stages are written the same way everywhere:
`(name, (latitude, longitude))`.

## LightMap: the camera follows the trip

```python
from atelier.core.montage import Chapter, P
from atelier.maps.light_map import LightMap

STAGES = [
    ("Lyon", (45.76, 4.84)),
    ("Marseille", (43.30, 5.37)),
    ("Nice", (43.70, 7.27)),
    ("Ajaccio", (41.93, 8.74), None, True),  # 4th value: by plane or by boat, drawn dashed
]


def film():
    labels = [("FRANCE", (45.0, 3.0)), ("MEDITERRANEAN", (42.6, 6.0), "sea")]
    alps = [([(45.9, 6.9), (44.5, 6.6), (44.0, 7.3)], 1.0, 0.8)]  # ridge line, height 0..1, width in degrees
    view = LightMap(STAGES, "Heading south", paper=True, labels=labels, relief=alps)
    return [Chapter("the trip", "DEMO", 0, [P(view, 16)])]
```

The 3rd value of a stage is what rides at the tip of the track: a cut-out photo of the film, or a drawing
`visuals/map/NAME.png`. Other options (`rivers`, `decor`, `margin`, `max_zoom`, `size`) are in the module docstring.

## RouteMap: a fixed map, one appearance per day

```python
from atelier.core.montage import Chapter, P
from atelier.maps.itinerary import RouteMap

STAGES = [("Lyon", (45.76, 4.84)), ("Marseille", (43.30, 5.37)), ("Nice", (43.70, 7.27)), ("Ajaccio", (41.93, 8.74))]
DAYS = [("MARSEILLE", "the harbour", "May 3", 0, 1), ("NICE", "the bay", "May 4", 1, 2), ("AJACCIO", "the island", "May 5", 2, 3)]


def film():
    shots = [
        P(RouteMap(STAGES, DAYS, 0), 10),  # day 0: from stage 0 to stage 1
        P(RouteMap(STAGES, DAYS, "all", sides={"Nice": "t"}), 14),  # the whole trip; Nice written above its dot
    ]
    return [Chapter("the trip", "DEMO", 0, shots)]
```

It takes the options of `LightMap` for the background (`labels`, `relief`, `rivers`, `decor`, `paper`).

## SeaMap: the old sea chart

```python
from atelier.core.montage import Chapter, P
from atelier.maps import sea_chart

sea_chart.configure(
    places={"Bergen": (60.39, 5.32), "Trondheim": (63.43, 10.40), "Bodø": (67.28, 14.40), "Tromsø": (69.65, 18.96)},
    center=(65.0, 12.0),  # centre of the projection: the middle of the trip
    kraken=(66.0, 2.0, 600.0),  # the sea monster: latitude, longitude, width in km; None for none
    title="Along the coast",
)


def film():
    return [Chapter("the route", "DEMO", 0, [P(sea_chart.SeaMap(), 24)])]
```

At least three places. The trip can also be a file `sea_chart.json` in the film folder (same keys); without either,
the sample `examples/maps/northern_route.json` is shown. Several trips in one film:
`SeaMap(trip=sea_chart.Trip(places, …))`. The chart has its own look (pale engraved capitals, a storm grade) and loads no theme;
for another one pass `look=sea_chart.Look(pale, ice, write, grade)`.

## Terrain maps: textures for the 3D scenes

A region is a folder of `data/` with a `region.json` (origin, frame, stages: see `atelier/terrain/region.py`). A
massif is walked; a road is driven along, and says so with a `"road"` key that holds its own settings (the images to
stitch, the road whose elevation it shares, the rivers to draw wider…). The tools take the region from `--region`,
else from the `ATELIER_REGION` variable; there is no default region.

```bash
atelier elevation --region NAME    # a massif: elevation.npy + frame.json (elevation), sat.jpg, trace.json
atelier topo_map --region NAME     # data/NAME/topo.jpg + topo.json: the topographic map
atelier road --region ROAD         # a road: first elevation, ground image, road.json
atelier satellite --region ROAD    # sharper ground from several satellite images; then satellite_tone
atelier road_wide ROAD             # the road widened to the scale of a vehicle; then: atelier rivers ROAD
atelier road_map ROAD              # data/ROAD/topo.jpg + topo.json: the road map (after road_wide and rivers)
```

`topo.json` is the frame of the image in km, `[X0, X1, Y0, Y1]`; `blender/terrain/real_terrain.py` lays `topo.jpg`
on the relief with it. Each tool also writes a check image in `work/t/` of the current film folder.

What a film decides for a map is a small JSON next to the data, every key optional:

| File | Keys |
|---|---|
| `data/<region>/topo_map.json` | `frame` (km), `metres_per_pixel` (4), `unnamed` (names left out: by default the stages, which are pins in the film), `renames`, `drop`, `check_centre` (km) |
| `data/<road>/road_map.json` | `frame` (km), `metres_per_pixel` (14), `renames`, `drop`, `extra_towns`, `big_towns`, `check_centre` (lat, lon), `same_as` (another road) |

Without the file, the whole frame of the region is drawn. `examples/regions/` holds filled-in samples: a massif
(`annapurna`) and the two roads that lead to it (`route`, `route2`), each with its `region.json` and its map
settings. Nothing is read from there: copy a sample into `data/<region>/` and change it.

## Data

See [data.md](data.md) for sources and licences.

| Map | Needs |
|---|---|
| `LightMap`, `RouteMap`, `SeaMap`, maps of the themes | `data/coastlines/ne_10m_land.shp` (Natural Earth, public domain) |
| `SeaMap` figures | `data/figures/*.png` and their loops (`atelier figures`); a missing figure becomes a dot |
| stickers and drawings on `LightMap` | the cut-out of the photo (`atelier matte`), or `visuals/map/NAME.png` in the film |
| `topo_map` | `data/<region>/elevation.npy`, `frame.json` (`atelier elevation`), `osm.json` and `names.json` (OpenStreetMap, Overpass answers with "geometry") |
| `road_map` | `data/<road>/elevation.npy`, `frame.json`, `osm.json`, `names.json` (in the folder of its `data_from` road when it names one); `data/<road>/rivers.json` (`atelier rivers`), `wide.json` (`atelier road_wide`) |

Both terrain maps write their names with the macOS font DIN Condensed Bold (`road_map.FONT` to change it).

## Writing a new map

A new map is a thin module on the shared ones; none of them needs a theme.

| Module | What it gives |
|---|---|
| `projection` | `Equirectangular` (+ `fit`, `inverse`), `AzimuthalEquidistant`, `utm`, `UTMFrame`, `RasterFrame`, `View` (camera) |
| `coastlines` | `rings(lat0, lat1, lon0, lon1)`, `select`, `land_mask`, `coast_distance`, `band`, `shoreline` |
| `route_line` | `arc`, `alternate`, `lengths`, `cut`, `point_at`, `dashes`, `dashed_segments`, `stroke` |
| `map_labels` | `halo`, `beside` (side of a name around its dot), `write_rotated` |
| `markers` | `dot`, `drawing`, `sticker`, `turned`, `drop_shadow` |
| `shading` | `ridge_heights`, `uneven`, `hillshade`, `tint`, `slope`, `contour_distance` |
| `osm_raster` | `shapes`, `layer_of`, `main_tag`, `draw_lines`, `fill`, `place_name`, `far_enough`, `vivid`, `settings` |

```python
from atelier.maps import coastlines, route_line
from atelier.maps.projection import Equirectangular

T = Equirectangular.fit(lats, lons, W, H, margin=0.2)
land = coastlines.land_mask([T(r[:, 1], r[:, 0]) for r in coastlines.rings(41.0, 46.0, 4.0, 10.0)], W, H)
leg = route_line.arc(T([45.76], [4.84])[0], T([43.30], [5.37])[0], 0.10)
route_line.stroke(image, route_line.cut(leg, 0.5)[0], ((255, 255, 255), 8), ((45, 40, 205), 3))
```
