# Maps, and maps on 3D terrain

Every map lives in `atelier/maps/`. A map is either a **view** put in a shot of the montage (the 2D maps), or a
**texture** written once in the data folder and laid on real terrain by the 3D scenes (the terrain maps).

## Which map, when

| You want | Use | Kind |
|---|---|---|
| a trip told leg after leg, with a camera that follows the track | `light_map.LightMap` | view |
| a map that never moves, shown again each day, where a dot draws the route | `itinerary.RouteMap` | view |
| the route as the thread of the whole film: one 3D map that comes back between the stages | `atelier journey_map`, `map_leg.MapLeg` | sequence and view |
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

## A landscape seen from close

`blender/terrain/real_terrain.py` flies high over a range. `blender/terrain/landscape.py` comes down to the ground
of the same data (`data/<terrain>/elevation.npy`, `frame.json`, `sat.jpg`): fine relief and pebbles near the camera,
real ground materials, water with a shore and waves, trees and rocks by the thousand, a town, and a volcano that
lives (lava that advances, a simulated plume, bombs). Its docstring lists every key of the scenario.

```bash
atelier elevation --region NAME                       # the terrain, as for the flights
atelier vegetation NAME -3 -2 4 5 --sizes 3 9         # data/NAME/trees.npy: trees where the ground image is green
atelier ground_writing visuals/made/name.png "MONTE ALTO" "1 234 m"   # a name traced on the ground
blender -b -P blender/simulation/gas_simulation.py -- work/sim/plume plume      # smoke kept as OpenVDB (hours at full size)
blender -b -P blender/clouds/cloud_models.py -- cumulus data/clouds             # five cumulus models, once and for all
blender -b -P blender/clouds/cloud_field.py -- work/scenes/flight.json flight data/clouds   # the sky of one scene in two volumes
atelier --direct terrain_render terrain/landscape.py work/scenes/flight.json work/3d/flight --size 1920 1080
```

What makes such a scene read as a place and not as a video game, learned the hard way:

- **The ground image is too coarse from close.** Ten metres per pixel is a blur at walking height: lay real
  materials over it (`"materials"`, from the widest tile to the finest), add the fine relief (`"detail"`), and keep
  the satellite image for the large patterns only.
- **Saturated green is the first thing that looks false.** Sample the tints of the forest from the photos of the
  trip and give them to the trees (`"tints"`); a dry-season landscape is olive and straw, not emerald.
- **Air.** Distance must turn pale and blue (`"air"`), and a low sun must not varnish the ground (`"specular"`).
- **Names belong to the place.** A name laid over the frame reads as a caption; traced on the ground
  (`"ground_writing"`) or standing on posts (`"signs"`), it enters the frame with the camera.
- **One frame proves nothing.** Render one frame out of ten first (`--step 10`), look at them side by side, and only
  then the whole sequence; `atelier bad_frames` finds the frames Blender got wrong, and `atelier steadiness` the
  jumps and the areas that tremble every other frame, which no still shows.
- **Blender quits now and then on heavy scenes.** `terrain_render` starts again at the first missing frame, so a
  night of rendering has no hole in the morning.

The simulations and the cloud models are made once and kept out of the repository (see [data.md](data.md)); a
scenario names a simulation cache by its path from the film folder, or under `data/`.

## The journey as a red thread

A film that shows a flight here and a map there loses its viewer. The cure is one map for the whole film, always the
same, north up, that comes back between the stages in the order of the dates: the road already travelled is a coloured
line, what is to come a row of dots, and a ringed dot moves along the true roads to the next name. A complete,
invented example is in `examples/red_thread/`.

1. **The true times.** `atelier chronology` puts the photos of several cameras on the local time of the trip
   (`clocks.json` corrects the clocks that were wrong). The order of the stages comes from there, not from memory.
2. **The true roads.** `atelier road_route NAME LAT LON LAT LON…` writes the line of each leg. A ferry or a trail is
   drawn by hand, as another line of the same leg.
3. **The film of the map.** `journey_map.plan(stages, legs, to_km, overview)` gives one camera key per frame and the
   place of the dot at each frame; they go into the scenario of a landscape scene (see above) on the terrain of the
   whole country. The camera never turns.
4. **The render.** One frame out of four is enough for a map: `atelier journey_map SCENE` rebuilds the others through
   the true camera, then draws the thread, the dot and the names. `--frames 0,80,200` gives a contact sheet first.
5. **The montage.** `MapLeg(scene, plan, stage)` plays a leg over its shot; with `map_prints.settle` the last photo of
   a stage shrinks and lands on the map at its place, with `map_prints.rise` the first photo of the next one grows out
   of the dot. Over the photos, `thread_marker` keeps the whole route in small in the corner, with the place and the day.

A leg rendered one frame out of two hides traps: where a tree or a wheel passes close to the camera, no frame can be
rebuilt from its neighbours. `atelier gaps FOLDER` lists the few frames that must really be rendered.

The sound of a leg can be made from nothing (`atelier.audio.travel_sound`): the engine and the road from close, the
wind from above, following the height and the distance of the camera.

## A leg of the journey: follow the vehicle, then rise

A dotted line says where one went; a small bus on its real road, seen from twenty metres, says what it was like. The
camera follows it as a drone would, then climbs until the country appears, with the route and the names laid over
the frames (`atelier route_overlay`). Or the other way round: down from the sky to the vehicle.

```bash
atelier road_route leg LAT LON LAT LON                      # the course of the road, work/routes/leg.json
atelier follow_vehicle plan.json work/scenes/leg.json       # plan: the road, the vehicle, its speed, the camera seen from it
atelier --direct terrain_render terrain/landscape.py work/scenes/leg.json work/3d/leg --step 10 --size 960 540 --samples 16
```

`examples/landscape/follow_bus.json` is a complete plan on the sample massif. The docstring of
`atelier/terrain/follow_vehicle.py` explains its keys; those handed on to the scene are described at the top of the
module that reads them, in `blender/`:

| Key | What it gives | Read by |
|---|---|---|
| `"road"` | asphalt with worn lines, or a track with its two ruts, on a level platform cut into the relief | `terrain/roadway.py` |
| `"vehicles"` | `"bus"`, `"pickup"`, `"ferry"`, `"boat"`: real size, wheels on the road, bumps, swell, wake | `vehicles/fleet.py` |
| `"lights"`, `"viewpoint"` of a vehicle | headlights, brake lights; the camera slides to the place of somebody who follows, flash included | `vehicles/vehicle_lights.py` |
| `"dust"` | the cloud raised on a track; its billows stay where they were raised | `vehicles/dust_and_wake.py` |
| `"roadside"` | dry grass, trees, hedge, rocks, fence, power line; `"far_trees"`: those of `atelier vegetation`, to the horizon | `terrain/roadside.py` |
| `"channel"` and `"mangroves"` | an arm of water that the elevation model does not see (it gives the tops of the trees) | `terrain/hollows.py` |
| `"pit"` | the steep crater that a 30 m elevation model smooths out | `terrain/hollows.py` |

The course of the road is the file that `atelier road_route` writes (`"file"`), or any line of longitudes and latitudes
(`"lonlat"`): GeoJSON, the GPS of a phone. `atelier.audio.travel_sound` makes the sound of the leg. What was learned:

- **Real size, real speed.** At 60 km/h and 30 frames per second a bus moves 55 cm per frame. Faster looks like a toy.
- **Keep 20 m of free air.** A tree between the camera and the vehicle for three frames reads as a fault: plants taller
  than 1.80 m are removed from the way of the camera, and the power line goes to the side it does not use.
- **Pass through 100 to 300 m quickly.** The fine relief is only 600 m wide; between it and the satellite image
  there is a height where neither is beautiful. Heights are interpolated in logarithm for that reason.
- **Night is not a dark day.** A photographed night sky, almost no moon (`"sun": [120, 48, 0.0065]`), `"stars"`, and let
  the headlights and the tail lights do the work, dust included.
- **Dust costs.** It is a volume: a few dozen metres, rendered with regular steps.

## Landing a flight on a real photo

The strongest effect of a 3D journey: the camera flies over the real terrain and, at the last frame, the rendered
landscape **is** a photo of the trip, so the film goes on with the photo without a cut. Three tools:

```bash
atelier viewpoint PHOTO --marks marks.json      # where the photo was taken: landmarks pointed at by hand
atelier season_tint SOURCE DESTINATION PHOTO    # the ground image takes the colours of the photos (another folder of data/)
atelier photo_landing SCENE --frames 0:300      # each frame finished: render + sky of the photo + the photo itself
```

1. **Locate the photo.** `atelier viewpoint PHOTO X Y` reads a clear skyline by itself. When it cannot (haze, trees,
   a shore that matters more than the ridge), `--marks` fits points you give in percent of the photo: the ridge
   against the sky, the shore of a lake of known level, a point whose place on the map is known. Ten to twenty marks
   are enough; the check image shows the edges of the terrain over the photo, and they must fall on it.
2. **Give the ground the season of the trip.** A satellite image is rarely of the same month. `atelier season_tint`
   pairs each ground pixel of the located photos with the point of the image it shows and moves the tints of the
   whole image; it writes another folder of `data/` and never the source.
3. **Render with a transparent sky**, the last camera key being the viewpoint of the photo: its position, a target in
   its direction, its focal length (`blender/terrain/landscape.py`, `"transparent_sky": true`). One frame out of two
   or four is enough: the landing rebuilds the others through the terrain.
4. **Finish the frames** with `atelier photo_landing`. The `"landing"` settings sit in the scenario itself; its help
   lists them. A flight can start on one photo and land on another.

What the landing taught:

- **A photo is a camera.** Position within a few metres, direction within a tenth of a degree, and the true focal
  length: anything looser and the mountain doubles when the photo comes in. Check the fit on the check image before
  rendering anything.
- **The sky is what gives the join away.** The sky of the photo is placed behind the terrain from the first frame,
  in the right direction, so only the ground has to change on the way.
- **The photo comes in where it is true first.** It dresses the terrain where the flight sees it from nearly the same
  angle and nearly the same distance, then everywhere over the last frames; its foreground (a fence, a bush) stands
  at its real distance and the camera joins it, instead of being smeared over the plain.
- **Colours are measured, not chosen.** The render is matched to the photo at the frame where both show the same
  thing; the match then holds for the whole flight. The settings for grounds, water and air only say where the
  match must not apply.
- **Trails fade before the photo.** Dots on the ground help the flight, and must be gone when the photo arrives.

`examples/landing/` holds an invented scenario and its marks file.

## From space to the ground, and from one place to the next

Two views from above need no Blender: every frame is computed by casting rays on the sphere, each pixel taking the
satellite image that suits its scale (`atelier/terrain/orbit_view.py`).

```bash
atelier satellite_tiles earth 37.75 14.99 --globe          # the whole Earth and ten windows around a place: data/earth/
atelier satellite_tiles town 37.50 15.09 --levels 9 14      # the fine windows around another place
atelier space_dive arrival --trial 0,110,220,329            # a sheet of four frames, to judge the light
atelier space_dive arrival                                  # visuals/sequences/arrival/0000.jpg …
atelier satellite_flight hop                                # from one place to the next, the route drawn as it goes
```

- **`space_dive`** starts with the Earth whole, slides above the place while coming down, and ends straight above
  it, north up, a few tens of kilometres high. **`satellite_flight`** climbs above a place, follows the route in
  dashes and comes down on the next one. Their settings are the `"dive"` and `"flight"` objects of a scenario in
  `work/scenes/`; each help lists them, and `examples/from_space/` holds a sample.
- **The light is a place on the Earth.** `"sun"` is where the sun is overhead: its longitude sets the hour (15
  degrees to the west of the place per hour of afternoon), its latitude the season.
- **Joining a 3D scene without a cut.** Render the first frame of the scene from straight above, north up, and give
  it as `"view"` with the width of ground it shows: it comes to lie on the satellite image over the last frames, and
  the tint of the flight joins it first. End the dive at the altitude from which 40 degrees show that width
  (width / 0.728). The picture only comes in when the frame is fine enough to show it: judge the join on a frame of
  full size, not on a small trial.
- **Clouds.** A `clouds.jpg` in the folder of the whole Earth (any map of the clouds of the Earth, longitude from
  -180 to 180, latitude from 90 to -90) adds real clouds and their shadow, thinned over the place.
- **Credits.** The tiles are Sentinel-2 cloudless by EOX (CC BY 4.0) and NASA Blue Marble; `satellite_tiles` writes
  the credits to reproduce next to the images. See [data.md](data.md).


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
