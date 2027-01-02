# Data

The `data/` folder is not in the repository: it weighs several gigabytes and its files have their own licences.
Atelier looks for it at the root of the repository, or where the `ATELIER_DATA` variable points. `atelier doctor`
says what is present. The engine, the basic themes and the tests do not need it; maps, 3D and depth transitions do.

| Folder | Used for | Source | Licence |
|---|---|---|---|
| `coastlines/ne_10m_land.*` | route maps (`sea_chart`, `light_map`, `itinerary`) | [Natural Earth](https://www.naturalearthdata.com/downloads/10m-physical-vectors/), "Land", 1:10m | public domain |
| `figures/` | animated map figures (cart, longship, sledge) | drawn silhouettes, vectorized by `figures` then animated in Blender | project's own |
| `depth/` | depth transitions (`transitions.Through`) | [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) | Apache 2.0 |
| `materials/`, `skies/` | materials and skies of 3D scenes | [Poly Haven](https://polyhaven.com), via `atelier tool materials NAME… sky:NAME…` | CC0 |
| `clouds/` | volumetric sea of clouds; cumulus models and the veil of a plume | made by `atelier tool clouds`; by `blender/clouds/cloud_models.py` | — |
| `models/` | trees, rocks and palms scattered over a 3D landscape (`models/NAME/NAME.gltf`, `models/palms/`) | [Poly Haven](https://polyhaven.com) models, via `atelier tool materials model:NAME…`; lightened by `blender/simulation/lighten_model.py` | CC0 |
| `bricks/tex/` | faces and clothes of the brick figurines | drawn by `blender/bricks/figurine_textures.py` and `tiger_texture.py` | project's own |
| `<region>/` | elevation, satellite image, trails of a 3D journey | see below | see below |

A material is a folder `materials/NAME/` with `colour.jpg`, `normal.jpg`, `roughness.jpg` and `height.jpg`; a sky is
a file `skies/NAME.hdr`. The Blender scripts read all these folders by name.

Smoke, dust and fire simulations (`blender/simulation/gas_simulation.py`) are large and belong to a film: keep them
in the film folder, or in a folder of `data/`, and name them in the scenario. Ground images other than Sentinel-2,
such as Sentinel-2 cloudless mosaics by [EOX](https://s2maps.eu), have their own credit line to reproduce.

## Data of a region

A region is a folder of `data/` described by its `region.json` (see `atelier/terrain/region.py`). What is
downloaded into it:

| File | Source | Credit to give |
|---|---|---|
| elevation tiles (`Copernicus_DSM_COG_10_*.tif`) | [Copernicus DEM GLO-30](https://registry.opendata.aws/copernicus-dem/), no account | © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA |
| ground image (`TCI.tif`) | [Sentinel-2 L2A](https://registry.opendata.aws/sentinel-2-l2a-cogs/), no account | "contains modified Copernicus Sentinel data [year]" |
| views from above (`data/NAME/n05.jpg` …, `globe.jpg`) | `atelier satellite_tiles NAME LAT LON --globe`: the WMTS of [EOX](https://s2maps.eu) (tiles.maps.eox.at), no account | "Sentinel-2 cloudless - https://s2maps.eu by EOX IT Services GmbH (Contains modified Copernicus Sentinel data 2016)", CC BY 4.0; Blue Marble: NASA Earth Observatory |
| roads, trails, rivers, place names (`osm.json`, `trails.json`, `names.json`) | [OpenStreetMap](https://www.openstreetmap.org/copyright) through the Overpass API | © OpenStreetMap contributors, ODbL licence |
| road routes (`work/routes/NAME.json` in the film folder, `osrm.json` of a road) | the [OSRM](https://project-osrm.org) demo server | same as OpenStreetMap |

What the tools then compute in the same folder:

| File | Made by | Content |
|---|---|---|
| `elevation.npy`, `frame.json` | `atelier elevation` (a massif), `atelier road` (a road) | altitudes in metres, and their frame in metres from the origin of the region |
| `sat.jpg` | the same | the ground image in that frame |
| `trace.json` | `atelier elevation` | the trail of the journey, day by day, its stages and summits |
| `road.json`, `wide.json` | `atelier road`, `atelier road_wide` | the course of a road, then the same widened to the scale of its vehicle |
| `rivers.json`, `water.png` | `atelier rivers` | the rivers laid along the road, and the mask of their water |
| `topo.jpg`, `topo.json` | `atelier topo_map`, `atelier road_map` | the map draped on the terrain, and its frame in km |

Pick a cloud-free Sentinel-2 image, in the dry season; note the scene used in a `README.md` in the region's
folder. A film shown publicly must carry these credits.

## Fonts

`atelier/fonts/` holds Cinzel, Cinzel Decorative, Cormorant Garamond and Noto Sans Runic, under the SIL Open Font
License 1.1: see `atelier/fonts/LICENSE.md`. Several themes also use fonts shipped with macOS (Avenir Next, DIN
Condensed, Arial Rounded…), which are not redistributed here.

## What the repository never contains

No photos, no videos, no music: a film stays in its own folder, outside the repository. The montages in
`examples/` name files whose images are not provided.
