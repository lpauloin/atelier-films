# A landscape seen from close

`ridge_flight.json` is a scenario for `blender/terrain/landscape.py` on the sample massif of `examples/regions/annapurna`
(its elevation and ground image are made by `atelier elevation --region annapurna`; see [docs/data.md](../../docs/data.md)
for the sources and their credits). Nothing in it is a real trip: a flight along a ridge, with the fine relief and the
pebbles near the camera, one ground material, a name traced on the ground, letters on posts, a flight of birds and a
layer of clouds.

From a film folder:

```bash
atelier ground_writing visuals/made/name.png "HIGH CAMP" "3 700 m"
atelier --direct terrain_render terrain/landscape.py "$ATELIER/examples/landscape/ridge_flight.json" work/3d/ridge --step 10 --size 960 540 --samples 16
atelier steadiness work/3d/ridge
```

`$ATELIER` stands for the root of this repository. `--step 10` renders one frame out of ten: look at them before
rendering the 260 frames. The material `aerial_rocks_02` comes from Poly Haven (CC0): `atelier tool materials aerial_rocks_02`.
The other keys of the scenario (water, lava, plume, inserts, town, prints…) are listed in the docstring of the script.
