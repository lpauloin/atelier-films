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
`follow_bus.json` is not a scenario but a plan for `atelier follow_vehicle`: a coach on an invented road at the bottom of
a valley of the same massif, followed from sixteen metres, then the climb that reveals the range.

```bash
atelier tool materials gravelly_sand
atelier follow_vehicle "$ATELIER/examples/landscape/follow_bus.json" work/scenes/follow_bus.json
atelier --direct terrain_render terrain/landscape.py work/scenes/follow_bus.json work/3d/follow_bus --step 10 --size 960 540 --samples 16
```

For the same road at night, put a `"pickup"` in the place of the bus with `"lights": {"headlights": 2.6, "brakes": [[0, 0.3]]}`,
a `"dirt"` surface, a `"dust"` key and a photographed night sky with `"stars"`.

The other keys of the scenario (water, lava, plume, inserts, town, prints…) are listed in the docstring of the script.
