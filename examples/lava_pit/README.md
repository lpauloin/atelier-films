# A dive into a lava pit

`pit_dive.json` is a scenario for `blender/terrain/lava_pit.py`. The crater is invented: its `profile` is a section
drawn by hand (radius and height in metres, from far outside down to the bottom of the pit), turned around the axis and
carved by the script. The camera starts on the rim, looks at the far side, then tips into the pit and ends on the lava.

From a film folder:

```bash
atelier tool materials rock_face_03 dark_rock_02 aerial_rocks_02 sky:qwantani_dusk_2_puresky
atelier --direct terrain_render terrain/lava_pit.py "$ATELIER/examples/lava_pit/pit_dive.json" work/3d/pit --step 10 --size 960 540 --samples 16
```

`$ATELIER` stands for the root of this repository. `--step 10` renders one frame out of ten: look at them before
rendering the 210 frames. Add `"quality": 0.25` to the scenario for quick trials (coarser meshes). The materials and the
sky come from Poly Haven (CC0). To draw your own crater, change the profile and `rim_radius` (the radius at which the
profile crosses the rim), and move the camera keys with it; the other keys are listed in the docstring of the script.
