# Blender scenes

The 3D scenes of Atelier. Each one is a standalone script run INSIDE Blender (`blender -b -P script.py -- …`): it
does not import the `atelier` package, since Blender has its own Python. A scene receives a JSON scenario written
by a montage or by a tool of the package, writes numbered frames, and a `Sequence` view of the montage replays them.

The folder is organized by what a scene shows, not by the film it was first made for.

## Layout

```
lib/            shared helpers, imported by the scenes (never run on their own)
terrain/        real terrain from elevation data (flown over high: real_terrain; seen from close, with water, trees,
                a town, a living volcano, roads and what grows beside them: landscape), mist, layered scale model,
                standing title
simulation/     smoke, dust and fire simulated once and kept as OpenVDB; light versions of heavy models
clouds/         cloud volumes (OpenVDB): cumulus models, the veil of a plume, a whole sky merged into two volumes
architecture/   suspension bridge, temples, rock gallery, corridor of prints
vehicles/       coach, pick-up, ferry and small boat at their real size, with lights, dust and wakes; an older bus seen
                from afar; brick car
bricks/         brick toolbox and brick scenes, figurines
paper/          paper studio, pop-up book, paper toys, cut-paper drawings
thread/         silk and thread workshop and its scenes
lanterns/       every lantern scene, whatever it is made of
light/          glass bubbles, balloon tunnel, photo in relief
nature/         rice paddy, savanna, railway track, prints on volcanic sand
maps/           relief maps, board game, animated map figures
```

A script that needs a module of another folder puts that folder on `sys.path` itself, with a path relative to its
own file: scripts can be run from anywhere. Module names are unique across `blender/` for that reason.

## Running a scene

A render loads the graphics card: it goes through the job queue, which runs one such job at a time and stops it
cleanly before the machine freezes (see `docs/rendering.md`).

```sh
cd my_film
atelier queue blender -b -P "$ATELIER/blender/terrain/real_terrain.py" -- work/scenes/flight.json work/3d/flight 0 240 1920 1080 22
```

`$ATELIER` stands for the root of this repository. Everything after `--` belongs to the script. Most scenes are not started by hand: the theme that uses them writes
the scenario and starts Blender in slices (`bricks.render`, `popup_paper.render`, `light_writing.render`,
`atelier niche_gallery`, `atelier tunnel`, `atelier night_render`), all through `atelier/scenes/blender_run.py`: one run at a
time in the job queue, slices that resume. A script name given to those functions is a path
relative to this folder, for example `"bricks/city.py"`.

Paths written in a scenario (photos, textures) are relative to the folder Blender is started from: start it from
the film folder. Data shared by all films (elevation, materials, skies) is read from `data/` at the root of the
repository, relative to the script. The terrain scenes have no default region: their scenario says `"data": "NAME"`,
the folder of `data/` that holds the elevation and the ground image.

`python tests/check_blender_refs.py` checks that every script named in the package, the examples and the
documentation exists, and that the scripts find the modules and the data folder they name. It does not start
Blender. `ATELIER_TEST_BLENDER=1 python -m pytest tests/test_blender_scenes.py` does: every scene is run once, small
(160 x 90, 2 samples, one frame), through the job queue, on the scenarios of `tests/blender_scenarios/`.

## Scenario conventions

The keys of a scenario are listed in the docstring of the script that reads it. There are four families of
command lines, each read by one function or one toolbox:

| Family | Arguments after `--` | Frames | Time unit |
|---|---|---|---|
| terrain, temples, bridge (`lib/bl_setup.py: frame_range_args`) | `scenario.json out/ start end W H samples [frame_step]` | `out/i0000.jpg` (`.png` when transparent); `FRAME n` printed after each | the frame; `"camera": [[frame, x, y, z, tx, ty, tz, focal], …]`, `"images": [n, …]` renders only those |
| bricks (`bricks/brick_toolbox.py`) | `scenario.json out_dir i0 i1 W H samples [--redo]` | `out_dir/0000.jpg`, i0 to i1 - 1 | seconds; `"fps"` (25), `"duration"` |
| paper and thread (`paper/paper_studio.py`) | `scenario.json out_dir i0 i1 W H [samples] [--redo]` | `out_dir/0000.jpg`, i0 to i1 - 1, every `"step"` | seconds; `"fps"` (30), `"cam": [[t, position, target, focal], …]`, `"dive": [t0, t1]` |
| light (`lib/bl_setup.py: frame_list_args`) | `scenario.json out_dir 0,1,2… W H samples`, with `--factory-startup` | `out_dir/0000.jpg` for the frames listed | the frame: the scenario holds one value per frame (`"cam"`…) |

- **Resuming.** Brick, paper and thread scenes skip a frame that is already on disk, unless `--redo` is given,
  and write each frame under a temporary name first (`lib/bl_render_loop.py`): a job can be cut into slices and
  restarted. The terrain scenes render exactly the range they are given: the launcher chooses the range
  (`atelier terrain_render` renders a range by slices and starts again at the first missing frame);
  `terrain/landscape.py` also skips a frame that is already there.
- **Same camera on both sides.** The camera of the scenario is the one the montage uses: this is what lets a real
  photo be laid, to the pixel, into a computed frame. Several scenes end with the camera diving into a photo until
  it fills the frame exactly.
- **Environment switches** of the brick scenes: `A_DRY=1` builds and animates without rendering (dry run),
  `A_FRESH=1` does not keep render data between frames, `B_DEN=cpu` denoises on the processor. Thread scenes:
  `THREAD_KEEP=0` does not keep render data between frames.
- The other scenes have no scenario and their own short argument list, given in the table below and at the top of
  each script.

## The scenes

Arguments are those after `--`. "imported" = not a scene on its own.

### lib/

| File | What it holds |
|---|---|
| `lib/bl_setup.py` | the arguments after `--` (two conventions), an empty Cycles scene on the graphics card, `linker` |
| `lib/bl_render_loop.py` | the frame loop that can be resumed: `pending_frames`, `render_frame` |
| `lib/bl_camera.py` | `new_camera`, `hermite_curve` (camera keys; tangents `mean`, `harmonic`, `flat` or `weighted`, speed kept at the ends or not), `motion_blur` (real camera motion blur) |
| `lib/bl_terrain.py` | a terrain of `data/`: `data_root` (`ATELIER_DATA`, or `data/` of the repository), `read_terrain`, `height_at`, `grid_mesh`; used by all the scenes built on elevation data |
| `lib/bl_materials.py` | node helpers: `node_of_type`, `material_node`, `new_node`, `emissive_principled` |
| `lib/bl_world.py` | `night_gradient_world`: the blue night shared by the balloon tunnel and the lantern field; `starry_night`: a photographed sky tinted for the night, with fine stars |
| `lib/bl_parts.py` | `Parts`: worn paint, boxes, tubes, turned solids, lofted skins, hung on a parent; node helpers `math_node`, `smooth_step`, `noise_node` (vehicles, roads, fences) |
| `lib/bl_easing.py` | `smootherstep` |
| `lib/frame_sheet.py` | plain Python, not Blender: pastes test frames side by side into one sheet |

The modules that run inside Blender carry the prefix `bl_`: a short name such as `camera` or `setup` could be hidden
by a function of a toolbox (`paper_studio.camera`) or by a module that comes with Blender's Python.

Only code that was identical in several scripts lives in `lib/`. Cycles settings (bounces, clamps, samples, colour
management) are per scene and stay in the scenes. Camera curves with other tangent rules, and materials with other
parameters, were left where they are on purpose.

### terrain/

| File | Scene | Arguments |
|---|---|---|
| `terrain/real_terrain.py` | a real mountain range from elevation data and a satellite photo; the camera flies over it; optional trail, mist, clouds, contour lines, draped map, photos on the slopes, standing letters, stacked towers, road and bus | `scenario.json out/ start end W H samples [frame_step]` |
| `terrain/landscape.py` | a real landscape seen from close: fine relief and pebbles, ground materials, water with a shore and waves, trees, palms and rocks by the thousand, a town, inserted islands, a volcano (lava flows that advance, a simulated plume, bombs), prints sliding down a slope, birds, letters on posts, text traced on the ground, cloud volumes; a road and its verges, vehicles at their real size, by day or at night | `scenario.json out/ start end W H samples [frame_step]`; a frame already there is skipped |
| `terrain/roadway.py` | imported by the landscape (`"road"`): the platform of a road cut into the fine relief, worn asphalt or a track | |
| `terrain/hollows.py` | imported (`"channel"`, `"pit"`): a winding arm of water between its banks, a steep crater in layers | |
| `terrain/roadside.py` | imported (`"roadside"`): where grass, trees, hedges, rocks and mangroves grow along the way, without ever standing in front of the camera; fence, power line | |
| `terrain/roadside_plants.py` | imported: dry tree, mangrove and tuft of grass built from scratch, and their instances | |
| `terrain/lava_pit.py` | a dive into a pit crater down to its lake of lava: a profile turned around its axis and carved (strata, gullies, scree), real rock materials, a lake that boils and throws drops, a column of gas | `scenario.json out/ start end W H samples [frame_step]` |
| `terrain/scale_model.py` | the same range as a white model of stacked cardboard sheets rising one by one, a red trail, towers for the scale | same |
| `terrain/standing_title.py` | the title alone in 3D gold under a real sky, transparent background, same camera as the terrain | `scenario.json out/ start end W H samples frame_step` (all required) |
| `terrain/mist.py` | imported: volumetric mist in the valleys (`"low_mist"` key) | |
| `terrain/tower_stack.py` | imported: a simplified lattice tower to stack, to give the scale | |

### simulation/

Made once, then placed by `terrain/landscape.py` (or, for the fire, by `nature/prints_on_sand.py`). They run on the processor.

| File | What it makes | Arguments |
|---|---|---|
| `simulation/gas_simulation.py` | smoke, dust or fire simulated with Mantaflow and kept as OpenVDB: a plume, a trail of dust, a fire, a Strombolian eruption, a Vulcanian explosion | `CACHE KIND [frames] [resolution] [wind]` |
| `simulation/flaming_title.py` | a title in flames on a black background, to add over another picture: the letters heat up, catch fire and keep burning; chosen letters can be volcano cones whose crater spits fire. On the graphics card for `render` | `bake CACHE TITLE [SUBTITLE] [options]`, then `render CACHE out/ start end W H samples TITLE [SUBTITLE] [options]` |
| `simulation/lighten_model.py` | light versions of glTF trees and rocks (`light.blend`), to scatter them by the thousand | `FOLDER tree:NAME[:triangles] rock:NAME[:triangles] …` |

### clouds/

They use the `openvdb` module that ships with Blender, and render nothing.

| File | What it makes | Arguments |
|---|---|---|
| `clouds/cloud_models.py` | five cumulus models and the veil of a volcanic plume, as OpenVDB volumes | `cumulus FOLDER [number]` or `veil FOLDER` |
| `clouds/cloud_field.py` | all the cumulus of one scenario merged into two volumes, near and far | `SCENARIO.json NAME FOLDER [near_voxel_m] [far_voxel_m]` |
| `clouds/cloud_tops.py` | the cumulus models seen from above (thickness, altitude of the top), for pictures drawn in 2D | `FOLDER` |

### architecture/

| File | Scene | Arguments |
|---|---|---|
| `architecture/suspension_bridge.py` | a suspension bridge with prayer flags on a transparent background; the photo prints hop across it | `scenario.json out/ start end W H samples [frame_step]` |
| `architecture/temple.py` | the temple in the sky, stylised: a staircase above a sea of clouds, prayer wheels that carry the photos, a door onto the photo of the mountain | same |
| `architecture/temple_realistic.py` | the same temple with scanned materials, a computed dawn sky and volumetric clouds | same |
| `architecture/niche_gallery.py` | a rock face with carved niches, portraits at the back; tracking shot by lamplight, then into the last niche | `prepared_dir out_dir frames W H [test frames]` (run by `atelier/themes/niche_gallery.py`) |
| `architecture/print_corridor.py` | the camera rushes down a corridor of prints and stops full frame on the last one | `textures_dir out_dir frames W H` (run by `atelier tunnel`) |

### vehicles/

| File | Scene | Arguments |
|---|---|---|
| `vehicles/bus.py` | imported by `real_terrain.py`: an old bus with luggage on the roof, to be seen from afar | |
| `vehicles/fleet.py` | imported by `landscape.py` (`"vehicles"`): builds the vehicles of a scenario and moves them; the keys of each kind are in its docstring | |
| `vehicles/ride.py` | imported, plain Python: wheels on the road, hull on the swell | |
| `vehicles/coach.py`, `vehicles/coach_body.py` | imported: a small coach of 7.73 m; its shape and the paint drawn on it, in plain numpy | |
| `vehicles/pickup.py` | imported: an old double-cab pick-up, people in its bed if the scenario says so | |
| `vehicles/ferry.py`, `vehicles/small_boat.py` | imported: a lake ferry with two decks, an open boat with an outboard motor | |
| `vehicles/passengers.py` | imported: the people on board, silhouettes seen from afar or figures built joint by joint | |
| `vehicles/vehicle_lights.py` | imported: headlights, tail lights that brighten, the camera and the flash of somebody who follows | |
| `vehicles/dust_and_wake.py` | imported: the dust behind a vehicle on a track, the foam behind a boat | |
| `vehicles/brick_car_street.py` | the brick convertible drives down a brick street and stops framed like the real car | brick arguments |
| `vehicles/brick_car_profile.py` | the brick convertible alone, in profile, on a transparent background (one frame) | brick arguments |

### bricks/

| File | Scene | Arguments |
|---|---|---|
| `bricks/brick_toolbox.py` | imported: bricks, plates, plastic, lights, camera, the render loop; reads the command line | |
| `bricks/convertible.py` | imported: the red retro convertible built of bricks | |
| `bricks/brick_objects.py`, `bricks/brick_objects_more.py` | imported: small brick objects (plane, castle, gift, sailboat, suitcase…) | |
| `bricks/figurines.py` | imported: the two round figurines and the red thread | |
| `bricks/figurine_textures.py`, `bricks/tiger_texture.py` | plain Python: draw the faces and clothes of the figurines into `data/bricks/tex/` | none |
| `bricks/mosaic.py` | the photo is born as a mosaic of studded pieces, then becomes the photo | brick arguments |
| `bricks/balloon_arch.py` | a balloon arch built brick by brick exactly over the photo | brick arguments |
| `bricks/title.py` | a title built of bricks on a base plate | brick arguments |
| `bricks/title_with_car.py` | the convertible crosses the plate, its thread writes the names, the bricks fill them | brick arguments |
| `bricks/city.py` | the city that builds itself, district by district, until a panel of studs becomes the photo | brick arguments |
| `bricks/city_with_figurines.py` | the same city with the figurines in the car and the thread that draws before the bricks; it patches the text of `city.py` | brick arguments |
| `bricks/display_cases.py` | collector's display cases with cut-out silhouettes; the camera travels along them | brick arguments |
| `bricks/display_cabinet.py` | a giant cabinet: the thread traces each compartment, the bricks build it, a cut-out photo lands in it | brick arguments |
| `bricks/fans.py` | two fans of photos open on brick bases | brick arguments |
| `bricks/figurine_photo.py` | a real photo full frame, whose colours spill out as bricks | brick arguments |
| `bricks/speech_objects.py` | a video stays sharp in a brick frame; each thing said is traced by the thread then built | brick arguments |
| `bricks/thread_to_bricks.py` | thread sculptures that the bricks fill from bottom to top; runs `sea_crossing.py` for the `"journey"` key | brick arguments |
| `bricks/sea_crossing.py` | executed inside `thread_to_bricks.py`: a brick road laid over the sea in front of the car | |
| `bricks/tiger_surprise.py` | a tornado of bricks turns into a baby tiger in the back seat | brick arguments |
| `bricks/scenarios/` | two sample scenarios for `thread_to_bricks.py` | |

### paper/

| File | Scene | Arguments |
|---|---|---|
| `paper/paper_studio.py` | imported: Cycles render, paper materials, cut pieces, lights, the camera that dives into a photo | |
| `paper/popup_book.py` | a real pop-up book: leaves turn, V-folds rise, a map unfolds | paper arguments |
| `paper/paper_toys.py` | four paper toys chosen by `"mode"`: accordion, flaps, wheel, flip book | paper arguments |
| `paper/cutout_drawings.py` | imported by the montage, in the package's Python (shapely): the cut-paper drawings exported to `popup_book.py` | |

### thread/

| File | Scene | Arguments |
|---|---|---|
| `thread/thread_workshop.py` | imported: silk cord, printed silk, cut paper, tassels, render with real motion blur; built on the paper studio | |
| `thread/thread_writing.py` | a silk thread writes a text on a cloth, or tightens into a knot | paper arguments |
| `thread/thread_sculpture.py` | hundreds of threads draw a volume on a loom, then weave the photo | paper arguments |
| `thread/thread_flight.py` | the thread flies through cut-out clouds and catches the photos; the camera follows | paper arguments |
| `thread/silk_fans.py` | silk fans whose blades carry photos | paper arguments |
| `thread/paper_tunnel_box.py` | a tunnel box of pierced paper layers; the camera passes through to the photo at the back | paper arguments |

### lanterns/

| File | Scene | Arguments |
|---|---|---|
| `lanterns/river_lanterns.py` | lanterns with portraits on a river at night; the camera pulls back until everyone is there | `out_dir W H start end total samples sky.png portrait…` |
| `lanterns/lantern_field.py` | a field of paper lanterns at night with floating photos | light arguments |
| `lanterns/pleated_lanterns.py` | pleated paper lanterns unfold, light up and rise above dark water | paper arguments |
| `lanterns/revolving_lantern.py` | a faceted revolving lantern, each facet a printed paper lit from inside | paper arguments |
| `lanterns/brick_lanterns.py` | lanterns of translucent bricks at their exact place in the photo | brick arguments |
| `lanterns/brick_lantern_garland.py` | a garland of brick lanterns above a sea of bricks, a photo in each | brick arguments |

### light/

| File | Scene | Arguments |
|---|---|---|
| `light/glass_bubbles.py` | large glass spheres above the water at night, a frozen moment in volume inside each | light arguments |
| `light/balloon_tunnel.py` | a tunnel of balloon arches at night, a cut-out group under each arch | light arguments |
| `light/photo_relief.py` | a photo projected onto 3D surfaces and seen by a moving camera; optional frozen confetti | light arguments |

### nature/

| File | Scene | Arguments |
|---|---|---|
| `nature/rice_paddy.py` | a rice paddy at sunset whose flooded plots reflect photos; the camera rises to the central plot | `out_dir W H start end total samples central_photo photo…` |
| `nature/prints_on_sand.py` | photo prints thrown on black volcanic sand under a low sun: they fall, raise dust, gather a veil of it; a crack of lava runs between them and lights them; one of them may burn (a fire simulation follows the front) | `scenario.json out/ start end W H samples [frame_step]` |
| `nature/savanna.py` | a savanna at sunrise, tracking shot at grass level up to the title | `W H i0 i1 out_dir [step]`; reads the cut-out animals in `tex/` next to the script |
| `nature/railway_track.py` | a railway track seen side-on, scrolling with motion blur, transparent | `i0 i1 [W H]`; writes `track/` next to the script (the folder must exist), reads its ground textures in `tex/` there |

### maps/

| File | Scene | Arguments |
|---|---|---|
| `maps/toy_island_map.py` | a toy relief map of an archipelago; a boat or a hiker moves from stage to stage (places written in the script, coasts in `toy_island_map_coasts.json`) | `i0 i1 [W H]`; writes `map/` next to the script (the folder must exist when `i0` is 1) |
| `maps/route_overview_map.py` | a continent seen from above, a route between cities, then a dive that joins the first frame of the island map (data in `route_overview_map.json`) | `i0 i1`; writes `europe/` next to the script (the folder must exist when `i0` is 1) |
| `maps/board_game.py` | a board game as a real object: painted board, pawns, a die; fixed view | `game.json out_dir W H first last [samples]` |
| `maps/figures.py` | a vector silhouette becomes a mesh with a skeleton, rendered as a loop of transparent frames (prepared by `atelier figures`) | `figure.json` |

## Writing a new scene

- Put it in the folder of what it shows, with an English name that says what one sees. No film name.
- Start it with a docstring: what the scene shows, the usage line, the scenario keys.
- Read the command line with `lib/bl_setup.py`, or start from a toolbox (`brick_toolbox`, `paper_studio`,
  `thread_workshop`) with `from … import *` after the `sys.path.insert` of its folder.
- Keep the Cycles settings in the scene. Move code to `lib/` only when it is identical in two scenes.
- Run `python tests/check_blender_refs.py` and add a line to the tables above.
- Give it a smoke run: a small scenario in `tests/blender_scenarios/` (written by `make_scenarios.py` there) and a
  line in the table of `tests/test_blender_scenes.py`.
