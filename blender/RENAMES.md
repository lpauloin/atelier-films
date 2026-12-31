# Old names -> new names

`blender/` used to be organized by film (`annapurna/`, `fil_briques/`, `viet_*`, `brique_b_*`, `fil_a_*`,
`temps_c_*`). It is now organized by function. A film made before the reorganization still names the old files:
this table says what to write instead. Paths are relative to `blender/`.

`python tests/check_blender_refs.py` reads this table: it reports any old name still written in the package, the
examples, the tests or the documentation.

## Files

| Old path | New path |
|---|---|
| `annapurna/brume_bl.py` | `terrain/mist.py` |
| `annapurna/bus_bl.py` | `vehicles/bus.py` |
| `annapurna/echelle_bl.py` | `terrain/scale_model.py` |
| `annapurna/massif_bl.py` | `terrain/real_terrain.py` |
| `annapurna/optique_bl.py` | `lib/bl_camera.py` |
| `annapurna/pont_bl.py` | `architecture/suspension_bridge.py` |
| `annapurna/temple2_bl.py` | `architecture/temple_realistic.py` |
| `annapurna/temple_bl.py` | `architecture/temple.py` |
| `annapurna/titre_bl.py` | `terrain/standing_title.py` |
| `annapurna/tour_bl.py` | `terrain/tower_stack.py` |
| `brique_b_arche_bl.py` | `bricks/balloon_arch.py` |
| `brique_b_cabriolet_bl.py` | `bricks/convertible.py` |
| `brique_b_commun_bl.py` | `bricks/brick_toolbox.py` |
| `brique_b_lampions_bl.py` | `lanterns/brick_lanterns.py` |
| `brique_b_mosaique_bl.py` | `bricks/mosaic.py` |
| `brique_b_objets_bl.py` | `bricks/brick_objects.py` |
| `brique_b_profil_bl.py` | `vehicles/brick_car_profile.py` |
| `brique_b_titre_bl.py` | `bricks/title.py` |
| `brique_b_ville_bl.py` | `bricks/city.py` |
| `brique_b_vitrines_bl.py` | `bricks/display_cases.py` |
| `brique_b_voiture_bl.py` | `vehicles/brick_car_street.py` |
| `figures.py` | `maps/figures.py` |
| `fil_a_boite_bl.py` | `thread/paper_tunnel_box.py` |
| `fil_a_commun_bl.py` | `thread/thread_workshop.py` |
| `fil_a_ecrit_bl.py` | `thread/thread_writing.py` |
| `fil_a_eventails_bl.py` | `thread/silk_fans.py` |
| `fil_a_lampions_bl.py` | `lanterns/pleated_lanterns.py` |
| `fil_a_lanterne_bl.py` | `lanterns/revolving_lantern.py` |
| `fil_a_sculpte_bl.py` | `thread/thread_sculpture.py` |
| `fil_a_vol_bl.py` | `thread/thread_flight.py` |
| `fil_briques/colle.py` | `lib/frame_sheet.py` |
| `fil_briques/eventails_bl.py` | `bricks/fans.py` |
| `fil_briques/figphoto_bl.py` | `bricks/figurine_photo.py` |
| `fil_briques/figurines_bl.py` | `bricks/figurines.py` |
| `fil_briques/lampions_bl.py` | `lanterns/brick_lantern_garland.py` |
| `fil_briques/objets2.py` | `bricks/brick_objects_more.py` |
| `fil_briques/scenarios/t_coccinelle.json` | `bricks/scenarios/thread_to_bricks_beetle.json` |
| `fil_briques/scenarios/t_traversee.json` | `bricks/scenarios/thread_to_bricks_crossing.json` |
| `fil_briques/surprise_bl.py` | `bricks/tiger_surprise.py` |
| `fil_briques/temoins_bl.py` | `bricks/display_cabinet.py` |
| `fil_briques/textures.py` | `bricks/figurine_textures.py` |
| `fil_briques/tigre_tex.py` | `bricks/tiger_texture.py` |
| `fil_briques/tisse_bl.py` | `bricks/thread_to_bricks.py` |
| `fil_briques/titre2_bl.py` | `bricks/title_with_car.py` |
| `fil_briques/traversee.py` | `bricks/sea_crossing.py` |
| `fil_briques/ville2_bl.py` | `bricks/city_with_figurines.py` |
| `fil_briques/voeux_bl.py` | `bricks/speech_objects.py` |
| `relief/carte.py` | `maps/toy_island_map.py` |
| `relief/cotes.json` | `maps/toy_island_map_coasts.json` |
| `relief/europe.json` | `maps/route_overview_map.json` |
| `relief/europe.py` | `maps/route_overview_map.py` |
| `roc_galerie_bl.py` | `architecture/niche_gallery.py` |
| `savane.py` | `nature/savanna.py` |
| `temps_c_ballons.py` | `light/balloon_tunnel.py` |
| `temps_c_bulles.py` | `light/glass_bubbles.py` |
| `temps_c_lampions.py` | `lanterns/lantern_field.py` |
| `temps_c_relief.py` | `light/photo_relief.py` |
| `tunnel_bl.py` | `architecture/print_corridor.py` |
| `viet_a_lanternes.py` | `lanterns/river_lanterns.py` |
| `viet_a_riziere.py` | `nature/rice_paddy.py` |
| `viet_b_oie.py` | `maps/board_game.py` |
| `viet_c_dessins.py` | `paper/cutout_drawings.py` |
| `viet_c_jeux_bl.py` | `paper/paper_toys.py` |
| `viet_c_livre_bl.py` | `paper/popup_book.py` |
| `viet_c_papier_bl.py` | `paper/paper_studio.py` |
| `voie.py` | `nature/railway_track.py` |

## What to change in an existing film

- **Commands and shell scripts**: `blender -b -P …/blender/annapurna/massif_bl.py` becomes
  `…/blender/terrain/real_terrain.py`, and so on with the table above. The arguments after `--` have not changed.
- **Script names given to a style** (`brique_b.rendre(name, script, …)`, `temps_c.rendre(name, script, …)`, the
  `(script, scenario, duration)` tuples of `viet_c.rendre`): they are paths relative to `blender/`, so
  `"viet_c_livre_bl.py"` becomes `"paper/popup_book.py"`, `"brique_b_ville_bl.py"` becomes `"bricks/city.py"`,
  `"temps_c_relief.py"` becomes `"light/photo_relief.py"`.
- **The cut-paper drawings**: `import viet_c_dessins as d` becomes `import cutout_drawings as d` (the style
  `viet_c` puts `blender/paper/` on the Python path, where it used to put `blender/`).
- **Lists for `atelier night_render`**: the `"script"` entries are paths, to be rewritten with the table.
- **Scenario files** have not changed: same keys, same units, same frame numbering.
- **Outputs written next to the script** by three scenes without a scenario (`nature/railway_track.py` ->
  `voie/`, `maps/toy_island_map.py` -> `carte/`, `maps/route_overview_map.py` -> `europe/`) keep their folder
  names, which the engine reads from the film folder (`<film>/blender/voie`, `<film>/blender/carte`…).

## Modules and functions

| Old | New |
|---|---|
| `from brique_b_commun_bl import *` | `from brick_toolbox import *` (folder `bricks/`) |
| `from brique_b_cabriolet_bl import …` | `from convertible import …` (folder `bricks/`) |
| `from brique_b_objets_bl import FORMES` | `from brick_objects import FORMES` |
| `from objets2 import FORMES` | `from brick_objects_more import FORMES` |
| `from figurines_bl import *` | `from figurines import *` |
| `from textures import O, K, TRAIT` | `from figurine_textures import O, K, TRAIT` |
| `from viet_c_papier_bl import *` | `from paper_studio import *` (folder `paper/`) |
| `from fil_a_commun_bl import *` | `from thread_workshop import *` (folder `thread/`) |
| `from brume_bl import brume` | `from mist import brume` (folder `terrain/`) |
| `from tour_bl import tour` | `from tower_stack import tour` (folder `terrain/`) |
| `from bus_bl import bus` | `from bus import bus` (folder `vehicles/`) |
| `from optique_bl import bouge` | `from bl_camera import motion_blur` (folder `lib/`) |

A script that imports a module of another folder puts that folder on `sys.path` first:
`sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../bricks")`.
