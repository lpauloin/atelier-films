# Factoring plan: organize by function, not by film

Working note. The code grew film by film: style modules and Blender folders carry film or country names and
re-implement the same views. This plan moves everything generic into functional modules and leaves only a
"theme" (palette, fonts, label shape, finishing, signature views) per look.

## Rules

- Every step is checked against reference frames (`tests/test_references.py`) rendered from trial montages on the
  demo film. A step that changes a frame is either a bug or an intended change that is looked at and re-recorded.
- Extraction first, renaming last, so each example and montage changes once.
- Old names stay importable (`atelier/compat.py` and aliases next to definitions).
- Module basenames must be unique across the package (`compat` maps flat names to modules).
- Film data (place lists, routes, framings) does not belong in library code: it goes to `examples/`.

## Target layout

```
atelier/
  core/         engine (views, text, light, transitions as separate modules), montage, photos, layers
  framing/      window, face_guard (one alert registry, per-theme profiles), subject
  compose/      paste (rotated paste + shadow), easing
  views/        full_frame, tall_scan, side_by_side, panorama, zoom_wall, tile_wall, prints, filmstrip,
                split_screen, face_mosaic, sequence, clip, page_sheet, freeze_print, portrait,
                elevation_profile, speech
  text/         glyphs, lettering, plates, held_label, casing
  textures/     noise, paper, stone, cloth, tiles, vignette
  transitions/  one module per family, registered in the engine
  grading/      looks, per_photo, enhance_cache
  maps/         projection, coastlines, route, map_camera, shading, map_labels, markers, osm_raster
                + thin variants: light_map, itinerary, sea_chart, painted_map, engraved_map,
                  embroidered_map, board_game_map, cutout_map, friends_map, relief_map, road_map, topo_map
  scenes3d/     launcher (Blender jobs in slices, resume, through the queue), scenario, camera_path
  terrain/      region, elevation, satellite, roads, rivers, flights, trails
  media/        ffmpeg, probe, audio, loudness, clip_frames
  sheets/       contact_sheet
  cache.py
  themes/       what is specific to a look
blender/
  lib/          setup, render_loop, camera, materials, world, easing
  terrain/ architecture/ vehicles/ bricks/ paper/ thread/ lanterns/ light/ nature/ maps/
```

## Themes (current style module -> functional name)

annapurna -> bare; tropique -> bright; saga -> dark_epic; banquise -> white_page; grimoire -> parchment;
brousse + lamba -> printed_cloth; roc + tuf -> carved_stone; mini -> illuminated; pote -> colour_plates;
kapa -> ivory_cartouche; viet_a -> lacquer_silk; viet_b -> painted_poster; viet_c -> popup_paper;
fil_a -> thread; brique_b -> bricks; temps_c -> light_writing; fil_briques -> (dissolves into views).

## Blender scenes (done)

`blender/` is organized by function: lib/ terrain/ architecture/ vehicles/ bricks/ paper/ thread/ lanterns/ light/
nature/ maps/. The layout and one line per scene are in blender/README.md, the table old path -> new path in
blender/RENAMES.md, and `python dev/check_blender_refs.py` checks that every reference points to an existing file.
lib/ holds setup, render_loop, camera, materials, world and easing (only code that was identical in several scripts).

## Duplicate families found (where the code is today)

| Family | Members | Similarity |
|---|---|---|
| Enhanced-photo disk cache | roc._mieux, tuf._mieux, mini._mieux, pote._mieux_b, kapa._mieux | identical |
| Small helpers | maj (roc = tuf); cad (roc = tuf ~ mini._fit); fen (kapa = pote); LL (kapa, pote, viet_b); rapport, doux (viet_c = temps_c) | identical |
| Face-cut check + ALERTES | pote.garde, kapa.garde/boites, viet_a._alerte, viet_b.plein, roc.visages_coupes, viet_c.controle, brousse.sujet/coupe | same algorithm, different margins |
| Full frame, clamped zoom/pan/tilt | tropique.Plein, mini.Plein, kapa.Vue.cadrage, viet_a.Vue (roc.Vue, tuf.Vue, pote.Vu subclass tropique) | identical camera |
| Full frame, soft centre | banquise.Plein, grimoire.Plein, saga.Plein (+ beat punch, letterbox) | same algorithm |
| Full frame, window model | viet_c.Tirage, brique_b.Plein, temps_c.Plein, fil_a.Tirage | same algorithm, thresholds differ |
| Image-sequence replay | annapurna.Suite, viet_a.Suite, viet_c.Suite, brique_b.Suite, temps_c.Suite, tropique.Sequence, fil_briques.Morceau, engine CarteRelief | same algorithm; index rounding and `_4k` rule differ |
| Blender launch in slices | brique_b.rendre, temps_c.rendre, viet_c.rendre, roc_galerie.preparer, terrain/nuit3d, terrain/tunnel, shell scripts in examples | same job, 3 conventions |
| Bordered print, rotated, soft shadow | tropique._tirage, kapa._tirage, pote.Refrain, viet_b.tirage/carte/ombre_portee, brousse._tirage, lamba.poser/tirage, fil_a._carte, core gags.tirage/pose, passages.poser | same paste block ~15 times |
| Page views | banquise vs grimoire: Fiche, Pose, Titre, poser, mot | same skeleton |
| Place labels | mini._plaque, kapa.etq, roc.tablette, viet_a.plaque, viet_b.billet, brique_b.etiquette, pote.etiq, brousse._etiq, viet_c/fil_a.etiquette, temps_c.ecrit | shared pipeline, art differs |
| Label held over several shots | kapa.lieu, viet_a.lieu, viet_b.suite | same algorithm |
| Text rasterising | annapurna._mot/poser, pote._glyphes, mini.pil_texte, viet_b.lettrage, temps_c._mot, brousse.texte_st, lamba.peint, carte_routiere.ecrire, effets.texte_masque | same idea, 9 caches |
| Clip extraction | saga.Film ~ tropique.Film, fil_a.Film, brique_b._extraire, temps_c.Extrait, brousse.Vid, engine Video | two identical |
| ffmpeg / probe / PCM decode / loudness | ~30 raw subprocess calls in 24 files; ebur128 parsed three times | same idea |
| Contact sheets | montage.planche, tri/planches, feuilles, resume*, revue, controle/_common, tri/contact, son/_common | same idea |
| Camera curves | 7 copies of `courbe` (Blender terrain scripts, terrain/trajet, examples), hermite, chemin, cles | near copies; tangent rules differ |
| Blender setup / render loop / materials / world | args + Cycles block in 22 scripts; the balloon tunnel = the lantern field for 70 lines (now in blender/lib) | identical except per-scene values |
| Map code | shapefile parser twice; projections in 8 places; route drawing in 6; labels in 6 | see maps/ above |

## Order of work

0. Trial montages and references for every style; references at 160x90; a Blender smoke frame per scene.
1. Exact duplicates to shared modules (old names re-exported). Check: references + same syntax tree.
2. maps/coastlines + maps/projection; remove the saga import from the sea chart.
3. blender/lib: setup and render loop, scene by scene, per-scene values as arguments.
4. views/page_sheet (white_page, parchment).
5. compose/paste.
6. views/full_frame with three camera strategies.
7. views/sequence and scenes3d/launcher.
8. text/plates, held_label, glyphs.
9. media/* and sheets/* (merge the three helper files written during the tool rewrite).
10. Rest of maps/; film data to examples/.
11. Rename themes and Blender folders; alias table; docs.

## Do not merge blindly

- `lisse` in the engine is smoothstep; `lisse` in the Blender commons is smootherstep (the styles' `doux`);
  `viet_b.doux(a, b, x)` has another signature.
- Face guards: hair margins and minimum face area differ per theme. Share the function, keep the profiles.
- Camera curves: tangent rules differ between terrain, layered model and temple scripts. Merging changes flights.
- Sequences: frame index is floor, round or +0.5 depending on the copy; the `_4k` folder is required, optional or
  ignored. Keep each as an option.
- Window views: pre-downscale thresholds (0.7, 0.6, 0.75) change resampling.
- Noise generators: argument order and seeds define every texture. Wrap them, do not rewrite.
- Cycles settings: bounces and clamps are per scene.
- Titles and walls: same name, different views. Share helpers only.
- Launchers wait and retry differently: unifying them is a behaviour change to decide on purpose.

## Second pass on maps: the map classes still inside styles

Shared modules now exist in `atelier/maps/` (projection, coastlines, route_line, map_labels, markers, shading,
osm_raster). What each style map would call, and what blocks a blind merge:

| Class | Would call | Caveat |
|---|---|---|
| viet_a.Carte / CarteSoie | Equirectangular (map and magnifier) and inverse; coastlines.rings; route lengths, point_at | land mask shift 4 not 3; legs are Bezier; stitches need a phase and whole period; relief is a sum over points |
| viet_b.peindre_plateau | Equirectangular, inverse; coastlines rings, land_mask, band; shading.tint; route lengths, point_at | coast distance unscaled; route is Catmull-Rom; no reference frames |
| roc.CarteGravee | Equirectangular(squeeze=0.783); View + matrix; route.cut; labels.beside; shading.hillshade | hillshade sign and clips differ; relief is a sum of Gaussians; float masks |
| mini.Carte | route.dashes (same as itinerary), route.stroke, markers.dot | hand-placed places, whole-pixel crop camera |
| kapa.Carte | — | copy of mini.Carte: factor inside mini first |
| kapa.Trajet | route lengths, dashes (2x), point_at, markers.dot | ancestor of itinerary.RouteMap: make it a variant |
| pote.CarteAmis | Equirectangular with squeeze; View; shading tint, hillshade; route.stroke; labels halo, beside; markers | percentile-normalised hillshade; sliding dashes |
| brousse.Route | View; route.cut; markers.dot, drop_shadow | per-leg dash period; name plates |

Still missing from the shared modules, used by two styles or more: a Catmull-Rom spline (mini, viet_b, kapa,
fil_a), a keyframed camera path with log zoom (roc, pote, mini, kapa), View.clamp, name plates, reveal-by-time mask.
