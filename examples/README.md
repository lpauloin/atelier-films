# Examples: complete montages

These are the montages of films made with Atelier. They are meant to be read; they do not run as they are: the
photos, videos and music are not provided, and the file names are those of the original films. The titles and
captions are in the language of each film.

For a montage that runs right away: `atelier demo trial`, then the montages in `tests/montages/`.

| File | Film | What to take from it |
|---|---|---|
| `story_spitsbergen.py` | dark Nordic tale (theme `dark_epic`) | story told in title cards, cut-out heroes, nautical map with animated figures |
| `story_madagascar.py` | report and collages (themes `printed_cloth`, `cloth_motifs`) | painted title cards, mosaic of portraits, animated road; `verify_madagascar.py`: a check written for one film |
| `story_lofoten.py`, `story_south_africa.py` | trips in wide format | split screens, bursts on the beats |
| `story_trains.py` | model railway layout | stabilised videos, keyed-in scenery, dioramas |
| `story_colombia.py` | trip among friends (theme `bright`) | short shots, four pieces of music in blocks, paper map |
| `story_cappadocia.py` | theme `ivory_cartouche`, place names in two languages | dotted route, refrain, walls of portraits |
| `vietnam/story.py` | the most accomplished in two dimensions (`lacquer_silk`, `painted_poster`, `popup_paper`) | durations in seconds converted to beats, book pages in 3D, embroidered map; `trial_A`, `trial_B`, `trial_C`: three different takes on the same trip |
| `nepal/journey.py` | a single journey in 3D (theme `bare`) | flights over real relief between photos standing in the landscape, transitions through depth, gags; `scenes/`: camera scenarios and render scripts; `checks/`: review; `colours.py`: colour grading tuned photo by photo; the region is `annapurna` (`regions/`): run its scripts with `ATELIER_REGION=annapurna` |
| `style_trial.py` | — | test sheet for a theme before starting the montage |
| `maps/`, `regions/` | — | sample trips for the map views (`painted_cappadocia.py` is the painting of one of them: what is drawn on the map, stage by stage); sample regions for the terrain tools: a massif and two roads, each with its `region.json` and its map settings, to copy into `data/<region>/` (see [docs/maps-and-3d.md](../docs/maps-and-3d.md)) |
| `landscape/` | — | an invented scenario for the landscape seen from close (`blender/terrain/landscape.py`) on the sample massif: fine relief, a material, a name traced on the ground, letters on posts, birds, clouds; and a plan for a coach followed on its road until the range appears (`atelier follow_vehicle`) |
| `lava_pit/` | — | an invented scenario for the dive into a pit crater (`blender/terrain/lava_pit.py`): a profile drawn by hand, a hill beyond the rim, the camera tipping from the rim down to the lake of lava |
| `landing/` | — | an invented scenario and marks file for a 3D flight that lands on a real photo (`atelier viewpoint --marks`, `atelier season_tint`, `atelier photo_landing`) |
| `from_space/` | — | sample settings for a dive from space onto a place and a satellite flight to the next one (`atelier satellite_tiles`, `space_dive`, `satellite_flight`), on public landmarks |
| `ember/story.py` | — | an invented montage in the `ember` theme: transitions aimed at a point of the photos, a series held on one summit, a fall through photos taken at longer and longer focal lengths, the ember map, the mosaic by levels |
| `red_thread/` | — | an invented journey told by its route: `plan.py` lays out the film of the map (`atelier journey_map`), `story.py` the montage with its photos landing on the map, the corner marker and the table of the music |
| `openings_cappadocia.json` | — | per-photo settings of cave openings (`views/backlit_opening.py`); a film keeps its own as `openings.json` in its folder |
