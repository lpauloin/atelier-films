# Commands

Run from the film folder. Options before the command: `--folder FILM`, `--montage MODULE`, `--direct` (skip the job queue).

| Command | What it does |
|---|---|
| `atelier demo NAME` | make a trial film from nothing (drawn photos, synthetic music) |
| `atelier new "Name"` | make an empty film from the template |
| `atelier index` | analyse the photos of `originaux/` (Apple Vision) and make contact sheets |
| `atelier rhythm` | tempo, beats and bars of each track of `musique/` |
| `atelier sheet` | one frame per shot, in `work/film_planche.jpg` |
| `atelier preview` | the film in 1280 x 720 |
| `atelier verify`, `atelier inspect` | check the montage |
| `atelier final` | the film in 4K then 1080p, resumable (`--size`, `--no-1080p`) |
| `atelier 4k`, `atelier 1080p` | the two steps of `final`, one at a time |
| `atelier matte LIST` | fine cutouts with BiRefNet |
| `atelier queue COMMAND…` | run any heavy command through the job queue and the watchdog |
| `atelier tools` | list every tool |
| `atelier tool NAME …` or `atelier NAME …` | run one; `--help` explains it |
| `atelier doctor` | what is installed, what is missing |

The French command names from before the translation still work (`apercu`, `planche`, `rythme`, `verifier`…).

## Tools by family

Each line is the first line of the tool's own documentation. Modules that are libraries (views, themes, shared helpers) are listed too: they have no command line.


### `atelier`

| Name | |
|---|---|
| `cli` | The `atelier` command: every tool, run for the film in the current folder. |
| `compat` | French names from before the translation: `import moteur`, `from saga import *`, `import projet`… |
| `demo` | A demo film made from nothing: drawn landscapes, synthetic music. |
| `paths` | Where Atelier's own files are (no side effect, no film needed). |
| `project` | The current film: one process works on one film. |

### `atelier.audio`

| Name | |
|---|---|
| `levels` | Measure the sound of a rendered film: level of each block of music, gap with the previous one, dips at the joins, final fade. |
| `lipsync` | Check that lips follow the voice in a mixed film: is the image of the film the one of the source at the same instant? |
| `loudness` | Measure the perceived loudness (LUFS) of each chapter of the film, without rendering anything. |
| `mix` | Remix the sound of a film that is already rendered, without redoing the image: the music of the montage, and voices on top. |
| `rhythm` | Find the tempo, the beats and the bars of each piece of music of the film, and the energy of each bar. |
| `voices` | Extract from the videos the sounds to be heard in the film (speech, song, piano, ambience), clean them and place them on the montage. |

### `atelier.checks`

| Name | |
|---|---|
| `compare` | Compare two renders of the same film frame by frame (the 4K and its preview) and report the spans that differ. |
| `cuts` | Show every transition of a rendered film: five frames around each change of shot, laid out in contact sheets. |
| `flicker` | Look for flashes and flicker in a rendered film: isolated spikes of light, and the most restless second. |
| `inspect` | Check the pacing of the montage: photos shown twice, same-shape shots in a row, shots too short or too long, music. |
| `proof_film` | Review a rendered film with fresh eyes: contact sheets of timed frames, and three lists - flickers, frozen spans, black frames. |
| `proof_sheet` | Build the review contact sheets of the montage: one image per shot (three for shots with effects), with time, duration and photo. |
| `sequences_check` | List the 3D sequences of the montage and flag those whose full-size version is missing or incomplete; run it before the 4K. |
| `shot_test` | Try every shot in 4K before rendering: three frames per shot (entry transition, middle, end) and the list of errors. |
| `verify` | Check the montage before rendering: photos and masks present, video clips long enough, faces fully on screen, durations. |
| `with_montage` | Run a tool on another montage than the film's own: `with_montage MODULE TOOL [arguments]`. |

### `atelier.compose`

| Name | |
|---|---|
| `easing` | Easing curves, 0 -> 1. |
| `paste` | Laying a print on a frame: a bordered photo, placed by a matrix, with a soft shadow behind it. |

### `atelier.core`

| Name | |
|---|---|
| `blends` | Two frames into one: a layer laid through its mask, and the transitions from a shot to the next. |
| `depth_views` | Views with real depth: an illustration whose foreground comes forward, a model railway in true layers. |
| `effects` | Ready-made effects, shared by all films. |
| `engine` | The engine: every frame of the film is a pure function of time. |
| `finishing` | The finish of every frame of the film: grain, black bars, and the cinema look. |
| `gags` | Funny moments, always with whole photo prints, never with cut-out people. |
| `inpaint` | Erase a subject by copying real pieces of the surrounding scenery. |
| `layers` | Prepare a photo in layers: background (subject erased), subject, mask; cropped and graded. |
| `lighting` | Light added to a frame: sun glow, dust in the air, bloom of the highlights, rays starting from the sun. |
| `montage` | The montage: lay the shots on the beats of the music, compute the frames, mix the sound. |
| `photo_views` | Views made of one photo: the camera moves over it, and the cut-out subject stands out from the background. |
| `photos` | The photos of a film: reading, gentle grading, framing on the subject, pasting, cut-outs. |
| `relief_view` | A relief map computed in Blender, replayed with a crisp layer of place names laid over it. |
| `screen_views` | Views that arrange the screen rather than show a picture: a plain colour, several views side by side, a burst. |
| `settings` | The settings of the engine, shared by the whole process: what a theme plugs in, and what every view reads. |
| `transitions` | Transitions that make use of what is INSIDE the photos. |
| `tweens` | The curves of a move, from 0 to 1: how a camera, a letter or a transition starts and stops. |
| `typeset` | Text drawn on a frame: fonts, letters that come in one by one, the label of a shot, place pins. |
| `video_views` | Views that play a video: an excerpt of a file of originaux/, or a passage prepared by `atelier tool clips`. |
| `view_keys` | The name a view class goes by in cache keys and in the checking tools. |

### `atelier.framing`

| Name | |
|---|---|
| `face_guard` | The face guard: does a framing cut a face? One test, one registry of alerts, one profile of margins per style. |
| `window` | The window of a photo that a frame shows. |

### `atelier.grading`

| Name | |
|---|---|
| `enhance_cache` | Disk cache of the enhanced photos: `atelier.image.enhance` is slow, each photo goes through it once per size. |

### `atelier.image`

| Name | |
|---|---|
| `enhance` | Rescue photos that are too dark, too bright, turned blue by the flash or soft, without hardening faces. |
| `extend` | Give its real pixels back to a photo that an AI has extended beyond its edges: only the added surround comes from the AI. |
| `film_look` | Give a computer-generated image a film look, against the "video game" feel. |
| `gilding` | Lay real gold letters on a 3D-rendered image, from the mask of these letters (gilding). |
| `grade` | Grade every photo of a film automatically: white balance, levels, shadows, local contrast, sharpness. |
| `lettering` | Build the 3D mesh of a title in engraved letters (V-cut, like a Roman inscription). |
| `panorama` | Stitch several overlapping photos into a single panorama, cropped so that no black border remains. |
| `plain_backdrop` | Draw a plain night background, without a single line: night-blue sky, warm haze on the horizon, blurred lights far away. |
| `sharpness` | Measure the real sharpness of every photo, on the face or the subject, and show the most blurred ones. |
| `split_visuals` | Cut every sheet of illustrations (separate drawings on a plain background) into PNG elements with a transparent background. |

### `atelier.maps`

| Name | |
|---|---|
| `coastlines` | The coastline of the world for every 2D map: reads the Natural Earth land polygons, picks those of a zone, draws the land. |
| `figures` | Prepares the animated figures of the sea map (cart, sledge, longship): turns their silhouettes into polygons and describes their skeletons for Blender |
| `itinerary` | Fixed travel map, easy to follow: a dot moves and draws the trip as a dotted line, day after day, with no camera move at all. |
| `light_map` | Light travel map for any country: real coastline, a track drawn from stage to stage, a camera that follows it. |
| `map_labels` | Names written on a map: the halo that keeps them readable over the drawing, the side of the dot they go to, names turned along a line. |
| `markers` | What is put on the line of a trip: the dot of a stop, a drawing or a cut-out photo riding at the tip of the track, their shadow. |
| `osm_raster` | OpenStreetMap drawn as a map image: sorts the objects into layers by their tags, turns them into pixels, draws lines and fills, picks the names. |
| `projection` | Map projections shared by every map: latitude and longitude to a plane, and a plane to the pixels of a frame. |
| `road_map` | Draw the road map laid on the terrain of the road: roads, rivers, lakes, towns, tints by altitude. |
| `route_line` | The line of a trip on a map: arcs between stops, lengths along the line, the part already travelled, dashes, sub-pixel strokes. |
| `sea_chart` | Old sea chart: real coastline, a red track pulled by an animated figure (a cart on land, a longship at sea, a sledge on the ice). |
| `shading` | The relief of a map: mountains drawn from ridge lines, light on the slopes, tints by altitude, contour lines. |
| `topo_map` | Draw the topographic map of a massif: contour lines, rivers, forests, glaciers, roads, trails, houses, names. |

### `atelier.media`

| Name | |
|---|---|
| `ffmpeg` | The one place that runs ffmpeg and ffprobe: clear messages, probing, decoding frames and sound, encoding H.264. |
| `lufs` | Perceived loudness (EBU R 128, in LUFS) with ffmpeg: measuring a sound, and levelling a mix in two passes. |
| `timeline` | The montage of the film laid out on its music, for the tools: chapters, shots, sounds, duration. |

### `atelier.render`

| Name | |
|---|---|
| `final` | The finished film, unattended: rendered in 4K segment by segment, resumed after an interruption, sound, assembly, then a 1080p copy. |
| `patch` | Patches a film already rendered by `atelier final`: renders a few segments again after a small correction, then assembles the film with the sound alre |
| `queue` | Run a heavy job without ever freezing the Mac: `atelier queue command…` |

### `atelier.sheets`

| Name | |
|---|---|
| `contact_sheet` | The one builder of contact sheets: labels, captioned cells, grids, pages, and writing an image with a check. |

### `atelier.sorting`

| Name | |
|---|---|
| `birefnet` | Cut out the subject of a list of images with the BiRefNet model: one grey-level mask per image. |
| `contact` | What the sorting tools share: the photo index, thumbnails, bursts, and the contact sheets of the photos of the index. |
| `contact_sheets` | Make the contact sheets of all the photos, in shooting order, with their sharpness score. |
| `cutout_fine` | Cut out the subject of a few photos finely, in two passes of BiRefNet: for subjects lifted off their background. |
| `faces` | Cut out every head (face and hair) found in the photos, to tell who is in which photo. |
| `phone_summary` | Make the contact sheets of phone photos, by date: one photo per series shot at the same moment. |
| `review` | Review the montage without rendering the film: two frames of every shot, or the energy of the music under every shot. |
| `selection` | Score and classify every photo, set duplicates aside, and show the best ones of each chapter of the trip. |
| `summary` | Make summary contact sheets: a single photo per burst, the best one, starting from a photo number. |
| `summary2` | Make summary contact sheets by place or by source: one photo per burst, the most beautiful. |
| `theme_sheets` | Make contact sheets by theme: the animals, the photos of each day, or any words of the index. |
| `whole_subject` | Tell, for every photo that has a cutout mask, whether the subject is whole: its share of the photo, the edges that cut it. |

### `atelier.terrain`

| Name | |
|---|---|
| `bad_frames` | Find the failed 3D frames of a scene (black ground, unreadable file, something missing in one frame) and set them aside to be rendered again. |
| `clouds` | Make a sea of clouds as a volume (density 0-1), once and for all; a Blender scene stores it as .vdb and lights it. |
| `elevation` | Prepare a real massif for 3D: elevation, ground image and the trail of the journey, in the frame of its region. |
| `flight` | The seamless journey: giant photos stand in the terrain; the camera flies from one to the next, into it and out again. |
| `materials` | Download Poly Haven materials and skies (CC0, free of rights) into the data folder, checksums verified. |
| `night_render` | Render every 3D sequence of a film at full size, one after the other, overnight. |
| `project_photo` | Prepare a photo located by `atelier viewpoint` to drape it over the 3D terrain (the "photos" key of blender/terrain/real_terrain.py). |
| `region` | A region of the world for 3D journeys: its data folder, its frame in metres, its terrain. |
| `rivers` | Lay the OpenStreetMap rivers along the widened road: they run beside it without passing under it, dig their bed, become 3D water. |
| `road` | Prepare the elevation, the ground image and the course of the bus road, in the frame of the massif (first draft, at 75 m). |
| `road_wide` | Widen the bus road to the scale of the bus: hairpins spread so they do not touch, roadbed carved into the terrain. |
| `satellite` | Redo the ground of the Nepal road sharp: six Sentinel-2 images at 10 m stitched together, and the elevation at 50 m. |
| `satellite_tone` | Finish the ground of the Nepal road: valley fog replaced by another date, then ground tones (readable forests, snow held back). |
| `scroll` | The full-screen photo is in fact laid on a prayer wheel: we pull back, it rolls up; we dive into another one, which unrolls. |
| `sequences` | Turn rendered 3D frames into a 30 fps image sequence for the film: motion smoothed, film finish. |
| `trail` | The trail drawn over the flights, exactly where it lies in the terrain, and the camera that follows it. |
| `tunnel` | Render a Blender sequence: the camera rushes down a corridor of prints and ends full frame on the last one. |
| `viewpoint` | Find where a mountain photo was taken from and which way it looks, by fitting its skyline to the real terrain. |

### `atelier.text`

| Name | |
|---|---|
| `casing` | Capitals that follow the rules of a language. |

### `atelier.themes`

| Name | |
|---|---|
| `bare` | annapurna.py (Nepal): giant mountain. Views: Suite (3D scene prepared by suites.py), Vue (full-frame photo, slow drift), Haut (vertical photo travelle |
| `bricks` | brique_b.py: style "all in bricks": every key object is first built in bricks exactly at its place in the photo, then becomes real. Dominant colours:  |
| `bright` | tropique.py: bright and cheerful style, full screen 16:9, true colors. For a trip with friends in the wild. |
| `carved_stone` | roc.py: « TOUT EST ROCHE » ("everything is rock"; Cappadocia, version A). The film is carved, engraved and lit in the tuff. |
| `cloth_motifs` | lamba.py: the style of the Madagascar film — vibrant collage inspired by the lambahoany (flat colour, patterned border, title band), cutout stickers,  |
| `colour_plates` | pote.py: « les copains d'abord » ("friends first"; Cappadocia, version B). The group of friends is the subject; Cappadocia is the setting. |
| `dark_epic` | saga.py: "Nordic tale" — dark, dramatic look (storm skies, silhouettes), runes and engraved capitals, narration in italics. |
| `illuminated` | mini.py: « la miniature ottomane » ("the Ottoman miniature"; Cappadocia, version C). The film is a travel notebook illuminated in the Turkish manner. |
| `ivory_cartouche` | kapa.py: the final film « Cappadoce » (Cappadocia, made in December 2026): the best of versions A (roc.py), B (pote.py) and C (mini.py), brought toget |
| `lacquer_silk` | viet_a.py: "silk, lacquer and lanterns", the arts of Vietnam in the service of the photos (Vietnam film, version A, 25/12/2026). |
| `light_writing` | temps_c.py: style "The suspended instant": real photos, light, time that stops. No photo name here. |
| `niche_gallery` | roc_galerie.py (run from the film folder): prepares then renders in Blender the friends' dovecote — a tuff rock face carved with niches painted in red |
| `painted_poster` | viet_b.py: "the old friends make their own movie". Painted poster of 1960s Saigon, cinema hall, opening credits, game of the goose on the real map, li |
| `parchment` | grimoire.py: "epic travel tale" style (parchment, sepia and red ink, old lettering, framed plates). |
| `popup_paper` | viet_c.py: "pop-up book" style: everything is made of paper. The 3D scenes (book, maps, accordion, flaps, wheel, flip book) are rendered by ../blender |
| `printed_cloth` | brousse.py: the views of the Madagascar film — full-frame reportage (photos, videos) + animated chapter cards and collages in the manner of printed cl |
| `rock_windows` | tuf.py: "the film carved in the rock" (Cappadocia, 2009). Shapes borrowed from cave dwellings and from Turkish arts. |
| `thread` | fil_a.py: style "The red thread": blue silks and papers (indigo, night, sky), ivory, gold fillets. A red silk thread in relief, the only red of the se |
| `thread_bricks` | fil_briques.py: style "the thread draws, the bricks build, the real photo arrives" (remarriage film). It brings together brique_b (bricks), fil_a (red |
| `white_page` | styles/banquise.py: light, graphic style (snow page, midnight-blue ink, slanted shards, cutout animals). Rejected for the Spitsbergen film, kept as an |

### `atelier.video`

| Name | |
|---|---|
| `analyze` | Measure each video of the film second by second: sound level, motion, sharpness. |
| `backdrop` | Replace the bare wall behind a scale model with a painted backdrop, keeping the real model and its subject. |
| `backdrop_photos` | Set a backdrop behind the photos of a model train layout, at full resolution. |
| `clips` | Prepare the clips of a montage: stabilized and, on request, set in front of a backdrop that follows the camera. |
| `prepare_clips` | Prepare ahead of time every clip of the montage: stabilization, cutout, backdrop. |
| `shake` | Measure the shake of a video, to know whether stabilization improved it. |
| `sound_analysis` | Describe the sound of each video, second by second: level, share of voice, bass, treble, pulse, and what can be heard in it. |
| `stabilize` | Stabilize a clip: track points of the scenery, smooth the path of the camera, crop just what is needed. |
| `videos` | Cut and rework the clips of a film: stabilized, color graded, sharpened, in 1920x1080 at 30 images per second. |

### `atelier.views`

| Name | |
|---|---|
| `full_frame` | Full-frame photo views: the photo fills the screen and the camera moves slowly. Three ways of moving it. |
| `page_sheet` | Views laid out on a page: a photo or a cut-out subject on one side, its caption on the other; a title page. |
| `sequence` | Replaying frames computed beforehand (a Blender scene, a map flight): the sequence plays once and holds on its last frame. |
