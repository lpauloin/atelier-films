# Commands

Run from the film folder. Options before the command: `--folder FILM`, `--montage MODULE`, `--direct` (skip the job queue).

| Command | What it does |
|---|---|
| `atelier demo NAME` | make a trial film from nothing (drawn photos, synthetic music) |
| `atelier new "Name"` | make an empty film from the template |
| `atelier index` | analyse the photos of `originals/` (Apple Vision) and make contact sheets |
| `atelier rhythm` | tempo, beats and bars of each track of `music/` |
| `atelier sheet` | one frame per shot, in `work/film_sheet.jpg` |
| `atelier preview` | the film in 1280 x 720, `<film> - preview.mp4` |
| `atelier verify`, `atelier inspect` | check the montage |
| `atelier final` | the film in 4K then 1080p, resumable (`--size`, `--no-1080p`, `--list`, `--output`); `--light`: a 1280 × 720 copy from the segments already rendered |
| `atelier 4k`, `atelier 1080p` | the 4K film in one go, not resumable (`<film> - 4K.mp4`); its 1080p copy |
| `atelier matte LIST` | fine cutouts with BiRefNet |
| `atelier queue COMMAND…` | run any heavy command through the job queue and the watchdog |
| `atelier tools` | list every tool |
| `atelier tool NAME …` or `atelier NAME …` | run one; `--help` explains it |
| `atelier doctor` | what is installed, what is missing |

`atelier sheet`, `preview` and `4k` run the montage itself, `python -m atelier.core.montage`, whose options can be
added after the command: `--chapter 0,2` (only these chapters, numbered from 0), `--mute` (without the sound),
`--output FILE.mp4`, `--processes N`.

## Environment variables

| Variable | Meaning |
|---|---|
| `ATELIER_PROJECT` | the film folder (default: the current folder); set by `--folder` |
| `ATELIER_MONTAGE` | the montage module (default: `story`); set by `--montage` |
| `ATELIER_DATA` | the data folder (default: `data/` at the root of the repository), see [data.md](data.md) |
| `ATELIER_CACHE` | Atelier's own cache: compiled Swift programs (default: `~/Library/Caches/atelier`) |
| `ATELIER_REGION` | the region of the terrain tools, when `--region` is not given (no default) |

Those of the job queue (`ATELIER_QUEUE`, `ATELIER_FILM`, `ATELIER_THRESHOLD`, `ATELIER_REGISTRY`, `ATELIER_LOG`…)
are in [rendering.md](rendering.md).

## Tools by family

Each line is the first line of the module's own documentation, as `atelier tools` prints it. Modules that are
libraries (views, shared helpers) are listed too: they have no command line. The themes are in [themes.md](themes.md).


### `atelier`

| Name | |
|---|---|
| `cli` | The `atelier` command: every tool, run for the film in the current folder. |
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
| `score` | Lay the music over a film that is already cut: a table says which piece starts at which shot, the shots keep their length. |
| `travel_sound` | The sound of a leg of the journey, made from nothing: the engine and the road from close, the wind from above. |
| `voices` | Extract from the videos the sounds to be heard in the film (speech, song, piano, ambience), clean them and place them on the montage. |

### `atelier.checks`

| Name | |
|---|---|
| `beside_photo` | Lay 3D renders beside the real photos of the same places: the only honest judge of a realistic scene. |
| `compare` | Compare two renders of the same film frame by frame (the 4K and its preview) and report the spans that differ. |
| `cuts` | Show every transition of a rendered film: five frames around each change of shot, laid out in contact sheets. |
| `flicker` | Look for flashes and flicker in a rendered film: isolated spikes of light, and the most restless second. |
| `gaps` | Find the frames left out of a 3D render that cannot be rebuilt safely from their rendered neighbours. |
| `inspect` | Check the pacing of the montage: photos shown twice, same-shape shots in a row, shots too short or too long, music. |
| `proof_film` | Review a rendered film with fresh eyes: contact sheets of timed frames, and three lists - flickers, frozen spans, black frames. |
| `proof_sheet` | Build the review contact sheets of the montage: one image per shot (three for shots with effects), with time, duration and photo. |
| `sequences_check` | List the 3D sequences of the montage and flag those whose full-size version is missing or incomplete; run it before the 4K. |
| `shot_test` | Try every shot in 4K before rendering: three frames per shot (entry transition, middle, end) and the list of errors. |
| `steadiness` | Check that a rendered frame sequence is steady: no jump, no frozen frame, no area that trembles every other frame. |
| `verify` | Check the montage before rendering: photos and masks present, video clips long enough, faces fully on screen, durations. |
| `with_montage` | Run a tool on another montage than the film's own: `with_montage MODULE TOOL [arguments]`. |

### `atelier.compose`

| Name | |
|---|---|
| `additive` | Light added over a frame: a layer that brightens without ever burning, a glowing point, a soft shade to write on. |
| `array_cache` | Arrays kept on disk under a key made of their parameters: several rendering processes share one computation. |
| `cord` | A twisted cord drawn in two dimensions along a curve: three strands, lit from the top left, with its shadow. |
| `cover_mark` | Covering a small unwanted mark in a picture (the watermark of an image generator): with a neighbouring patch, with the mirrored opposite side, or by inpainting. |
| `easing` | Easing curves, 0 -> 1. |
| `gouache` | A small cartoon studio: shapes cut in gouache and ink, a line that trembles, a camera that moves through the layers. |
| `ornaments` | Small ornaments drawn on a page or over a photo: rules that grow, lozenges, pen strokes, pen-drawn frames, ink. |
| `paste` | Laying a print on a frame: a bordered photo, placed by a matrix, with a soft shadow behind it. |
| `recent` | A small memory of recent results, shared by the views of a film. |
| `spline` | Smooth curves through points: the uniform Catmull-Rom spline, and a polyline resampled at even steps. |
| `stickers` | Stickers: an image cut out with scissors, ready to be pasted with `paste.paste_sticker`. |
| `string_art` | String art: sheets of straight threads stretched between two curves, whose envelopes draw curved surfaces, and the cord that outlines them. |
| `subpixel` | Shapes drawn to a sixteenth of a pixel: filled outlines, strokes, discs, ellipses; and the curves they are made of. |
| `white_cutout` | Cutting a drawing out of its white background, without a white fringe. Three ways, each kept as the look that needed it wrote it. |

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
| `video_views` | Views that play a video: an excerpt of a file of originals/, or a passage prepared by `atelier tool clips`. |
| `view_keys` | The name a view class goes by in cache keys and in the checking tools: `class_key(Slide)` is "Slide". |

### `atelier.framing`

| Name | |
|---|---|
| `face_guard` | The face guard: does a framing cut a face? One test, one registry of alerts, one profile of margins per style. |
| `faces_whole` | Framing a group: every face whole, hair included, preferably in the upper third of the frame; and the guard that says when a frame cuts one. |
| `shot_checks` | Checks on a list of shots: runs of the same form, labels too close to a face or too brief. |
| `subject_box` | What must not be cut in a photo, read from the index of the film: its faces, or else its attention area. |
| `subject_crop` | A photo cropped on its subject, with the window handed to a face check. |
| `window` | The window of a photo that a frame shows. |

### `atelier.grading`

| Name | |
|---|---|
| `dimming` | Dimming a finished frame over time: the closing fade to black, nightfall by firelight. |
| `enhance_cache` | Disk cache of the enhanced photos: `atelier.image.enhance` is slow, each photo goes through it once per size. |
| `film_grain` | Film grain: barely visible over the finished frame, the same at every size of the film; and to give matter to an enlarged image. |
| `fire_colours` | Colours of fire: lava that fades goes from yellow to orange, then to dark red, never to olive. |
| `looks` | Grades applied to a photo or to the finished frame (uint8 BGR in, uint8 BGR out): what gives a film its colour. |
| `optics` | What a lens does to light. |
| `palette` | Colours as the engine wants them: (blue, green, red) tuples of integers. |
| `per_photo` | Photo-by-photo colour adjustments, chosen by name in tables that the film fills in. Colour only: never a local retouch of a face. |
| `skin` | Skin tones: flash photos and over-eager enhancement turn faces pink or orange. Only the colour changes, nothing is distorted. |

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
| `sky_spots` | Sensor spots in the sky of a photo taken against the light with a closed aperture: found and erased in the sky only, never on a person. |
| `split_visuals` | Cut every sheet of illustrations (separate drawings on a plain background) into PNG elements with a transparent background. |

### `atelier.maps`

| Name | |
|---|---|
| `board_game_map` | Board-game map: the route of a trip becomes the track of a game of the goose painted on the real map; the game is then played frame by frame for a 3D render. |
| `coastlines` | The coastline of the world for every 2D map: reads the Natural Earth land polygons, picks those of a zone, draws the land. |
| `cutout_map` | Cut-out map of a journey: an island of cut paper on a plain sea, the legs already travelled as dashes, today's leg being drawn. |
| `ember_map` | A country seen at night, drawn in ember colours on its real relief; the route is a lava flow that advances from stage to stage and cools behind itself. |
| `embroidered_map` | Embroidered map: the land filled with stitches inside the real coastline, the route sewn in backstitch behind a needle, an embroidery hoop as magnifier. |
| `engraved_map` | A route map engraved in a stone slab: relief of the mountains, rivers carved and painted, names cut in the stone, the route as a line of paint. |
| `figures` | Prepares the animated figures of the sea map (cart, sledge, longship): turns their silhouettes into polygons and describes their skeletons for Blender. |
| `friends_map` | A route map drawn on tinted paper with soft relief: the camera follows the dotted line from stop to stop. |
| `itinerary` | Fixed travel map, easy to follow: a dot moves and draws the trip as a dotted line, day after day, with no camera move at all. |
| `light_map` | Light travel map for any country: real coastline, a track drawn from stage to stage, a camera that follows it. |
| `map_camera` | The camera of an animated map: a path through keyframes, the zoom interpolated on a logarithmic scale. |
| `map_labels` | Names written on a map: the halo that keeps them readable over the drawing, the side of the dot they go to, names turned along a line. |
| `markers` | What is put on the line of a trip: the dot of a stop, a drawing or a cut-out photo riding at the tip of the track, their shadow. |
| `osm_raster` | OpenStreetMap drawn as a map image: sorts the objects into layers by their tags, turns them into pixels, draws lines and fills, picks the names. |
| `painted_map` | A hand-painted map shown on screen: the camera glides over it and the trip gets painted stage by stage, or a dot travels along it. |
| `pictograms` | Pictograms of a hand-painted map, in the manner of the old painted itineraries: relief, rivers, buildings, trees, animals, a compass rose. |
| `projection` | Map projections shared by every map: latitude and longitude to a plane, and a plane to the pixels of a frame. |
| `road_map` | Draw the road map laid on the terrain of the road: roads, rivers, lakes, towns, tints by altitude. |
| `route_line` | The line of a trip on a map: arcs between stops, lengths along the line, the part already travelled, dashes, sub-pixel strokes. |
| `sea_chart` | Old sea chart: real coastline, a red track pulled by an animated figure (a cart on land, a longship at sea, a sledge on the ice). |
| `shading` | The relief of a map: mountains drawn from ridge lines, light on the slopes, tints by altitude, contour lines. |
| `thread_marker` | The corner marker of a journey film: the whole route in small, the place and the date, over every photo of a stage. |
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
| `patch` | Patches a film already rendered by `atelier final`: renders a few segments again after a small correction, then assembles the film with the sound already mixed. |
| `queue` | Run a heavy job without ever freezing the Mac: `atelier queue command…` |

### `atelier.scenes`

| Name | |
|---|---|
| `bad_frames` | Find the failed 3D frames of a scene (black ground, unreadable file, something missing in one frame) and set them aside to be rendered again. |
| `blender_run` | Launch the 3D scenes of blender/ from Python: the scenario file, the frames still to render, the job queue, the errors. |
| `clouds` | Make a sea of clouds as a volume (density 0-1), once and for all; a Blender scene stores it as .vdb and lights it. |
| `materials` | Download Poly Haven materials, skies and 3D models (CC0, free of rights) into the data folder, checksums verified. |
| `niche_gallery` | Prepare then render in Blender a gallery of niches: a rock face carved with painted niches, a portrait at the back of each; the camera travels along it by lamplight and ends full frame on the last photo. |
| `night_render` | Render every 3D sequence of a film at full size, one after the other, overnight. |
| `sequences` | Turn rendered 3D frames into a 30 fps image sequence for the film: motion smoothed, film finish. |
| `terrain_render` | Render a terrain scene to the end, by slices, through the job queue, starting again at the first missing frame. |
| `tunnel` | Render a Blender sequence: the camera rushes down a corridor of prints and ends full frame on the last one. |

### `atelier.sheets`

| Name | |
|---|---|
| `contact_sheet` | The one builder of contact sheets: labels, captioned cells, grids, pages, and writing an image with a check. |

### `atelier.sorting`

| Name | |
|---|---|
| `birefnet` | Cut out the subject of a list of images with the BiRefNet model: one grey-level mask per image. |
| `chronology` | The true time of every photo: several cameras, each with its own clock, put back on the local time of the trip. |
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
| `elevation` | Prepare a real massif for 3D: elevation, ground image and the trail of the journey, in the frame of its region. |
| `flight` | The seamless journey: giant photos stand in the terrain; the camera flies from one to the next, into it and out again. |
| `follow_vehicle` | Plan a shot that follows a vehicle at its real size on its real road, as a drone would, then rises until the country appears. |
| `ground_writing` | Draw a text as if it were traced on the ground, like a geoglyph: gnawed edges, uneven thickness, gaps. |
| `journey_map` | The journey as a red thread: ONE 3D map of the whole country, always the same, north up, that comes back between the stages. |
| `orbit_view` | The Earth seen from above on real satellite images: from orbit down to a few kilometres, by casting rays on the sphere. |
| `photo_landing` | A 3D flight that lands exactly on a real photo: at the last frame, the rendered landscape IS the photo. |
| `project_photo` | Prepare a photo located by `atelier viewpoint` to drape it over the 3D terrain (the "photos" key of blender/terrain/real_terrain.py). |
| `region` | A region of the world for 3D journeys: its data folder, its frame in metres, its terrain. |
| `rivers` | Lay the OpenStreetMap rivers along the widened road: they run beside it without passing under it, dig their bed, become 3D water. |
| `road` | Prepare the elevation, the ground image and the course of the bus road, in the frame of the massif (first draft, at 75 m). |
| `road_route` | The true road between places: what the line of a map or a 3D journey follows, instead of a straight stroke. |
| `road_wide` | Widen the bus road to the scale of the bus: hairpins spread so they do not touch, roadbed carved into the terrain. |
| `route_overlay` | What is laid over a rendered flight or a rendered map, by the true camera: names with a stem, the dot "we are here", missing frames. |
| `satellite` | Redo the ground of a road sharp: several Sentinel-2 images at 10 m stitched together, and the elevation at 50 m. |
| `satellite_flight` | Fly from one place of the trip to the next, seen from the sky on real satellite images, the route drawn as it goes. |
| `satellite_ground` | Dress a terrain with real satellite scenes of one season: several images, one look, no seam. |
| `satellite_scenes` | Find the clearest Sentinel-2 images of a place, in the season of the trip. |
| `satellite_tiles` | Download satellite images around a place, level by level, for the views from above (space dive, satellite flight). |
| `satellite_tone` | Finish the ground of a road: valley fog replaced by another date, then ground tones (readable forests, snow held back). |
| `scroll` | The full-screen photo is in fact laid on a prayer wheel: we pull back, it rolls up; we dive into another one, which unrolls. |
| `season_tint` | Give the ground image of a terrain the colours of the season of the trip, measured in the located photos. |
| `sight` | What a camera sees of the real terrain: cameras, the ray of each pixel, the distance to the ground along it. |
| `space_dive` | Dive from space onto a place of the trip, on real satellite images, down to where a 3D scene or a photo takes over. |
| `trail` | The trail drawn over the flights, exactly where it lies in the terrain, and the camera that follows it. |
| `vegetation` | Plant trees on a real terrain where its satellite image is green: the list a 3D landscape scatters by the thousand. |
| `viewpoint` | Find where a mountain photo was taken from and which way it looks, by fitting its skyline to the real terrain. |

### `atelier.text`

| Name | |
|---|---|
| `captions` | Captions written over a shot, letter by letter, with the engine's fonts: they come in after the shot starts and leave before it ends. |
| `casing` | Capitals that follow the rules of a language, and other alphabets. |
| `glyphs` | Words rasterised once, then laid over a picture. Each rasteriser keeps the margins, the anchor and the cache its first user gave it: they show on screen. |
| `held_label` | A label held over several consecutive shots (joined by cuts): the place name stays for the whole group. |
| `plates` | Place-name plates: a small picture with a name on it, drawn once, that comes into a corner of the shot and leaves before its end. |
| `strokes` | Text as strokes: the skeleton of the letters, ordered as a hand would draw them (to stitch a word, to write it with light). |

### `atelier.textures`

| Name | |
|---|---|
| `cloth` | Woven materials: the grain of a printed cloth, a damask silk. |
| `embroidery` | Embroidery drawn stitch by stitch: a layer of straight stitches with their sewing order, satin-stitch lettering, the needle and its glint. |
| `engraving` | Relief on a flat surface: a shape carved into it or standing out of it, lit from one side. |
| `lacquer` | Lacquer worn through its layers: under the top coat, cinnabar red, then gold leaf, then what lies underneath; and the path of the stone that sands it. |
| `night_lights` | A night sky of blurred points of light that drift past, as seen out of focus from a moving window. |
| `noise` | Noise fields. Each generator is kept as its first user wrote it: the order of the draws and the seed define the texture. |
| `paper` | Sheets of paper drawn once per size: aged parchment, cream paper with fibres, a white page with faint contour lines. |
| `pigment` | Painted matter: gold laid in a shape, flat colours made uneven like hand-applied pigment, gouache laid in thousands of brushstrokes (and the rays of a painted sun to paint that way). |
| `stone` | Stone surfaces drawn once per size: a soft volcanic tuff with its strata, stains and grain. |
| `vignette` | Vignettes: the frame darkens towards its edges. Each returns a multiplier, kept in memory per frame size. |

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
| `anchored` | A series of photos held on one common point: the point does not move on screen, the rest of the world changes around it. |
| `backlit_opening` | The opening of a photo taken from inside, against the light: its mask, and views that dive through it into another photo. |
| `beat_cuts` | Full-frame photos driven by the beat: hard cuts that settle, a walk pushed sideways, a sway, steps forward. |
| `burst` | A burst of photos of one scene, registered on the first one so that they can be shown as a living photo. |
| `carved_openings` | Openings carved into a photo of a wall: niches that receive portraits, a round shaft in which a photo turns. |
| `clip_view` | Video excerpts: the frames are cut once into a folder of JPEG files, then replayed frame by frame. |
| `collage` | A collage: cut-out subjects pasted as stickers on a plain ground, popping up one after the other on the beats. |
| `cooling_slabs` | Whole photos as slabs of basalt: each one arrives glowing and cools into a photo, and the joints between them stay cracks where lava glows. |
| `cutout_hero` | A subject brought out of its setting: the subject stays sharp, the setting softens and darkens behind it. |
| `day_to_night` | Day turns into night between two photos of the same place: the blue falls, then the lights come on one by one. |
| `dive_through` | Diving through an opening of one photo into another photo. |
| `effect_shots` | Views that stage one effect of `core.effects`: a title in window letters, a follow spot, a portrait out of its print, binoculars. |
| `elevation_profile` | The elevation profile of a walk, drawn over a darkened view: the line advances with the kilometres. |
| `engraved_title` | A title engraved in the rock of a photo: a plate is smoothed in the stone and the words are carved into it from left to right. |
| `face_mosaic` | A wall of faces: a grid of tiles, each cropped on a face, popping up one per beat. |
| `face_travel` | A group photo travelled face by face: the camera passes along the faces, then pulls back and stops on the whole photo. |
| `figurine_stage` | A fixed set and groups of people placed on it like figurines: each group hops in as if moved by hand, settles, changes pose, leaves. |
| `filmstrip` | A strip of film scrolling at an angle in front of a blurred backdrop: for a series of photos of the same moment. |
| `flip_tiles` | A wall of tiles that flip one by one, in time with the music; behind each one, a face. |
| `folding_screen` | A folding screen that unfolds in front of the camera: one whole upright photo per leaf, a gleam running over the leaves, their reflection on the floor. |
| `framed_page` | A page of whole photos, each in a border, laid on a ground with an ornamented margin and a plate astride the bottom edge. |
| `freeze_print` | Time stopped: a frame held, a burst that freezes at its peak, a video whose freeze frame becomes a paper print. |
| `full_frame` | Full-frame photo views: the photo fills the screen and the camera moves slowly. Three ways of moving it. |
| `group_lineup` | A group photo taken apart: its people drop one by one to their place in front of the set, rebuilt in studs, before the photo comes back. |
| `grove_approach` | The camera travels through a grove towards a photo: stalks pass on both sides, out of focus when close, and the photo at the far end grows to full frame. |
| `hung_prints` | Prints hung on a cord in front of a cloth: scrolls that unroll, a rope line the camera sweeps along, two facing columns that meet in a knot. |
| `kaleidoscope` | A true three-mirror kaleidoscope: one photo folds up into it, turns, and unfolds into another. |
| `lamp_light` | A dark photo discovered by lamplight: a circle of warm light follows a path, then the whole photo lights up a little. |
| `lidded_box` | A box with four compartments seen from above: on each beat a lid slides away and uncovers a photo; then the camera dives into the last one, full frame. |
| `lit_frames` | Photos as lit frames passing in front of a moving night: a strip that streaks by and stops dead, shutters that freeze, round lanterns that rise. |
| `look_hooks` | What a shared view asks of a look: how to read and crop a photo, grade it, caption the frame, make a print, remember a result. |
| `map_leg` | One leg of the journey map in a shot: the dot goes to the next stage, whatever the length of the shot. |
| `medallions` | Round portraits: a disc cut from a photo, a row of medallions that open one by one. |
| `moving_panels` | The screen divided into panels that move on the beats: a partition pushed back and forth between the two halves of one photo, a keyboard whose keys are photos. |
| `nested_zoom` | One fall through several photos taken from the same spot at longer and longer focal lengths, each one set inside the previous one. |
| `over_a_view` | Views that show another view and add something to it: a label from a given second, a title at the bottom, a caption on each half, a pull-back. |
| `page_sheet` | Views laid out on a page: a photo or a cut-out subject on one side, its caption on the other; a title page. |
| `pano_view` | A panorama crossed slowly at full height. |
| `parade` | Photos in procession between two sliding bands, each swaying in time with the music. |
| `photo_mosaic` | The pull-back of a photo mosaic: we leave one full-frame photo, pull back, and it was only one tile among a thousand that draw another photo. |
| `pressed_page` | Whole photos laid one by one on a page (a herbarium, an album leaf) that a tilted camera drifts over without stopping. |
| `print_shots` | Shots built on paper prints: the snapshot that becomes a print, the print beside its caption, the album, the photo-booth strip. |
| `prints` | Photos shown whole, as paper prints laid or thrown on a blurred backdrop. |
| `projected` | A view shown on a screen inside a picture: a cinema hall whose curtain opens on it, an open-air projection on a wall. The camera then travels up to the screen. |
| `registered` | Views made of several photos of one scene registered on each other: what they share stays still to the pixel, the rest changes on the beats. |
| `sequence` | Replaying frames computed beforehand (a Blender scene, a map flight): the sequence plays once and holds on its last frame. |
| `settled_prints` | Framed prints that come down one after the other and settle on a ground (a studded plate, a board), which the camera slowly approaches. |
| `shadow_play` | Shadow theatre: cut-out subjects as rod puppets in front of a lit screen; shadows dancing on a wall, then the photo as a fresco. |
| `shaken` | A shock that shakes the whole frame: any view can be shaken on given beats (the stroke of a bell, a door slamming). |
| `side_by_side` | Whole photos standing side by side on a dark, blurred backdrop. |
| `slow_push` | Full-frame photo and a very slow push: the camera is a window that travels inside the photo, from rest to rest. |
| `speech` | Shots that follow a sound heard in one go (a speech, a piece being played): the pictures change, the sound never slips. |
| `split_grid` | The screen divided into panels that arrive on the beats: strips that lift, panels that squeeze in, tiles that pop. |
| `split_screen` | Split screen: two to four photos, each framed on its subject, slide into the panels of a grid. |
| `staged_prints` | Prints staged as objects on a backdrop, on the beats of the music: standing side by side, balancing on a tilting beam, coupled as the wagons of a train. |
| `staging` | The stage of a view: what a staged view asks of the look that plays it, with plain defaults. |
| `tall_scan` | A tall photo shown at full width and travelled along its height. |
| `tile_wall` | A full-screen wall of photos: the panels of a layout are revealed one after the other, each framed on its subject. |
| `title_card` | Title cards laid over a photo: plates that snap in, one after the other, and a frieze that grows. |
| `turning_plate` | A photo cut as a disc that turns by one notch per beat inside a decorated rim. |
| `turning_prism` | A six-sided prism that turns in front of the camera, one photo per side: a sixth of a turn every few beats (a revolving lantern, a display column). |
| `unrolled_band` | A band of cloth carrying whole upright photos, unrolled across the screen by a roller: the cloth ripples behind it, settles, and the light slides over it. |
| `wall_frames` | Photos seen through frames cut in a wall: panels separated by mullions, arched niches that open one by one. |
| `water_mirror` | Two stories mirrored on either side of a water line: one row of photos above, the other as a rippled reflection below; the water turns over and they swap. |
| `water_reflection` | A photo that is first its own reflection in rippling water: the camera rises past the waterline and the reflection becomes the photo. |
| `waving_print` | A photo that ripples gently inside its frame: for architecture with nobody in it. The edges and the protected areas never move. |
| `whirl` | A whole print that turns slowly on a patterned ground. |
| `whole_portrait` | An upright portrait shown whole on a wide screen: its sides are extended by its own background, blurred. |
| `zoom_wall` | A giant wall of photos: the camera leaves one photo, pulls back to the whole wall, then dives into another. |

### `atelier.wipes`

| Name | |
|---|---|
| `accents` | Cuts with an accent on the beat: a white flash, a burst of colour, an image that lands slightly too close and settles. |
| `band_sweep` | A band crosses the screen and leaves the new image behind it: a frieze, a strip of cloth, a carpet unrolling, flat colours, brushstrokes. |
| `blinds` | Strips of the frame turn or travel one after the other: falling shutters, a slatted blind that pivots, ribbons that weave the new image. |
| `camera_moves` | Transitions made by the camera itself: whip pans, a zoom through the image, a spin, a glare of sun, a rush to a point, a glide between two framings. |
| `crossing` | Something passes in front of the lens and the image changes behind it: a dark wing, leaves, a rolling stone, a cord, a towed load, a grove. |
| `drum` | Drum transition: both images are fixed on a cylinder with metal hoops that turns by a quarter turn. |
| `fire` | Fire transitions: the paper of the image burns from the bottom; the image goes out like an ember and the next one lights up. |
| `luma_wipe` | The new image arrives by its light: the bright areas first, the shadows last. |
| `map_prints` | A photo that lands on the map at its place, and a photo born from a place of the map: the joins between a map and its photos. |
| `marbling` | Marbled paper: a sheet of marbling moves across the screen, carries the first image away and leaves the second behind. |
| `mist` | Mist transition: a bank of fog drifts in, hides the first image, and clears on the second. |
| `mosaic_flip` | The screen is a grid of small pieces that turn from one image to the other: wall tiles that flip, studded bricks that build up. |
| `openings` | An opening grows in the image and shows the next one: a ringed circle, an eye, an arch, a paper flower, a light that spreads, a window the camera enters. |
| `page_moves` | Paper moves: the page turns, folds like a screen, is pulled away by a tab, cracks in two, drops like a sheet, is laid down like a print, or soaks like an ink stain. |
| `shatter` | The image breaks into pieces: shards of ice that fall away, shards of mother-of-pearl that flip over. |
| `smoke` | Smoke transition: a cloud comes towards the camera, takes the whole screen, then opens on the next image. |
| `stage` | Stage and cinema business: a pleated curtain closes and opens, a clapperboard snaps shut, the film slips in the gate. |
| `through` | Fades: straight from one image to the other, or through a colour, a page or black in between. |
| `water` | Water transition: the water rises across the frame, drowns the image, then withdraws on the next one. |
