# Themes

A theme is a module of `atelier/themes/`: its views, transitions, fonts and finishing. It configures the engine
for the whole film. These are the worlds of the films already made, kept as they were used: pick from them, and
write a new one for a new film (one file that imports `engine` and `photos`).

`tests/montages/tour_*.py` shows each theme in a few shots, on the demo film. Copy one into a demo film to see it:

```bash
cp tests/montages/tour_bright.py trial/ && cd trial && atelier --montage tour_bright sheet
```

| Theme | World | Views | Transitions |
|---|---|---|---|
| `dark_epic` | dark epic tale, 2.35 format, engraved capitals, story in italics | `Title`, `ChapterCard`, `FullFrame`, `Hero` (cut-out subject standing out), `Narration`, `Film` | `luma`, `shattering`, `wing`, `black` |
| `bright` | bright and cheerful, full screen, true colours | `FullFrame`, `Prints`, `Letters` (title in window letters), `Pano`, `FollowSpot`, `OutOfFrame`, `Binoculars`, `Mosaic`, `Filmstrip`, `Scatter`, `Punch`, `Film`, `Sequence` | `luma`, `iris`, `bands`, `shutters`, `laid_print`, `flash`, `leaves` |
| `white_page` | white graphic page, midnight-blue ink, oblique shards | `Title`, `FullFrame`, `Card`, `Pose`, `Splinters` | `white`, `crack` |
| `parchment` | parchment, sepia ink, framed plates | `Title`, `ChapterCard`, `FullFrame`, `Card`, `Pose`, `Plates` | `ink`, `leaflet` |
| `printed_cloth`, `cloth_motifs` | vivid collage in the manner of printed cloth, cut-out stickers, painted lettering | `TitleCard`, `Collage`, `Prints`, `Souvenir`, `Route`, `Mosaic`, `Star`, `Vid`; `cloth_motifs` draws their pages (`title_card`, `full`, `collage`, `sticker`…) | `frieze`, `frieze-`, `lightning`, `drop` |
| `carved_stone`, `rock_windows` | everything is rock: engraved plates, cave openings, lamp light, shadow theatre | `View`, `Engraved`, `Crossing`, `Lamp`, `Mullions`, `Shadows`, `CarvedMap`, `Gallery`; `Window`, `Niches`, `Karagoz` | those of `bright`, `millstone`; `ebru` |
| `illuminated` | illuminated miniature: tiles, kilims, gilded cartouches, all drawn in code | `FullFrame`, `Page`, `Title`, `Map`, `Medallions`, `Semse`, `Frieze`, `Wall`, `Dervish` | those of `bright`, `tiles`, `kilim`, `ebru`, `nazar`, `page`, `curtain` |
| `colour_plates` | the group of friends: strips, photo booth, album | `View`, `Title`, `Strips`, `Divided`, `Refrain`, `PhotoBooth`, `Dance`, `Grid`, `Album`, `MapOfFriends`, `Portrait`, `Loop`, `Turn`, `Walk` | those of `bright`, `kilim`, `ebru`, `slap`, `spin` |
| `ivory_cartouche` | the three above merged into one graphic family | `View`, `Journey`, `Map`, `Title`, `Refrain`, `Wall`, `Passage`, `Parts`, `Glow`, `Night`, `Circle`, `Portrait`, `Punch`, `End`; `place()` | all of the above, `arc` |
| `lacquer_silk` | silk, lacquer and lanterns; embroidered map | `View`, `SilkMap`, `Lacquer`, `BambooGrove`, `Reflection`, `Silk`, `LacquerBox`, `FoldingScreen`, `KeoQuan`, `End`, `Sequence` | `sew`, `nacre`, `sanded`, `bamboo`, `blind` |
| `painted_poster` | painted poster, board game on the map, gags | `FullFrame`, `Standing`, `Living`, `Poster`, `Credits`, `Board`, `Convoy`, `Duel`, `Piano`, `Seesaw`, `CinemaWall`, `Hall`, `Scope`, `Shaking` | `brush`, `clap`, `jump` |
| `popup_paper` | pop-up book: everything is paper (replayed 3D scenes) | `Sequence`, `Print`, `Herbarium`, `Waving`, `Kaleido` | `fold`, `hole`, `pull_tab` |
| `thread` | a red thread in relief runs through the film; blue silks | `Print`, `RopedPrints`, `Scrolls`, `PulledBack`, `Canvas`, `Legend`, `Title`, `Mirror`, `Knotted`, `Voice`, `Film` | those of `popup_paper`, `thread`, `thread_left`, `weave` |
| `bricks` | everything is built in bricks before it becomes real | `FullFrame`, `Alive`, `Wall`, `Arch`, `Duel`, `LineUp`, `Mosaic`, `Cuts`, `Sequence` | `bricks`, `tow`, `crossfade_b` |
| `light_writing` | the suspended moment: true photos, light | `FullFrame`, `Living`, `Freeze`, `Frozen`, `Twilight`, `Mirror`, `Streak`, `Shutters`, `Bubbles`, `Sustained`, `Reversed`, `Excerpt`, `Title`, `ChapterTitle`, `Sequence` | `glow`, `black` |
| `thread_bricks` | the three above combined; speeches held in one shot | `Piece`, `Speech`, `LockedScene`, `TwoDates` | those of the three |
| `bare` | giant mountain, photos standing in a 3D terrain | `View`, `TallScan`, `SideBySide`, `Wide`, `Sequence`, `Profile`, `Wall`; `place()` | `cloud`, `prayer_wheel` |
| `ember` | a land of volcanoes: photos chained by the camera, fire, smoke and water between them | `View`, `Film`, `AnchoredSeries`, `NestedZoom`, `CoolingSlabs`, `FaceTravel`, `EmberMap`, `LevelledMosaic`, `Sequence`; `place()` | `burn`, `ember_fade`, `smoke`, `ash`; for one cut: `whip()`, `push()`, `light()`, `water`, `same_photo`, `landmarks()`, `lens()` |

The `Gallery` view of `carved_stone` replays a Blender scene prepared by a tool, `atelier niche_gallery` (give it
`--theme carved_stone` so that the portraits are read with the look of the film).

Several themes rely on scenes computed in Blender (`blender/`), replayed frame by frame by a `Sequence` view: see
[maps-and-3d.md](maps-and-3d.md).

## Writing a theme

1. A file `atelier/themes/mytheme.py` (or a module in the film folder, for a trial).
2. Views: classes with `image(t, d, W, H, under=None)`; see [montage.md](montage.md).
3. If needed: `engine.FONTS[...]` (fonts), `engine.EXTRA[...]` (transitions), `engine.BANDS`, `engine.FINISH`.
4. A trial montage in `tests/montages/` and its reference (`ATELIER_REDO=1 pytest tests/test_references.py`).

What made a good theme: **one graphic family** (one palette, two fonts, one shape of label), a rule of the world
that fits in one sentence, and the removal of everything that does not fit it, even when it works.

Generic views (full-frame photo, sequences, page sheets, prints) live in `atelier/views`; a theme keeps only what
is specific to its look and re-exports the views it uses.
