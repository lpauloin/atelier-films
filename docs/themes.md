# Themes

A theme is a module of `atelier/themes/`: its views, transitions, fonts and finishing. It configures the engine
for the whole film. These are the worlds of the films already made, kept as they were used: pick from them, and
write a new one for a new film (one file that imports `engine` and `photos`).

Class names are the French words used in those films (`Plein` = full frame, `Titre` = title, `Tirages` = prints,
`Mur` = wall, `Suite` = image sequence, `Carte` = map…); every module documents its views in English.

`tests/montages/tour_*.py` shows each basic style in a few shots, on the demo film:

```bash
atelier --montage tour_tropique sheet
```

| Theme (name before the reorganization) | World | Main views |
|---|---|---|
| `dark_epic` (saga) | dark epic tale, 2.35 format, engraved capitals, story in italics | `Titre`, `Chap`, `Plein`, `Heros` (cut-out subject standing out), `Recit`, `Film`; transitions luma, brise, aile, noir |
| `bright` (tropique) | bright and cheerful, full screen, true colours | `Plein`, `Tirages`, `Lettres` (title in window letters), `Pano`, `Poursuite`, `HorsCadre`, `Jumelles`, `Mosaique`, `Pellicule`, `Vrac`, `Coup`, `Sequence`; transitions iris, bandes, volets, pose, flash, feuilles |
| `white_page` (banquise) | white graphic page, midnight-blue ink, oblique shards | `Titre`, `Plein`, `Fiche`, `Pose`, `Eclats` |
| `parchment` (grimoire) | parchment, sepia ink, framed plates | `Titre`, `Chapitre_`, `Plein`, `Fiche`, `Pose`, `Planches` |
| `printed_cloth` (brousse), `cloth_motifs` (lamba) | vivid collage in the manner of printed cloth, cut-out stickers, painted lettering | `Carton`, `Collage`, `Tirages`, `Souvenir`, `Route`, `Mosaique` |
| `carved_stone` (roc), `rock_windows` (tuf) | everything is rock: engraved plates, cave openings, lamp light, shadow theatre | `Vue`, `Grave`, `Traversee`, `Lampe`, `Meneaux`, `Ombres`, `CarteGravee`, `Galerie`; `Fenetre`, `Niches`, `Karagoz` |
| `illuminated` (mini) | illuminated miniature: tiles, kilims, gilded cartouches, all drawn in code | `Plein`, `Page`, `Titre`, `Carte`, `Medaillons`, `Semse`, `Frise`, `Mur`, `Derviche` |
| `colour_plates` (pote) | the group of friends: strips, photo booth, album | `Vu`, `Titre`, `Bandes`, `Divise`, `Refrain`, `Maton`, `Danse`, `Grille`, `Album`, `CarteAmis`, `Portrait` |
| `ivory_cartouche` (kapa) | roc, pote and mini merged into one graphic family | `Vue`, `Trajet`, `Carte`, `Titre`, `lieu()`, `Refrain`, `Mur`, `Passage`, `Parts`, `Lueur`, `Rafale`, `Ronde`, `Portrait`, `Fin` |
| `lacquer_silk` (viet_a) | silk, lacquer and lanterns; embroidered map | `Vue`, `CarteSoie`, `Laque`, `Bambouseraie`, `Broderie`, `Reflet`, `Soie`, `Coffret`, `Paravent`, `Suite` |
| `painted_poster` (viet_b) | painted poster, board game on the map, gags | `Plein`, `Debout`, `Vivante`, `Affiche`, `Generique`, `Plateau`, `Convoi`, `Duel`, `Piano`, `Bascule`, `Cinemur` |
| `popup_paper` (viet_c) | pop-up book: everything is paper (replayed 3D scenes) | `Suite`, `Tirage`, `Herbier`, `Ondule`, `Kaleido`, folded labels |
| `thread` (fil_a) | a red thread in relief runs through the film; blue silks | `Tirage`, `Cordee`, `Rouleaux`, `Ouvrage`, `Toile`, `Legende`, `Titre`, `Miroir`, `Noue`, `Voix` |
| `bricks` (brique_b) | everything is built in bricks before it becomes real | `Plein`, `Vive`, `Mur`, `Arche`, `Decor`, `Duel`, `Alignement`, `Mosaique`, `Suite` |
| `light_writing` (temps_c) | the suspended moment: true photos, light | `Plein`, `Vivante`, `Gel`, `Fige`, `Crepuscule`, `Miroir`, `File`, `Volets`, `Bulles`, `Titre` |
| `thread_bricks` (fil_briques) | the three above combined; speeches held in one shot | `Morceau`, `Parole`, `Calee`, `DeuxDates` |
| `bare` (annapurna) | giant mountain, photos standing in a 3D terrain | `Vue`, `Haut`, `Cote`, `Large`, `Suite`, `Profil`, `Mur`, `lieu()`; transitions nuage, moulin |

Several styles rely on scenes computed in Blender (`blender/`), replayed frame by frame by a `Suite` view: see
[maps-and-3d.md](maps-and-3d.md).

## Writing a theme

1. A file `atelier/themes/mytheme.py` (or a module in the film folder, for a trial).
2. Views: classes with `image(t, d, W, H, dessous=None)`; see [montage.md](montage.md).
3. If needed: `engine.POLICES[...]` (fonts), `engine.EXTRA[...]` (transitions), `engine.BANDES`, `engine.FINIR`.
4. A trial montage in `tests/montages/` and its reference (`ATELIER_REDO=1 pytest tests/test_references.py`).

What made a good style: **one graphic family** (one palette, two fonts, one shape of label), a rule of the world
that fits in one sentence, and the removal of everything that does not fit it, even when it works.

Generic views (full-frame photo, sequences, page sheets, prints) live in `atelier/views`; a theme keeps only what is specific to its look and re-exports the views it uses. The old module names (`saga`, `kapa`, `viet_a`…) still import.
