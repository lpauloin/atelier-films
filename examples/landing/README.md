# Landing a 3D flight on a real photo

An invented example of the three files a landing needs; see "Landing a flight on a real photo" in
[docs/maps-and-3d.md](../../docs/maps-and-3d.md). Nothing here is a real trip: the positions, the marks and the colours
are made up to show the shape of the files. Replace them with yours.

- `marks.json`: the landmarks of one photo for `atelier viewpoint PHOTO --marks marks.json`. Points are in percent of
  the photo (x from the left, y from the top); `x`, `y` in km in the frame of the terrain folder `data`.
- `lake_landing.json`: a scenario for `blender/terrain/landscape.py` (transparent sky) with the `"landing"` settings
  read by `atelier photo_landing`. The flight starts on the photo `shore` (frame 0) and lands on the photo `bay`
  (frame 300); the last camera key is the viewpoint of `bay`.

From a film folder, with the photos in `originals/` and the terrain in `data/lake/`:

```bash
atelier viewpoint bay --marks marks.json
atelier season_tint lake lake_dry shore,bay --level shore --water 0.12
atelier --direct terrain_render terrain/landscape.py work/scenes/lake_landing.json work/3d/lake_landing --step 2 --size 1920 1080
atelier photo_landing lake_landing --frames 0:301
atelier steadiness visuals/sequences/lake_landing
```

`--step 2` renders one frame out of two: the landing rebuilds the others through the terrain. Look at the check
image `work/views3d/bay_check.jpg` before rendering: the red edges of the terrain must fall on the photo.
