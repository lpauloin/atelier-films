# From space to the ground

Sample settings for the two views from above; see "From space to the ground, and from one place to the next" in
[docs/maps-and-3d.md](../../docs/maps-and-3d.md). The places are public landmarks (Mount Etna and the town of Catania,
in Sicily), not a trip: put yours instead.

- `arrival.json`: a dive from space onto the volcano (`atelier space_dive arrival`).
- `hop.json`: a flight from the volcano to the town, the road drawn in dashes (`atelier satellite_flight hop`).

Copy them to `work/scenes/` of a film folder, then:

```bash
atelier satellite_tiles earth 37.75 14.99 --globe
atelier satellite_tiles town 37.50 15.09 --levels 9 14
atelier space_dive arrival --trial 0,110,220,329
atelier space_dive arrival
atelier satellite_flight hop
```

The images are downloaded from the WMTS of EOX (Sentinel-2 cloudless, CC BY 4.0; NASA Blue Marble): about 1,500
tiles for the first command. The credits to reproduce are written next to them, in `data/earth/README.md`.
The `"sun"` of both files is overhead 40 degrees to the west: a late afternoon in Sicily, in spring.
