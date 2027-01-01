"""Download Poly Haven materials, skies and 3D models (CC0, free of rights) into the data folder, checksums verified.

    atelier materials NAME[:2k|4k] … sky:NAME[:4k] … model:NAME[:1k|2k|4k] …

  NAME        a material of polyhaven.com (for example rocky_trail), at 2k by default
  sky:NAME    a sky (HDRI), at 4k by default
  model:NAME  a 3D model (a tree, a rock…) as glTF with its textures, at 1k by default

Writes in the data folder (data/, or ATELIER_DATA):
  materials/NAME/colour.jpg, normal.jpg (OpenGL normals), roughness.jpg, height.jpg (displacement)
  skies/NAME.hdr
  models/NAME/NAME.gltf and the files it names (NAME.bin, textures/…)
A model to scatter by the thousand is then made light by blender/simulation/lighten_model.py (models/NAME/light.blend).
A file already there with the right size is not downloaded again. Needs a network connection.

Data source: polyhaven.com, licence CC0 (public domain).
"""

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request

from atelier import paths

D = paths.DATA + "/"
API = "https://api.polyhaven.com/files/"
HEADERS = {"User-Agent": "texture-client/1.0"}
# Poly Haven map -> our file name
MAPS = (("Diffuse", "colour"), ("nor_gl", "normal"), ("Rough", "roughness"), ("Displacement", "height"))


def download(url):
    """Return the bytes behind a URL; a clear message if the network or the site fails."""
    try:
        return urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60).read()
    except (urllib.error.URLError, TimeoutError) as e:
        raise SystemExit(f"download failed: {url}\n{e}") from None


def parse(arg):
    """Split one argument: 'rock:4k' -> (False, 'rock', '4k'); 'sky:dawn' -> (True, 'dawn', '4k'); 'model:fir' -> ("model", 'fir', '1k').

    Return (kind, name, resolution), where kind is False for a material, True for a sky and "model" for a 3D model."""
    sky = True if arg.startswith("sky:") else "model" if arg.startswith("model:") else False
    q = (arg.split(":", 1)[1] if sky else arg).split(":")
    if not q[0] or len(q) > 2:
        raise SystemExit(f"unreadable name: '{arg}' (expected NAME, NAME:4k, sky:NAME, sky:NAME:4k, model:NAME or model:NAME:2k)")
    return sky, q[0], q[1] if len(q) > 1 else ("1k" if sky == "model" else "4k" if sky else "2k")


def wanted_files(listing, sky, name, resolution):
    """Pick the files to fetch in the Poly Haven listing of an asset -> [({"url", "size", "md5"}, path under the data folder)]."""
    try:
        if sky == "model":  # the glTF file, then everything it names, at the same relative paths
            g = listing["gltf"][resolution]["gltf"]
            return [(g, f"models/{name}/{name}.gltf")] + [(v, f"models/{name}/{k}") for k, v in g.get("include", {}).items()]
        if sky:
            return [(listing["hdri"][resolution]["hdr"], f"skies/{name}.hdr")]
        out = []
        for k, o in MAPS:
            # the colour map is called Diffuse, diff_… or col_… depending on the asset
            c = listing.get(k) or next((listing[x] for x in listing if k == "Diffuse" and x.lower().startswith(("diff", "col"))), None)
            if c:
                out.append((c[resolution]["jpg"], f"materials/{name}/{o}.jpg"))
        return out
    except (KeyError, TypeError):
        kind = "model" if sky == "model" else "sky" if sky else "material"
        raise SystemExit(
            f"{kind} '{name}' has no {resolution} version on Poly Haven"
            + ("" if sky else " (is it a sky or a model? then write sky:" + name + " or model:" + name + ")")
        ) from None


def fetch(arg):
    """Download one material or one sky (see `parse` for the argument); return a line saying what was fetched."""
    sky, name, resolution = parse(arg)
    try:
        listing = json.loads(download(API + name))
    except ValueError:
        raise SystemExit(f"'{name}' is not known to Poly Haven") from None
    files = wanted_files(listing, sky, name, resolution)
    D = paths.DATA + "/"
    total = 0
    for e, o in files:
        if not os.path.exists(D + o) or os.path.getsize(D + o) != e["size"]:
            b = download(e["url"])
            if e.get("md5") and hashlib.md5(b).hexdigest() != e["md5"]:
                raise SystemExit(f"{o}: the downloaded file is damaged (wrong checksum); run the command again")
            os.makedirs(os.path.dirname(D + o), exist_ok=True)
            open(D + o, "wb").write(b)
        total += e["size"]
    return f"{name} {resolution}: {len(files)} files, {total / 1e6:.1f} MB"


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier materials", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", metavar="NAME", nargs="+", help="NAME[:2k|4k] for a material, sky:NAME[:4k] for a sky, model:NAME[:1k|2k|4k] for a 3D model")
    a = p.parse_args(argv)
    for n in a.names:
        parse(n)  # a clear message before any download
    with cf.ThreadPoolExecutor(5) as e:
        for r in e.map(fetch, a.names):
            print(r, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
