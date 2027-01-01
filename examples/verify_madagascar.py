"""verify.py: checks the montage before rendering — files, masks, video transitions that are too short, durations per chapter"""

from atelier.core.montage import *
import story, json, os
from atelier.themes import printed_cloth

cat = {c["name"]: c["duration"] for c in json.load(open(D + "/work/clips/catalogue.json"))}
L, S, T = layout(load("story", None))
ch = {}
for p in L:
    ch[p.chapter] = ch.get(p.chapter, 0) + p.t1 - p.t0
    v = p.view
    d = p.t1 - p.t0
    if isinstance(v, printed_cloth.Vid):
        end = v.start + (min(d, v.freeze) if hasattr(v, "freeze") else d + 0.3) * v.speed
        if v.name not in cat:
            print("!! unknown clip", v.name)
        elif end > cat[v.name] + 0.05:
            print(f"!! {p.chapter}: {v.name} too short ({end:.1f} > {cat[v.name]:.1f})")
    for w in [c[0] for c in v.panels] if isinstance(v, Split) else [v]:
        if hasattr(w, "n") and not os.path.exists(f"{D}/originals/{w.n}"):
            print("!! missing photo", p.chapter, w.n)
    if isinstance(v, printed_cloth.Star) and not os.path.exists(f"{D}/work/masks/{os.path.splitext(v.n)[0]}.png"):
        print("!! missing mask", v.n)
    for n in [x[0] if isinstance(x, tuple) else x for x in (getattr(v, "ns", []) or []) if x] + [x[0] for x in getattr(v, "subjects", [])]:
        if n not in printed_cloth.NAMES:
            print("!! missing photo", p.chapter, n)
    for x in getattr(v, "subjects", []):
        if not os.path.exists(f"{D}/work/masks/{x[0]}.png"):
            print("!! missing mask", x[0])
    if d < 0.7:
        print(f"!! very short shot {p.chapter} {d:.2f}s")
for k, v in ch.items():
    print(f"{k:16s} {v:6.1f} s")
print(f"TOTAL {T:.1f} s = {T / 60:.1f} min, {len(L)} shots, mean duration {T / len(L):.2f} s")
