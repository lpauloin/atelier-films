"""verifier.py: checks the montage before rendering — files, masks, video passages that are too short, durations per chapter"""
from atelier.core.montage import *
import histoire, json, os
from atelier.themes import printed_cloth
cat = {c["nom"]: c["duree"] for c in json.load(open(D + "/work/clips/catalogue.json"))}
L, S, T = layout(load("histoire", None)); ch = {}
for p in L:
    ch[p.chap] = ch.get(p.chap, 0) + p.t1 - p.t0; v = p.vue; d = p.t1 - p.t0
    if isinstance(v, printed_cloth.Vid):
        fin = v.debut + (min(d, v.gel) if hasattr(v, "gel") else d + .3) * v.vitesse
        if v.nom not in cat: print("!! passage inconnu", v.nom)
        elif fin > cat[v.nom] + .05: print(f"!! {p.chap} : {v.nom} trop court ({fin:.1f} > {cat[v.nom]:.1f})")
    for w in ([c[0] for c in v.cases] if isinstance(v, Split) else [v]):
        if hasattr(w, "n") and not os.path.exists(f"{D}/originaux/{w.n}"): print("!! photo absente", p.chap, w.n)
    if isinstance(v, printed_cloth.Vedette) and not os.path.exists(f"{D}/work/masques/{os.path.splitext(v.n)[0]}.png"): print("!! masque absent", v.n)
    for n in [x[0] if isinstance(x, tuple) else x for x in (getattr(v, "ns", []) or []) if x] + [x[0] for x in getattr(v, "sujets", [])]:
        if n not in printed_cloth.NOMS: print("!! photo absente", p.chap, n)
    for x in getattr(v, "sujets", []):
        if not os.path.exists(f"{D}/work/masques/{x[0]}.png"): print("!! masque absent", x[0])
    if d < .7: print(f"!! plan très court {p.chap} {d:.2f}s")
for k, v in ch.items(): print(f"{k:16s} {v:6.1f} s")
print(f"TOTAL {T:.1f} s = {T / 60:.1f} min, {len(L)} plans, durée moyenne {T / len(L):.2f} s")
