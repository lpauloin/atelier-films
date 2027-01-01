import sys

sys.path[:0] = ["."]
import journey
from atelier import project
from atelier.core import montage

L, S, T = montage.layout(journey.film())
if __name__ == "__main__":
    for i, p in enumerate(L):
        v = p.view
        n = type(v).__name__
        tr = p.tr if isinstance(p.tr, str) else type(p.tr).__name__
        if n not in ("View",) or tr == "crossfade" or (i and type(L[i - 1].view).__name__ in ("Sequence", "Flight")):
            print(
                i,
                p.chapter,
                n,
                getattr(v, "name", getattr(v, "n", getattr(v, "ns", ""))),
                tr,
                getattr(p, "dt", ""),
                round(p.t0, 2),
                round(p.t1 - p.t0, 2),
                "step",
                round(p.step, 3),
            )
    print(T)
    import json

    r = json.load(open("work/rhythm.json"))
    print({k: v["duration"] for k, v in r.items()})
    print([(s[0], round(s[1], 1), round(s[3], 1)) for s in S])
