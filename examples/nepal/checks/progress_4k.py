# 4K render of the segments without a bus leg, while the bus legs are being fixed (same files as final.py)
import sys

sys.path[:0] = ["."]
import journey, os, time
from atelier import project
from atelier.core import montage
from atelier.render import final
from concurrent.futures import ProcessPoolExecutor

if __name__ == "__main__":
    L, S, T = montage.layout(journey.film())
    N = round(T * 30)
    w = final.w
    os.makedirs(w, exist_ok=True)
    B = [(p.t0 - 0.6, p.t1 + 0.6) for p in L if getattr(p.view, "name", 0) in ("V_bus1", "V_bus2", "V_pokharab", "V_town2b")]
    seg = [(i, x, min(N, x + 120), 3840, 2160, "journey", None, "55M", f"{w}/f{i:03d}.mp4") for i, x in enumerate(range(0, N, 120))]
    A = [s for s in seg if not any(s[1] / 30 < b and s[2] / 30 > a for a, b in B)]
    print(len(seg), "segments,", len(A), "without a bus", flush=True)
    for s in seg:
        if s not in A and os.path.exists(s[8]):
            os.rename(s[8], s[8] + ".old")
    montage.prepare(L, 3840, 2160, 2)
    t = time.time()
    n = 0
    for d in range(0, len(A), 12):
        with ProcessPoolExecutor(2) as ex:
            n += len(list(ex.map(final.render_segment, A[d : d + 12])))
        print(n, "/", len(A), round(time.time() - t), "s", flush=True)
