"""black_frames.py SCENE [--show]: looks for failed 3D frames (black ground, unreadable, too small) by comparing each one with its neighbours; moves them to work/t/black so that they are rendered again. Exit code 1 if there are any."""

import sys, glob, os, shutil, cv2, numpy as np

n = sys.argv[1]
D = os.environ.get("ROUT", "work/3d")
G = sorted(glob.glob(f"{D}/{n}/i*.*"))
L = []
for f in G:
    a = cv2.imread(f, cv2.IMREAD_COLOR)
    L.append(-1 if a is None else float(cv2.resize(a[a.shape[0] // 2 :], (64, 18), interpolation=cv2.INTER_AREA).mean()))
L = np.array(L)
R = []
for i in range(len(L)):
    v = np.concatenate([L[max(0, i - 7) : i], L[i + 1 : i + 8]])
    m = np.median(v) if len(v) else L[i]
    if L[i] < 0 or L[i] < 0.6 * m - 2:
        R.append(i)
V = [
    cv2.resize(cv2.imread(f), (48, 27), interpolation=cv2.INTER_AREA).astype(np.float32) for f in G
]  # an element that vanishes for a single frame (mist, bus, water): difference from the mean of the two neighbours, compared with the frames around
E = np.array([0.0] + [np.abs(V[i] - (V[i - 1] + V[i + 1]) / 2).mean() for i in range(1, len(V) - 1)] + [0.0])
for i in range(1, len(V) - 1):
    v = np.concatenate([E[max(1, i - 9) : max(1, i - 1)], E[i + 2 : i + 10]])
    m = np.median(v) if len(v) else 0
    if E[i] > 2.6 * m + 2.5 and E[i] >= max(E[i - 1], E[i + 1]) and i not in R:
        R.append(i)
R.sort()
SHOW = "--show" in sys.argv
if SHOW:
    print(n, "suspect", [(G[i][-8:-4], round(float(E[i]), 1)) for i in R])
    sys.exit()
os.makedirs("work/t/black", exist_ok=True)
end = {os.path.basename(g)[1:5]: g for g in G}
for i in list(R):  # run.sh restarts from the first gap in a chunk of 60: the last frame of the chunk must be missing too
    k = int(G[i][-8:-4])
    q = min(k // 60 * 60 + 58, int(G[-1][-8:-4]))
    j = G.index(end[f"{q:04d}"]) if f"{q:04d}" in end else None
    if j is not None and j not in R:
        R.append(j)
for i in R:
    shutil.move(G[i], f"work/t/black/{n}_{os.path.basename(G[i])}")
print(n, len(G), "frames, failed:", [G[i][-8:-4] for i in R])
sys.exit(1 if R else 0)
