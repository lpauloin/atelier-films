"""slices.py i n: renders slice i (0…n-1) of the 720p preview; slices.py end: sound and assembly. To stay under 4 minutes of rendering in one go, each call goes through ./turn.sh"""

import sys, os, subprocess, time
from concurrent.futures import ProcessPoolExecutor

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from atelier.core import montage as m

if __name__ == "__main__":
    L, S, T = m.layout(m.load("story", None))
    N = round(T * m.FPS)
    w = m.D + "/work/seg"
    os.makedirs(w, exist_ok=True)
    seg = [(i, x, min(N, x + 240), 1280, 720, "story", None, "10M", f"{w}/a{i:03d}.mp4") for i, x in enumerate(range(0, N, 240))]
    if sys.argv[1] != "end":
        i, n = int(sys.argv[2 - 1]), int(sys.argv[2])
        s = seg[len(seg) * i // n : len(seg) * (i + 1) // n]
        t = time.time()
        m.prepare(L, 1280, 720, 7)
        with ProcessPoolExecutor(7) as ex:
            list(ex.map(m.segment, s))
        print("slice", i, len(s), "segments", round(time.time() - t), "s", flush=True)
        sys.exit()
    open(w + "/l.txt", "w").write("".join(f"file '{x[-1]}'\n" for x in seg))
    m.mix_audio(S, T, w + "/sound.m4a", L)
    o = f"{m.D}/{m.project.NAME} - preview.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            w + "/l.txt",
            "-i",
            w + "/sound.m4a",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            o,
        ],
        check=True,
    )
    print(o, N, "frames")
