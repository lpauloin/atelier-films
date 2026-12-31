"""Cut and rework the clips of a film: stabilized, color graded, sharpened, in 1920x1080 at 30 images per second.

    atelier videos                    every clip of the list that is not made yet
    atelier videos geyser canoe       only these clips
    atelier videos --contact-sheet    before / after contact sheets of the clips that are made
                                      -> work/clips_planche_0.jpg, _1.jpg… (24 per sheet; `--planche` is the old name)

The list of clips is the file `clips.json`, at the root of the film folder:

    [{"name": "geyser",                      name of the clip: the name of the files written, the one the montage asks for
      "source": "originaux/MVI_0259.MOV",    the video, path from the film folder
      "start": 0, "duration": 10.5,          in seconds
      "sound": true,                         keep the original sound aside (true by default)
      "mode": "smooth"}]                     stabilization: "smooth" (default, movement smoothed) or "tripod" (still shot)

Writes into work/clips/:

    <name>.mp4                          the clip, without sound (H.264 at 30 Mb/s)
    <name>.wav                          original sound (48 kHz, stereo), if "sound"
    <name>_avant.jpg, <name>_apres.jpg  the middle image before and after the rework (480x270), for the contact sheet
    catalogue.json                      the whole list: [{"nom", "source", "debut", "duree", "son"}] (name, source,
                                        start, duration, sound), read by `atelier shake` and by the montages

A clip that is already made is not redone: delete its .mp4 to compute it again. A clip whose source is missing
or that gives fewer than 8 images is reported as "(empty)", and the tool ends with code 1.
`work/clips/brut.json` (a list of names) names the clips NOT to stabilize, when `atelier shake` shows
that stabilization gained nothing.

The color grading is learned on a median image of the clip (`layers.grade`, at half strength: a video
already has contrast) and applied as it is to all its images: no color change in the middle of a shot.

Without clips.json, but with work/film0/plans.json, the list is the one of the film this tool was written for,
a trip to Madagascar (`madagascar_clips`): kept so that this film can be made again.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from atelier.project import D
from atelier.media import ffmpeg
from atelier.sheets import contact_sheet
from atelier.video import stabilize

CLIPS = D + "/work/clips"
LIST = D + "/clips.json"


def madagascar_clips():
    """Return the original list: the shots kept from an existing film (cut up in work/film0/plans.json) and the videos of the trip."""
    GO = "originaux/RAC_Madagascar (tuvideo.matiasmx.com).mp4"
    with open(D + "/work/film0/plans.json") as f:
        PL = json.load(f)
    KEPT = "2 4 8 9 10 12 13 15 17 18 19 20 21 22 23 26 28 30 31 33 35 36 37 38 39 41 42 43 44 45 46 47 48 49 50 51 52 53 55 56 57 59 60 61 62 63 64 65 67 71 72 73 74 75 76 78 79 81 83 85 86 87"
    # (name, source, start, duration, original sound?, stabilization mode)
    P = [(f"g{i:02d}", GO, PL[i][0] + 0.2, min(10.0, PL[i][1] - PL[i][0] - 0.4), False, "fluide") for i in map(int, KEPT.split()) if PL[i][1] - PL[i][0] > 1.6]

    def R(n, f, a, d, m="fluide"):
        return (n, "originaux/" + f, a, d, True, m)

    return P + [
        R("maisons", "LAU_MVI_0167.MOV", 0, 12),
        R("geyser", "LAU_MVI_0259.MOV", 0, 10.5),
        R("chant_porteurs", "LAU_MVI_0467.MOV", 16, 34),
        R("tsingy_pano", "LAU_MVI_0684.MOV", 0, 18),
        R("lemur_sol", "LAU_MVI_0721.MOV", 0, 14),
        R("lemur_tronc", "LAU_MVI_0721.MOV", 22, 12),
        R("piste_4x4", "LAU_MVI_0783.MOV", 0, 9),
        R("lemur_gris", "LAU_MVI_0803.MOV", 0, 36),
        R("sifakas", "LAU_MVI_0851.MOV", 76, 16),
        R("feu", "LAU_MVI_1062.MOV", 0, 19),
        R("rizieres_zebu", "LAU_MVI_1115.MOV", 0, 10),
        R("orage_bivouac", "MIN_1_La pluie.avi", 0, 36),
        R("mante1", "MIN_4_Visite nocturne.avi", 0, 14),
        R("mante2", "MIN_6_La vie sexuelle de la mante.avi", 0, 36, "trepied"),
        R("canoe", "MIN_7_Le canoë enchanté.avi", 0, 40),
        R("pickup", "MIN_8_Le dormeur du pick-up.avi", 0, 36),
        R("lemurs_famille1", "MIN_9_Chamailleries matinales.avi", 0, 9, "trepied"),
        R("lemurs_famille2", "MIN_10_Toilettage familiale.avi", 0, 19, "trepied"),
    ]


def clip_list():
    """Return the list of clips of the film: [(name, source, start, duration, original sound?, stabilization mode)]."""
    if not os.path.isfile(LIST):
        if os.path.isfile(D + "/work/film0/plans.json"):
            return madagascar_clips()
        raise SystemExit(
            f"no list of clips: write {LIST}\n"
            '[{"name": "geyser", "source": "originaux/MVI_0259.MOV", "start": 0, "duration": 10.5, "sound": true, "mode": "smooth"}]\n'
            "(the fields are explained by: atelier videos -h)"
        )
    try:
        with open(LIST, encoding="utf-8") as f:
            entries = json.load(f)
    except ValueError as e:
        raise SystemExit(f"{LIST} is not valid JSON: {e}") from None
    P, names = [], set()
    for x in entries if isinstance(entries, list) else [None]:
        missing = [k for k in ("name", "source", "start", "duration") if not isinstance(x, dict) or k not in x]
        if missing:
            raise SystemExit(f"{LIST}: a clip lacks {', '.join(missing)} (found: {x!r})")
        mode = x.get("mode", "smooth")
        if mode not in stabilize.MODES or x["name"] in names or not x["duration"] > 0:
            raise SystemExit(f'{LIST}: clip "{x["name"]}" is listed twice, has no duration, or has an unknown mode (modes: smooth, tripod)')
        names.add(x["name"])
        P.append((x["name"], x["source"], x["start"], x["duration"], bool(x.get("sound", True)), mode))
    return P


def grading_lut(a):
    """Return the constant color grading of a shot, learned on one image: one curve per color (a 256x1x3 table) leading from the image to its graded version."""
    from atelier.core import layers  # the engine prepares its folders as soon as it is imported: only when it is used

    b = layers.etalonner(a, force=0.6)
    L = np.zeros((256, 1, 3), np.uint8)
    for c in range(3):
        x = a[..., c].ravel()[::7]
        y = b[..., c].ravel()[::7]
        o = np.argsort(x)
        xs, ys = x[o], y[o]
        m = np.array(
            [
                ys[np.searchsorted(xs, v, "left") : np.searchsorted(xs, v, "right")].mean()
                if np.searchsorted(xs, v, "left") < np.searchsorted(xs, v, "right")
                else np.nan
                for v in range(256)
            ]
        )
        ok = ~np.isnan(m)
        m = np.interp(np.arange(256), np.arange(256)[ok], m[ok])
        m = np.maximum.accumulate(cv2.GaussianBlur(m.reshape(-1, 1).astype(np.float32), (1, 21), 0).ravel())
        L[:, 0, c] = np.clip(0.5 * m + 0.5 * np.arange(256) + 0.5, 0, 255)  # half strength: these videos already have contrast, do not crush the shadows
    return L


def is_raw(name):
    """Return True if the clip must be kept without stabilization (its name is in work/clips/brut.json)."""
    if not os.path.exists(CLIPS + "/brut.json"):
        return False
    with open(CLIPS + "/brut.json") as f:
        return name in json.load(f)


def make_clip(p):
    """Make one clip `p` of the list (mp4, before / after images, sound) unless it exists; return its name, followed by "(empty)" or "(no sound)" when relevant."""
    n, src, a, d, sound, mode = p
    o = f"{CLIPS}/{n}.mp4"
    if os.path.exists(o):
        return n
    src = D + "/" + src
    if not os.path.isfile(src):
        return n + f" (empty): source not found, {src}"
    F = (
        list(stabilize.read(src, a, d)) if is_raw(n) else list(stabilize.frames(src, a, d, mode))
    )  # raw = stabilization did not help (measured by atelier shake)
    if len(F) < 8:
        return n + f" (empty): {len(F)} images read in {src} from {a} s"
    ref = np.median(np.stack([F[len(F) // 4], F[len(F) // 2], F[3 * len(F) // 4]]), 0).astype(np.uint8)
    L = grading_lut(ref)
    cv2.imwrite(f"{CLIPS}/{n}_avant.jpg", cv2.resize(F[len(F) // 2], (480, 270)))
    try:
        with ffmpeg.Encoder(o + ".tmp.mp4", stabilize.W, stabilize.H, stabilize.FPS, stabilize.CLIP_ENCODING) as encoder:
            for i, f in enumerate(F):
                g = cv2.LUT(f, L)
                g = cv2.addWeighted(g, 1.25, cv2.GaussianBlur(g, (0, 0), 1.6), -0.25, 0)  # gentle sharpening
                if i == len(F) // 2:
                    cv2.imwrite(f"{CLIPS}/{n}_apres.jpg", cv2.resize(g, (480, 270)))
                encoder.write(g)
    except ffmpeg.Failure as failure:
        if os.path.exists(o + ".tmp.mp4"):
            os.remove(o + ".tmp.mp4")
        raise SystemExit(f'clip "{n}": ffmpeg could not write the video ({ffmpeg.reason(failure.stderr)})') from None
    os.replace(o + ".tmp.mp4", o)
    if sound:
        try:
            ffmpeg.run(["-v", "error", "-y", "-ss", str(a), "-t", str(d), "-i", src, "-vn", "-ac", "2", "-ar", "48000", f"{CLIPS}/{n}.wav"])
        except ffmpeg.Failure:
            return n + " (no sound: the source has none)"
    return n


def contact_sheets(P):
    """Write the before / after contact sheets of the clips that are made (24 per sheet); return their files."""
    r = []
    for p in P:
        if os.path.exists(f"{CLIPS}/{p[0]}_apres.jpg"):
            o = np.hstack([cv2.imread(f"{CLIPS}/{p[0]}_avant.jpg"), cv2.imread(f"{CLIPS}/{p[0]}_apres.jpg")])
            r.append(contact_sheet.label(o, f"{p[0]} {p[3]:.0f}s", (5, 18), 0.55, thickness=2))
    return contact_sheet.write_pages(r, 24, lambda page: contact_sheet.grid(page, 3), lambda k: f"{D}/work/clips_planche_{k}.jpg", 82)


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier videos", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="*", help="clips to make (default: all those that are missing)")
    p.add_argument(
        "--contact-sheet", "--planche", action="store_true", help="write the before / after contact sheets of the clips already made, and nothing else"
    )
    a = p.parse_args(argv)
    P = clip_list()
    os.makedirs(CLIPS, exist_ok=True)
    if a.contact_sheet:
        files = contact_sheets(P)
        if not files:
            raise SystemExit("no clip is made yet: run `atelier videos` first")
        print("written:", *files)
        return 0
    unknown = sorted(set(a.names) - {x[0] for x in P})
    if unknown:
        raise SystemExit(f"clip not in the list: {', '.join(unknown)}")
    ffmpeg.require()
    Q = [x for x in P if (not a.names or x[0] in a.names)]
    with open(CLIPS + "/catalogue.json", "w") as f:
        json.dump([dict(nom=x[0], source=x[1], debut=round(x[2], 2), duree=round(x[3], 2), son=x[4]) for x in P], f, ensure_ascii=False, indent=0)
    empty = 0
    with ProcessPoolExecutor(6) as ex:
        for k, n in enumerate(ex.map(make_clip, Q)):
            print(k + 1, "/", len(Q), n, flush=True)
            empty += "(empty)" in n
    return 1 if empty else 0


if __name__ == "__main__":
    sys.exit(main())
