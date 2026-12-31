"""viet_c.py: "pop-up book" style: everything is made of paper. The 3D scenes (book, maps, accordion, flaps, wheel, flip book) are rendered by ../blender/paper/*.py and played back by Suite;
here: the two-dimensional views, the folded label for place names, the paper transitions, the writing of scenarios and the launching of Blender in slices.
  Tirage(n)        full-frame photo, very slow push in that starts from a standstill (exact match after a dive of the 3D camera)
  Suite(nom)       frames rendered by Blender, played once, holds on the last one
  Herbier(ns)      whole vertical photos, laid one by one on a page of rice paper, continuous tilted camera; onde=…: the architecture ripples inside its print
  Kaleido(a, b)    photo a folds up into a true kaleidoscope (three mirrors) and unfolds into photo b
  Ondule(n)        architecture with nobody in it ripples gently; fixed edges, protected areas
  transitions      plie (the photo folds like a folding screen), trou (cut-out through layers of paper), languette (the photo slides, pulled by its tab)
A film prepares a scenes.py module (ORDRE, preparer), then: python -m atelier.themes.popup_paper rendre [names] [--taille 1280x720] [--images 10,90] [--refaire]"""

from atelier import paths
import os, sys, json, math, functools, subprocess

_A = paths.A
BL = paths.BLENDER
sys.path[:0] = [BL + "/paper"]
import cv2, numpy as np
from atelier import project
from atelier.core import engine
from PIL import Image, ImageDraw, ImageFont
from atelier.core.engine import lisse, D
from atelier.core.photos import photo, cadre, IDX
from atelier.compose import easing
from atelier.framing import face_guard, window
from atelier.views import full_frame, kaleidoscope, pressed_page, sequence, slow_push, waving_print
from atelier.compose import paste

# names from before the translation, for montages that star-import this module
chemins = paths
projet = project
moteur = engine

engine.BANDES = 0
BASK = "/System/Library/Fonts/Supplemental/Baskerville.ttc"
ROUGE, ENCRE, CREME = (44, 64, 210), (58, 48, 36), (214, 236, 247)


doux = easing.smootherstep


ressort = easing.spring  # ressort(x, k, w): a damped spring released at 0


rapport = window.aspect


# ---------- place-name label: card folded in two that opens
@functools.lru_cache(40)
def _carton(vn, fr, h):
    f1, f2 = ImageFont.truetype(BASK, round(h * 0.50), index=4), ImageFont.truetype(BASK, round(h * 0.285), index=2)
    w = int(max(f1.getlength(vn), f2.getlength(fr)) + h * 0.62)
    im = Image.new("RGB", (w, h), CREME[::-1])
    d = ImageDraw.Draw(im)
    b = max(2, h // 40)
    d.rectangle([h * 0.055, h * 0.055, w - h * 0.055, h - h * 0.055], outline=ROUGE[::-1], width=b)
    d.text((w / 2, h * 0.50), vn, font=f1, fill=ROUGE[::-1], anchor="ms")
    d.text((w / 2, h * 0.835), fr, font=f2, fill=ENCRE[::-1], anchor="ms")
    a = np.asarray(im)[..., ::-1].astype(np.float32)
    g = np.random.default_rng(2).normal(0, 1, (h, w)).astype(np.float32)
    a += (cv2.GaussianBlur(g, (0, 0), 1.2) * 9)[..., None]
    return np.clip(a, 0, 255).astype(np.uint8)


quad = paste.lay_quad  # quad(o, img, Q, ombre, lum): lays an image into a quadrilateral (top-left, top-right, bottom-right, bottom-left), with a drop shadow


def etiquette(o, lieu, t, coin="bg", taille=0.150):
    """lieu = (Vietnamese name, French name and date); the top of the card stands up, then the bottom unfolds"""
    H, W = o.shape[:2]
    h = round(taille * H) // 2 * 2
    a = cv2.resize(_carton(*lieu, h * 2), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    h, w = a.shape[:2]
    x = int(0.045 * W) if coin[1] == "g" else W - w - int(0.045 * W)
    y = int(0.055 * H) if coin[0] == "h" else H - h - int(0.065 * H)
    e1 = min(1.06, ressort((t - 0.15) / 0.55))
    e2 = min(1.05, ressort((t - 0.42) / 0.60))
    c = h // 2
    if e1 <= 0.02:
        return o
    k = (1 - min(1, e1)) * 0.10 * w
    o = quad(o, a[:c], [(x + k, y + c * (1 - e1)), (x + w - k, y + c * (1 - e1)), (x + w, y + c), (x, y + c)], 0.012, 0.97)
    if e2 <= 0.02:
        return o
    k = (1 - min(1, e2)) * 0.06 * w
    return quad(o, a[c:], [(x, y + c), (x + w, y + c), (x + w + k, y + c + (h - c) * e2), (x - k, y + c + (h - c) * e2)], 0.012, 0.80 + 0.22 * min(1, e2))


# ---------- views
class Tirage(slow_push.SlidingPush):
    """full-frame 16:9 photo. z = start and end zoom, d = slide as a fraction of the width, c = centre (x, y) or None (faces)"""

    def label(s, o, t, d):
        return etiquette(o, s.lieu, t - 0.25, s.coin)


_petit = slow_push.small_copy


class Suite(sequence.JoinedSequence):
    """frames rendered by Blender in visuels/<nom>/; plays once, holds on the last one"""

    join = 5  # fin = the Tirage it joins: the last 5 frames (camera stopped) slide towards its exact sharpness

    def __init__(s, nom, fin=None):
        s.nom, s.fin = nom, fin
        s.forme = "suite " + nom


def _nb(nom):
    return len(sequence.frame_files(f"{D}/visuels/{nom}"))


onde = (
    waving_print.ripple
)  # onde(a, t, force, proteger, bord): makes an architecture image ripple; proteger = rectangles (x, y, w, h) as fractions, never moved


class Ondule(waving_print.Rippling, Tirage):
    """architecture with nobody in it ripples gently; fixed edges, protected areas"""

    def label_at(s, o, t):
        return etiquette(o, s.lieu, t, s.coin)


def _page_herbier(W, H, f):
    return pressed_page.page_picture(W, H, f, Herbier.page_keep)  # the corner carrying the AI watermark is cropped out


_vign = pressed_page.fitted_print


_BLANC = np.full((8, 8, 3), (242, 249, 251), np.uint8)


class Herbier(pressed_page.PressedPage):
    """whole photos (preferably vertical) on the page of dried flowers, each one lands with its shadow; the camera drifts without stopping"""

    default_page = "visuels/herbier.png"
    page_keep = 0.93  # the corner carrying the AI watermark is cropped out


class Kaleido(kaleidoscope.Kaleidoscope):
    """true three-mirror kaleidoscope: every point is folded back into an equilateral triangle by reflections. At first the triangle is larger than the screen (photo a intact), it shrinks and turns, then grows again on photo b.
    mele = round image (V_…) blended in the middle"""

    def still(s, n):
        return Tirage(n, (1.003, 1.003))


# ---------- paper transitions
from atelier.wipes import openings, page_moves


def plie(A, B, e, n=6):
    """photo A folds like a folding screen towards the left and uncovers B"""
    return page_moves.fold_screen(A, B, e, quad, n)


_fleur = openings.flower


def trou(A, B, e):
    """a lotus-shaped hole opens in the page, through three thicknesses of coloured paper; each layer casts a shadow on the next"""
    return openings.flower_hole(A, B, e, ((189, 187, 108), (55, 164, 240), CREME))


def languette(A, B, e):
    """the red tab is pulled: photo A leaves through the right, B was underneath"""
    return page_moves.pull_tab(A, B, e, ROUGE)


engine.EXTRA.update(plie=plie, trou=trou, languette=languette)


# ---------- check
def controle(L, marge=(0.30, 0.50, 0.20)):
    """faces (hair included) cut at the start or at the end of the move -> list"""
    return slow_push.cut_at_ends(L, Tirage, marge)


# ---------- scenarios and launching Blender
def texture(nom, img):
    d = D + "/work/bl/tex"
    os.makedirs(d, exist_ok=True)
    f = f"{d}/{nom}.jpg"
    cv2.imwrite(f, img, [cv2.IMWRITE_JPEG_QUALITY, 96])
    return f


def tex_tirage(v, L=2560):
    return texture(f"{v.n}_{L}", v.nu(0.0, L, L * 9 // 16))


def tex_recadre(n, r, L=1400):
    a = photo(n, 4000)
    H, W = a.shape[:2]
    a = a[int(r[1] * H) : int(r[3] * H), int(r[0] * W) : int(r[2] * W)]
    k = min(1.0, L / max(a.shape[:2]))
    a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    return texture(f"{n}_{int(r[0] * 100)}", a), a.shape[1] / a.shape[0]


def _tour(cmd):
    """one run through seul.sh, requested as soon as the slot is free; then a pause to let the other films through"""
    import time

    while True:
        while os.path.isdir("/tmp/atelier_seul"):
            time.sleep(0.003)
        p = subprocess.Popen(paths.QUEUE + cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        l = p.stdout.readline()
        if "attends" in l:
            p.terminate()
            p.wait()
            continue  # another job took the slot: go back to watching
        r = l + p.stdout.read()
        p.wait()
        time.sleep(4)
        return r


def rendre(scenes, noms, W, H, spp=32, images=None, tranche=130, refaire=False):
    """scenes = {name: (script, scenario, duration in s)}; images = single frames (trial) in work/bl/essai_<nom>. Each slice goes through seul.sh"""
    lot = []
    for n in noms:
        script, S, dur = scenes[n]
        f = f"{D}/work/bl/{n}.json"
        json.dump(S, open(f, "w"))
        out = f"{D}/visuels/{n}" if images is None else f"{D}/work/bl/essai_{n}"
        N = math.ceil(dur * 30)
        T = (
            [(i, min(N, i + tranche)) for i in range(0, N, tranche)]
            if images is None
            else [(i if i >= 0 else N + i, (i if i >= 0 else N + i) + 1) for i in images]
        )
        cmd = [
            ["blender", "-b", "-P", f"{BL}/{script}", "--", f, out, str(a), str(b), str(W), str(H), str(spp)]
            + (["--refaire"] if refaire or images is not None else [])
            for a, b in T
        ]
        if images is None:
            cmd = [c for c, (a, b) in zip(cmd, T) if refaire or not all(os.path.exists(f"{out}/{i:04d}.jpg") for i in range(a, b))]
        else:
            lot += cmd
            continue
        for c in cmd:
            e = [l for l in _tour(c).splitlines() if "Error" in l or l.startswith("  File")]
            if e:
                print(n, "\n".join(e[:12]))
                break
        print(n, len([x for x in os.listdir(out) if len(x) == 8]) if os.path.isdir(out) else 0, "/", N, flush=True)
    if lot:
        print(
            "\n".join(
                [
                    l
                    for l in _tour(["zsh", "-c", " ; ".join(" ".join(f"'{x}'" for x in c) for c in lot)]).splitlines()
                    if "Error" in l or l.startswith("  File") or l.startswith("image")
                ]
            )
        )  # trials: everything in a single turn of the queue


if __name__ == "__main__":
    sys.modules["viet_c"] = sys.modules["atelier.themes.popup_paper"] = sys.modules["__main__"]
    import scenes

    a = sys.argv[2:]
    W, H = map(int, a[a.index("--taille") + 1].split("x")) if "--taille" in a else (1280, 720)
    im = [int(x) for x in a[a.index("--images") + 1].split(",")] if "--images" in a else None
    noms = [x for x in a if x in scenes.ORDRE] or scenes.ORDRE
    rendre(scenes.preparer(noms), noms, W, H, 32, im, refaire="--refaire" in a)
