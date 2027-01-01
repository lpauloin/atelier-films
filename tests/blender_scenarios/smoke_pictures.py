"""smoke_pictures.py: the drawn pictures and prepared folders that the smoke scenarios of the Blender scenes read.

Nothing here is a real photo: gradients, a disc, a square, a number. `make(work)` fills the folder Blender is started
from (the scenarios name these files with relative paths); `textures(folder)` draws the textures that two scenes read
next to their own script. Used by tests/test_blender_scenes.py and by make_scenarios.py.
"""

import json
import os

import cv2
import numpy as np


def photo(i, w=480, h=270):
    """a 16:9 "photo" number i (BGR)"""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    a = np.zeros((h, w, 3), np.float32)
    a[..., 0] = 90 + 80 * np.sin(x / w * 3 + i)
    a[..., 1] = 120 + 90 * (y / h)
    a[..., 2] = 200 - 120 * (y / h) + 30 * np.cos(i)
    a = np.clip(a, 0, 255).astype(np.uint8)
    cv2.circle(a, (int(w * (0.3 + 0.05 * i)), int(h * 0.45)), h // 5, (40 + 25 * i, 200, 250 - 20 * i), -1)
    cv2.rectangle(a, (int(w * 0.6), int(h * 0.5)), (int(w * 0.85), int(h * 0.9)), (230, 60 + 20 * i, 60), -1)
    cv2.putText(a, str(i), (w // 2 - 20, h // 2 + 20), 0, 2.0, (255, 255, 255), 4, 16)
    return a


def cutout(i, w=200, h=300):
    """a standing "person" number i on a transparent background (BGRA)"""
    a = np.zeros((h, w, 4), np.uint8)
    cv2.circle(a, (w // 2, h // 5), h // 8, (150, 180, 230, 255), -1)
    cv2.ellipse(a, (w // 2, int(h * 0.62)), (w // 4, int(h * 0.33)), 0, 0, 360, (60 + 40 * i, 90, 220 - 30 * i, 255), -1)
    return a


def make(work):
    """Fill `work` with everything the scenarios name: img/, work/scenes/, video/, gallery/, prints/."""
    d = work + "/img"
    for f in (d, work + "/work/scenes", work + "/video", work + "/gallery", work + "/prints"):
        os.makedirs(f, exist_ok=True)
    for i in range(1, 9):
        cv2.imwrite(f"{d}/p{i}.jpg", photo(i))
        cv2.imwrite(f"{d}/p{i}.png", photo(i))
    for i in range(1, 5):
        cv2.imwrite(f"{d}/c{i}.png", cutout(i))
        cv2.imwrite(f"{d}/c{i}_full.png", cutout(i)[..., :3])
    m = np.zeros((270, 480), np.uint8)
    cv2.ellipse(m, (240, 150), (120, 100), 0, 0, 360, 255, -1)
    cv2.imwrite(f"{d}/mask.png", m)
    sky = np.zeros((128, 256, 3), np.uint8)  # night picture, horizon at 2/3 of its height
    sky[:] = (90, 40, 20)
    sky[80:] = (60, 80, 160)
    cv2.imwrite(f"{d}/sky.png", sky)
    mountain = np.zeros((200, 480, 4), np.uint8)  # the mountain behind the door of the temple, transparent sky
    cv2.fillPoly(mountain, [np.int32([(0, 200), (120, 60), (200, 120), (300, 20), (480, 200)])], (235, 225, 215, 255))
    cv2.imwrite(f"{d}/mountain.png", mountain)
    # board game: bright and pale board, and the 16-bit picture of the rank of each square
    cv2.imwrite(f"{d}/board_vivid.png", photo(3))
    cv2.imwrite(f"{d}/board_pale.png", (photo(3) * 0.5 + 120).astype(np.uint8))
    cv2.imwrite(f"{d}/board_rank.png", (np.arange(480)[None, :] // 48 + (np.arange(270)[:, None] // 90) * 10).astype(np.uint16) * 900)
    # standing title: the mesh of the "letters" (a plain slab), as atelier.image.lettering writes it
    v = np.array([(x, y, z) for z in (0.0, 0.2) for x, y in ((-1.5, 0), (1.5, 0), (1.5, 1), (-1.5, 1))], np.float32)
    q = np.array([(4, 5, 6, 7), (3, 2, 1, 0), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], np.int32)
    np.savez_compressed(f"{d}/title_mesh.npz", v=v, f=q, nf=2, width=3.0)
    # depth maps of the photos in relief (metres) and of the layer inside a glass bubble
    y, x = np.mgrid[0:60, 0:80].astype(np.float32)
    bump = np.exp(-((x - 40) ** 2 + (y - 33) ** 2) / 300)
    np.save(f"{d}/z_far.npy", np.full((8, 12), 6.3, np.float32))
    np.save(f"{d}/z_near.npy", (5.0 - 0.4 * bump).astype(np.float32))
    np.save(f"{d}/z_bubble.npy", (0.9 - 0.15 * bump).astype(np.float32))
    writing = np.zeros((120, 480), np.uint8)  # a "text" traced on the ground of a landscape: white = the line
    cv2.putText(writing, "SUMMIT", (30, 90), 0, 3.0, 255, 9, 16)
    cv2.imwrite(f"{d}/writing.png", writing)
    for i in (1, 2):  # the prints that cross the suspension bridge
        cv2.imwrite(f"{work}/work/scenes/tx_p{i}.jpg", photo(i))
    for i in range(1, 4):  # the frames of a "video"
        cv2.imwrite(f"{work}/video/{i:04d}.jpg", photo(i))
    for i in range(1, 5):  # the prints of the corridor
        cv2.imwrite(f"{work}/prints/{i:02d}.jpg", photo(i))
    # niche gallery: what atelier/scenes/niche_gallery.py prepares (rock face 12 m x 4 m, three niches, the last one is the final)
    g = work + "/gallery"
    PPM, HM, LM, DEPTH = 20, 4, 12, 0.5
    relief = np.zeros((HM * PPM, LM * PPM), np.float32)
    N = [dict(x=2.0 + 3.0 * i, w=1.6, z0=1.2, z1=2.4, f=f"n{i}.jpg") for i in range(3)]
    for i, n in enumerate(N):
        relief[int((HM - n["z1"]) * PPM) : int((HM - n["z0"]) * PPM), int((n["x"] - n["w"] / 2) * PPM) : int((n["x"] + n["w"] / 2) * PPM)] = DEPTH
        cv2.imwrite(f"{g}/n{i}.jpg", photo(i + 1))
    np.save(f"{g}/relief.npy", relief)
    cv2.imwrite(f"{g}/rock_face.jpg", np.full((80, 240, 3), (150, 170, 190), np.uint8))
    cv2.imwrite(f"{g}/grain.png", (np.random.default_rng(1).random((64, 64)) * 255).astype(np.uint8))
    json.dump(dict(niches=N[:2], end=N[2], DEPTH=DEPTH, ZC=1.8, PPM=PPM, HM=HM, LM=LM), open(f"{g}/scene.json", "w"))


def textures(folder):
    """The textures that nature/savanna.py and nature/railway_track.py read in tex/ next to the script (a film brings its own)."""
    os.makedirs(folder, exist_ok=True)
    for n in ("mother_calf", "giraffe", "elephant", "giraffe2"):
        cv2.imwrite(f"{folder}/{n}.png", cutout(1))
    r = np.random.default_rng(2)
    for n in ("gravel_floor_02", "gravel_stones"):
        cv2.imwrite(f"{folder}/{n}_diff_2k.jpg", (r.random((64, 64, 3)) * 120 + 60).astype(np.uint8))
        cv2.imwrite(f"{folder}/{n}_nor_gl_2k.jpg", np.full((64, 64, 3), (255, 128, 128), np.uint8))
