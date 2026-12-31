"""A demo film made from nothing: drawn landscapes, synthetic music.

    atelier demo MyTrial

It lets you try Atelier without any personal photo, and it is the fixture of the tests: everything is
computed from a seed, so it is identical from one machine to the next. The photo index, which
`atelier index` normally gets from Apple Vision, is written here directly.
"""

import json
import os
import shutil
import wave

import cv2
import numpy as np

from atelier import paths

PALETTES = [  # upper sky, lower sky, far mountain, near mountain, subject (BGR)
    ((150, 90, 40), (200, 170, 120), (140, 110, 90), (60, 70, 50), (40, 60, 220)),
    ((120, 60, 90), (120, 150, 240), (110, 80, 110), (50, 40, 60), (60, 200, 240)),
    ((190, 150, 80), (230, 220, 200), (170, 150, 130), (70, 90, 80), (50, 170, 60)),
    ((60, 40, 30), (90, 110, 200), (70, 60, 80), (30, 30, 40), (230, 230, 240)),
]


def landscape(i, width=1800, height=1200, seed=1):
    """A drawn landscape, the box (x, y, w, h as fractions of the image) of its subject, a balloon, and its mask."""
    rng = np.random.default_rng(seed * 1000 + i)
    top, bottom, far, near, subject = PALETTES[i % len(PALETTES)]
    y = np.linspace(0, 1, height, dtype=np.float32)[:, None, None]
    img = np.float32(top) * (1 - y) + np.float32(bottom) * y
    img = np.repeat(img, width, axis=1)
    cx, cy = int(width * rng.uniform(0.2, 0.8)), int(height * rng.uniform(0.15, 0.4))
    cv2.circle(img, (cx, cy), height // 14, (215, 240, 255), -1, cv2.LINE_AA)
    x = np.arange(width)
    for colour, base, amplitude in ((far, 0.52, 0.16), (near, 0.70, 0.12)):
        ridge = sum(np.sin(x / width * 2 * np.pi * f + rng.uniform(0, 6)) / f for f in (1.5, 3, 7, 13))
        ridge = (base - amplitude * (ridge - ridge.min()) / (np.ptp(ridge) + 1e-6)) * height
        pts = np.int32(np.column_stack([np.r_[x, width - 1, 0], np.r_[ridge, height, height]]))
        cv2.fillPoly(img, [pts], colour, cv2.LINE_AA)
    img += rng.normal(0, 3, img.shape).astype(np.float32)
    r = height // 9
    sx, sy = int(width * rng.uniform(0.25, 0.75)), int(height * rng.uniform(0.45, 0.62))
    cv2.circle(img, (sx, sy), r, subject, -1, cv2.LINE_AA)
    cv2.circle(img, (sx - r // 3, sy - r // 3), r // 4, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.line(img, (sx, sy + r), (sx, sy + 2 * r), (40, 40, 40), max(2, r // 14), cv2.LINE_AA)
    box = [round((sx - r) / width, 3), round((sy - r) / height, 3), round(2 * r / width, 3), round(3 * r / height, 3)]
    mask = np.zeros((height, width), np.uint8)
    cv2.circle(mask, (sx, sy), r, 255, -1, cv2.LINE_AA)
    return np.clip(img, 0, 255).astype(np.uint8), box, mask


def music(file_name, seconds=40, bpm=120, seed=1, rate=44100):
    """A simple but clean track for rhythm analysis: kick drum on every beat, bass, hi-hat."""
    n = int(seconds * rate)
    t = np.arange(n) / rate
    beat = 60 / bpm
    phase = t % beat
    kick = np.sin(2 * np.pi * (55 + 90 * np.exp(-phase * 30)) * phase) * np.exp(-phase * 9)
    accent = ((t // beat) % 4 == 0) * 0.5 + 0.7
    bass = np.sin(2 * np.pi * np.choose((t // (beat * 4)).astype(int) % 4, [55, 65.4, 49, 73.4]) * t) * 0.25
    rng = np.random.default_rng(seed)
    offbeat = (t + beat / 2) % beat
    hihat = rng.normal(0, 1, n) * np.exp(-offbeat * 60) * 0.12
    sound = (kick * accent * 0.7 + bass + hihat) * np.minimum(1, np.minimum(t / 0.05, (seconds - t) / 1.5))
    pcm = (np.clip(sound, -1, 1) * 30000).astype(np.int16)
    with wave.open(file_name, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.repeat(pcm, 2).tobytes())


def create(folder, photos=12, seconds=40, bpm=120, seed=1):
    """Build the demo film in `folder` (which must not exist) and return its path."""
    folder = os.path.abspath(folder)
    if os.path.exists(folder):
        raise FileExistsError(f"'{folder}' already exists")
    shutil.copytree(paths.TEMPLATE, folder, ignore=shutil.ignore_patterns(".DS_Store", ".gardien", ".keep"))
    for d in ("originaux", "musique", "visuels", "work/vignettes", "work/masques"):
        os.makedirs(f"{folder}/{d}", exist_ok=True)
    with open(f"{folder}/work/index.jsonl", "w") as index:
        for i in range(photos):
            upright = i % 5 == 3
            img, box, mask = landscape(i, *((1200, 1800) if upright else (1800, 1200)), seed=seed)
            name = f"DEMO_{i + 1:04d}"
            cv2.imwrite(f"{folder}/originaux/{name}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(f"{folder}/work/masques/{name}.png", mask)
            h, w = img.shape[:2]
            cv2.imwrite(f"{folder}/work/vignettes/{name}.jpg", cv2.resize(img, (w * 400 // max(w, h), h * 400 // max(w, h)), interpolation=cv2.INTER_AREA))
            record = dict(
                f=name + ".jpg",
                W=w,
                H=h,
                w=w,
                h=h,
                ori=1,
                date=f"2024:05:{1 + i // 4:02d} {8 + i % 4:02d}:{i:02d}:00",
                beau=round(0.2 + 0.05 * ((i * 7) % 11), 3),
                utile=False,
                mots=[["mountain", 0.9]],
                visages=[],
                gens=[],
                att=[box],
                obj=[box],
            )
            index.write(json.dumps(record) + "\n")
    music(f"{folder}/musique/DEMO.wav", seconds, bpm, seed)
    return folder


paysage, musique = landscape, music  # French names from before the translation


def creer(dossier, photos=12, secondes=40, bpm=120, graine=1):
    return create(dossier, photos, secondes, bpm, graine)


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    print("created:", create(sys.argv[1]))
    print("next: cd into that folder, then  atelier rhythm  and  atelier preview")
