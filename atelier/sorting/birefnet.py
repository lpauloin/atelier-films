"""Cut out the subject of a list of images with the BiRefNet model: one grey-level mask per image.

    atelier matte LIST        (or: atelier birefnet LIST)

LIST: a text file, one line per image, "path of the image <tab> path of the mask.png". An image whose mask
already exists is skipped: the command can be run again without redoing anything.

Writes every mask at the size of its image (white = subject), creating its folder if needed. For the
photos of a film, the masks go to work/masques/<name>.png.

The model (ZhengPeng7/BiRefNet, MIT licence) is downloaded from Hugging Face on the first run (about 1 GB,
kept in ~/.cache/huggingface) and read from there afterwards. It needs `torch` and `transformers`:
`pip install "atelier-films[ia]"`. The computation uses the graphics card: it goes through the queue.

For a finer cutout of one given photo (two passes), see `atelier cutout_fine`.
"""

import argparse
import functools
import os
import sys
import time

import cv2
import numpy as np

MODEL = "ZhengPeng7/BiRefNet"
SIDE = 1024  # the model looks at a square image of 1024 pixels
MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # ImageNet normalisation, in red, green, blue
STD = np.array([0.229, 0.224, 0.225], np.float32)
BATCH = 1  # images per pass through the model


@functools.lru_cache(1)
def model():
    """Return (the BiRefNet network ready to compute, the device "mps" or "cpu"); loaded once, the first time it is asked for."""
    try:
        import torch
        from transformers import AutoModelForImageSegmentation
    except ImportError as e:
        raise SystemExit(f'the cutout needs torch and transformers ({e}): pip install "atelier-films[ia]"') from None
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    try:
        network = AutoModelForImageSegmentation.from_pretrained(MODEL, trust_remote_code=True)
    except OSError as e:
        raise SystemExit(
            f"cutout model missing: {MODEL} is neither in the Hugging Face cache nor downloadable.\nConnect to the Internet for the first run (about 1 GB), then run again.\n({e})"
        ) from None
    return network.half().to(device).eval(), device


def model_input(image):
    """Return the BGR image as the model expects it: square, in normalised red-green-blue, channels first."""
    rgb = cv2.cvtColor(cv2.resize(image, (SIDE, SIDE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return ((rgb.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)


def probabilities(images):
    """Return, for each BGR image, the 1024 x 1024 map of the probability (0 to 1) of belonging to the subject."""
    import torch

    network, device = model()
    x = np.stack([model_input(a) for a in images])
    with torch.no_grad():
        return network(torch.from_numpy(x).to(device).half())[-1].sigmoid()[:, 0].float().cpu().numpy()


def read_list(path):
    """Return [(image, mask)] for the lines of the list whose mask is still to be made."""
    if not os.path.isfile(path):
        raise SystemExit(f'list not found: {path}\nexpected: a text file, one line "image<tab>mask.png" per image')
    with open(path, encoding="utf-8") as lines:
        pairs = [line.rstrip("\n").split("\t") for line in lines if line.strip()]
    for i, p in enumerate(pairs):
        if len(p) != 2:
            raise SystemExit(f'{path}, line {i + 1}: expected "image<tab>mask.png", read "{" ".join(p)}"')
    return [(image, mask) for image, mask in pairs if not os.path.exists(mask)]


def cut_out_list(pairs, batch=BATCH):
    """Write the mask of every (image, mask); return the number of masks written."""
    for image, _ in pairs:
        if not os.path.isfile(image):
            raise SystemExit(f"image not found: {image}")
    start = time.time()
    for i in range(0, len(pairs), batch):
        images = [cv2.imread(image) for image, _ in pairs[i : i + batch]]
        for a, (image, _) in zip(images, pairs[i : i + batch]):
            if a is None:
                raise SystemExit(f"unreadable image: {image}")
        for a, q, (_, mask) in zip(images, probabilities(images), pairs[i : i + batch]):
            os.makedirs(os.path.dirname(os.path.abspath(mask)), exist_ok=True)
            if not cv2.imwrite(mask, cv2.resize((q * 255).astype(np.uint8), a.shape[1::-1], interpolation=cv2.INTER_LINEAR)):
                raise SystemExit(f"cannot write {mask}")
        if i % 200 == 0:
            print(i, "/", len(pairs), round(time.time() - start), "s", flush=True)
    return len(pairs)


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier matte", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("list", metavar="LIST", help='text file: one line "image<tab>mask.png" per image')
    a = p.parse_args(argv)
    pairs = read_list(a.list)
    if not pairs:
        print("0 images: every mask of the list already exists")
        return 0
    start = time.time()
    print(cut_out_list(pairs), "images", round(time.time() - start, 1), "s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
