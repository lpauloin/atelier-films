"""The one builder of contact sheets: labels, captioned cells, grids, pages, and writing an image with a check.

A library for every tool that lays images side by side to be looked at; it is not run on its own, and it knows
nothing about a film.

    from atelier.sheets import contact_sheet

    tile = contact_sheet.label(image, contact_sheet.timestamp(125.3), (5, 16))       # "2:05.3" written in yellow
    tile = contact_sheet.banner(image, "12 2.0s crossfade FullFrame DEMO_0003")          # the same on a black strip
    cell = contact_sheet.cell(contact_sheet.fitted(photo, 256, 171), 256, 190, "DSCF1234", (3, 185))
    sheet = contact_sheet.grid(tiles, 5)                                             # rows of 5, padded with black
    sheet = contact_sheet.fixed_grid(captioned, 8, 6, 316, 211, band=18, baseline=13)  # 8 x 6 cells with captions under
    files = contact_sheet.write_pages(tiles, 35, lambda page: contact_sheet.grid(page, 5), lambda n: f"sheet_{n}.jpg")
    contact_sheet.write("work/sheet.jpg", sheet, quality=88)

Colours are (blue, green, red), as OpenCV reads them. Pixel sizes are those of the sheet, which is made to be read
on a screen: they do not depend on the size of a film.
"""

import os

import cv2
import numpy as np

YELLOW = (0, 255, 255)  # labels written over an image
CAPTION = (120, 230, 255)  # pale yellow of the captions of the summary sheets
SHEET_CAPTION = (90, 230, 255)  # the one of the fixed-grid sheets, slightly stronger
GAP = 4  # pixels between two columns of a fixed-grid sheet
CELL_GREY, SHEET_GREY = 24, 25  # background of a captioned cell; of a fixed-grid sheet
FONT = cv2.FONT_HERSHEY_SIMPLEX


def timestamp(seconds, decimals=1):
    """Return "2:05.3": minutes, two-digit seconds, then `decimals` digits."""
    return f"{int(seconds // 60)}:{seconds % 60:0{decimals + 3 if decimals else 2}.{decimals}f}"


def label(image, text, origin, scale=0.45, color=YELLOW, thickness=1, smooth=True, outline=0):
    """Write `text` on the image itself, its baseline starting at `origin` (x, y), and return the image.

    smooth: anti-aliased letters; outline: thickness of a black edge drawn under the letters (0: none)."""
    line = cv2.LINE_AA if smooth else cv2.LINE_8
    if outline:
        cv2.putText(image, text, origin, FONT, scale, (0, 0, 0), outline, line)
    cv2.putText(image, text, origin, FONT, scale, color, thickness, line)
    return image


def banner(image, text, height=18, origin=(4, 13), scale=0.40, color=YELLOW):
    """Blacken the top `height` pixels of the image itself, write `text` there, and return the image."""
    cv2.rectangle(image, (0, 0), (image.shape[1], height), (0, 0, 0), -1)
    return label(image, text, origin, scale, color)


def fitted(image, width, height, interpolation=cv2.INTER_AREA):
    """Return the image scaled to fit entirely inside width x height."""
    h, w = image.shape[:2]
    e = min(width / w, height / h)
    return cv2.resize(image, (int(w * e), int(h * e)), interpolation=interpolation)


def cell(image, width, height, text, origin, scale=0.42, color=CAPTION):
    """Return a dark grey cell of width x height: the image in the top left corner, the caption written at `origin` (x, y of its baseline)."""
    o = np.full((height, width, 3), CELL_GREY, np.uint8)
    o[: image.shape[0], : image.shape[1]] = image[:height, :width]
    return label(o, text, origin, scale, color)


def grid(tiles, columns, rows=None):
    """Return same-size tiles glued in rows of `columns`; the last row is padded with black tiles. `rows` forces the number of rows."""
    tiles = list(tiles)
    if not tiles:
        raise ValueError("a contact sheet needs at least one image")
    blanks = -len(tiles) % columns if rows is None else rows * columns - len(tiles)
    tiles += [np.zeros_like(tiles[0])] * blanks
    return np.vstack([np.hstack(tiles[i : i + columns]) for i in range(0, len(tiles), columns)])


def fixed_grid(captioned, columns, rows, width, height, band, baseline, scale=0.42, color=SHEET_CAPTION):
    """Return one sheet of columns x rows cells on a dark grey background; `captioned` yields (image, caption) pairs.

    Each image is scaled to fit inside width x height, above a band of `band` pixels where its caption is written
    (its baseline `baseline` pixels below the image). Cells are GAP pixels apart; those left empty stay grey.
    The pairs beyond columns x rows are not read."""
    o = np.full((rows * (height + band), columns * (width + GAP), 3), SHEET_GREY, np.uint8)
    for i, (a, caption) in zip(range(columns * rows), captioned):
        k = min(width / a.shape[1], height / a.shape[0])
        a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)[:height, :width]
        y, x = i // columns * (height + band), i % columns * (width + GAP)
        o[y : y + a.shape[0], x : x + a.shape[1]] = a
        label(o, caption, (x + 2, y + height + baseline), scale, color)
    return o


def write(path, image, quality=None):
    """Write an image, creating its folder, and return its path; stop with a message if writing fails (OpenCV itself stays silent).

    quality: the one of a JPEG file (95 when not given)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    try:
        written = cv2.imwrite(path, image, [cv2.IMWRITE_JPEG_QUALITY, quality] if quality else [])
    except cv2.error:  # unknown extension
        written = False
    if not written:
        raise SystemExit(f"cannot write {path}")
    return path


def write_pages(items, per_page, build, path, quality=None, start=0):
    """Cut `items` into pages of `per_page`, write `build(page)` as `path(number)` from page `start` on; return the files written."""
    written = []
    for number in range(start, (len(items) - 1) // per_page + 1):
        written.append(write(path(number), build(items[number * per_page : (number + 1) * per_page]), quality))
    return written
