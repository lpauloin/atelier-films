"""roc_galerie.py (run from the film folder): prepares then renders in Blender the friends' dovecote — a tuff rock face carved with niches painted in red, a portrait at the back of each niche;
the camera travels along it by lamplight and ends full frame on the last photo.

`preparer` writes what the Blender script needs into work/roc_galerie/<nom>: the photos framed for the niches, the relief of the rock face (relief.npy), its grain, its painted color
(paroi.jpg) and the description of the scene (scene.json). The main program then runs Blender on blender/architecture/niche_gallery.py.

usage: python roc_galerie.py nom images L H [--essai i] NICHE… FINALE   with nom = name of the view, images = number of frames, L H = width and height in pixels,
--essai i = test render of only the frames i (numbers separated by commas), written to work/essais/gal_<nom> instead, NICHE = name[:p|l[:zoom[:cx,cy]]] (p = portrait, l = landscape),
FINALE = the last photo   ->  visuels/<nom>/0001.jpg…  (to be shown with roc.Galerie(nom))"""

import sys, os, subprocess, cv2, numpy as np, json, math, shutil
from atelier import project
from atelier.themes import carved_stone
from atelier.themes.carved_stone import cad, pierre, _bruit, ROUGE, visages_coupes, fenetre_de

# names from before the translation, for montages that star-import this module
projet = project
roc = carved_stone

PPM = 80  # relief points per meter
HM = 3.3  # height of the rock face (m)
ZC = 1.60  # height of the center of the niches
PROF = 0.42  # depth of the niches


def preparer(nom, niches, finale, W, H):
    d = f"{project.D}/work/roc_galerie/{nom}"
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    x = 2.6
    N = []
    for i, spec in enumerate(niches):
        p = spec.split(":")
        n, sens = p[0], (p[1] if len(p) > 1 and p[1] else "p")
        z = float(p[2]) if len(p) > 2 and p[2] else 1.0
        anc = tuple(float(v) for v in p[3].split(",")) if len(p) > 3 else None
        w, h = (0.98, 1.30) if sens == "p" else (1.48, 1.11)
        pw, ph = int(w * 760), int(h * 760)
        cv2.imwrite(f"{d}/p{i:02d}.jpg", cad(n, pw, ph, z, anc), [cv2.IMWRITE_JPEG_QUALITY, 95])
        c = visages_coupes(n, *fenetre_de(n, pw, ph, z, anc))
        if c:
            print("!! visage coupé dans la niche", n, c)
        N.append(dict(x=x + w / 2, w=w, h=h, f=f"p{i:02d}.jpg"))
        x += w + 0.62
    x += 0.9
    wf, hf = 2.0, 2.0 * H / W
    cv2.imwrite(f"{d}/fin.jpg", cad(finale, max(W, 1920), max(H, 1080), 1.0), [cv2.IMWRITE_JPEG_QUALITY, 96])
    F = dict(x=x + wf / 2, w=wf, h=hf, f="fin.jpg")
    LM = x + wf + 3.0
    nx, nz = int(LM * PPM), int(HM * PPM)
    prof = np.zeros((nz, nx), np.float32)
    cadreR = np.zeros((nz * 2, nx * 2), np.float32)  # red paint, at 2 x the resolution of the relief

    def px(xm, zm, k=1):
        return xm * PPM * k, (HM - zm) * PPM * k

    for j, c in enumerate(N + [F]):
        der = j == len(N)
        x0, x1 = c["x"] - c["w"] / 2 - 0.03, c["x"] + c["w"] / 2 + 0.03
        z0, z1 = ZC - c["h"] / 2 - 0.03, ZC + c["h"] / 2 + 0.03
        fl = 0.0 if der else c["w"] * 0.30  # rise of the arch above the photo
        m = np.zeros((nz, nx), np.uint8)
        a, b = px(x0, z1), px(x1, z0)
        cv2.rectangle(m, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), 255, -1)
        if fl:
            cv2.ellipse(m, (int((a[0] + b[0]) / 2), int(a[1])), (int((b[0] - a[0]) / 2), int(fl * PPM)), 0, 180, 360, 255, -1)
        prof = np.maximum(prof, m.astype(np.float32) / 255 * PROF)
        m2 = cv2.resize(m, (nx * 2, nz * 2), interpolation=cv2.INTER_LINEAR)
        k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.10 * PPM * 2) | 1,) * 2)
        k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.14 * PPM * 2) | 1,) * 2)
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.30 * PPM * 2) | 1,) * 2)
        k4 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.34 * PPM * 2) | 1,) * 2)
        cadreR = np.maximum(cadreR, (cv2.dilate(m2, k2) - cv2.dilate(m2, k1)).astype(np.float32) / 255)  # first painted line
        cadreR = np.maximum(cadreR, (cv2.dilate(m2, k4) - cv2.dilate(m2, k3)).astype(np.float32) / 255)  # second painted line
        cnt, _ = cv2.findContours(
            cv2.dilate(m2, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.22 * PPM * 2) | 1,) * 2)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        pts = cnt[0][:, 0, :]
        pas = int(0.13 * PPM * 2)
        for q in range(0, len(pts) - pas // 2, pas):  # between the two lines: triangles, as on the dovecotes of the Çat valley
            p0 = pts[q]
            r = 0.045 * PPM * 2
            cv2.fillPoly(cadreR, [np.int32([[p0[0] - r, p0[1] + r * 0.8], [p0[0] + r, p0[1] + r * 0.8], [p0[0], p0[1] - r]])], 1.0, cv2.LINE_AA)
        c.update(z0=ZC - c["h"] / 2, z1=ZC + c["h"] / 2)
    prof = cv2.GaussianBlur(prof, (0, 0), 1.6)
    rel = prof + 0.05 * _bruit(nz, nx, 90, 3) + 0.022 * _bruit(nz, nx, 26, 4) + 0.006 * _bruit(nz, nx, 5, 5)
    rel[:, :] += np.clip((np.arange(nz, dtype=np.float32)[:, None] - nz * 0.86) / (nz * 0.14), 0, 1) ** 2 * -0.25  # the foot of the rock face juts out a little
    np.save(f"{d}/relief.npy", rel.astype(np.float32))
    K = 3  # the paint and the grain: 3 x the resolution of the relief
    cadreR = cv2.resize(cadreR, (nx * K, nz * K), interpolation=cv2.INTER_LINEAR)
    g = np.random.default_rng(3)
    br = g.random((nz * K, nx * K), dtype=np.float32)
    L = int(0.055 * PPM * K) | 1  # pick marks: short slanted strokes
    ker = np.zeros((L, L), np.float32)
    cv2.line(ker, (0, L - 1), (int(L * 0.45), 0), 1.0, 1)
    pic = cv2.filter2D(br, -1, ker / ker.sum())
    pic = cv2.GaussianBlur(pic, (0, 0), 0.8)
    pic = np.clip((pic - pic.mean()) / (pic.std() * 2.2), -1, 1)
    gros = _bruit(nz * K, nx * K, 14, 8) + 0.5 * _bruit(nz * K, nx * K, 5, 9)
    grain = np.clip(0.5 + 0.30 * pic + 0.35 * gros, 0, 1)
    cv2.imwrite(f"{d}/grain.png", (grain * 255).astype(np.uint8))
    coul = pierre(nz * K, nx * K, 9, 2.0).copy()
    coul *= (1 + 0.12 * _bruit(nz * K, nx * K, 400, 7) + 0.09 * pic + 0.10 * gros)[..., None]
    suie = cv2.GaussianBlur(cv2.resize(np.clip(prof / PROF, 0, 1), (nx * K, nz * K)), (0, 0), 14)
    coul *= (1 - 0.30 * suie)[..., None]
    usure = np.clip(0.80 + 1.6 * _bruit(nz * K, nx * K, 9, 11) + 0.8 * _bruit(nz * K, nx * K, 40, 12) + 0.5 * pic, 0.15, 1.0)
    kr = (cv2.GaussianBlur(cadreR, (0, 0), 1.2) * usure * 0.80)[..., None]
    coul = coul * (1 - kr) + ROUGE * 1.05 * kr
    cv2.imwrite(f"{d}/paroi.jpg", np.clip(coul, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 93])
    json.dump(dict(niches=N, fin=F, LM=LM, HM=HM, PPM=PPM, ZC=ZC, PROF=PROF), open(f"{d}/scene.json", "w"))
    return d


if __name__ == "__main__":
    a = sys.argv[1:]
    essai = None
    if "--essai" in a:
        i = a.index("--essai")
        essai = a[i + 1]
        del a[i : i + 2]
    nom, nf, W, H = a[0], int(a[1]), int(a[2]), int(a[3])
    d = preparer(nom, a[4:-1], a[-1], W, H)
    out = f"{project.D}/visuels/{nom}" if essai is None else f"{project.D}/work/essais/gal_{nom}"
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    r = subprocess.run(
        ["blender", "-b", "-P", project.BLENDER + "/architecture/niche_gallery.py", "--", d, out, str(nf), str(W), str(H)] + ([essai] if essai else []),
        capture_output=True,
        text=True,
    )
    print(r.stdout[-1500:] if r.returncode else "", r.stderr[-1500:] if r.returncode else "")
    print(len(os.listdir(out)), "images ->", out)
