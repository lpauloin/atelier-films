"""cloud_field.py: merge all the cumulus of a scene into two volumes, one near the subject and one far from it.

Usage (inside Blender, for its openvdb module):
    blender -b -P cloud_field.py -- SCENARIO.json NAME FOLDER [near_voxel_m=14] [far_voxel_m=34]

Reads S["cumulus"]["list"] = [[model 1-5, x, y, z of the base, width km, rotation in degrees], …] in the scenario, and
S["cumulus"]["subject"] = [x, y, radius km] ([0, 0, 17] when absent): the clouds within `radius` of the subject go into
FOLDER/NAME_near.vdb, finely sampled, the others into FOLDER/NAME_far.vdb. The models are FOLDER/cumulus_N.vdb
(cloud_models.py). terrain/landscape.py loads the two files when its scenario says "cumulus": {"field": NAME}.
One volume per cloud costs a preparation at every frame; two large hollow volumes cost almost nothing.
"""

import sys, os, json, math, numpy as np, openvdb as vdb

A = sys.argv[sys.argv.index("--") + 1 :]
len(A) > 2 or sys.exit("usage: blender -b -P cloud_field.py -- SCENARIO.json NAME FOLDER [near_voxel_m] [far_voxel_m]")
N = A[1]
VP = float(A[3]) / 1000 if len(A) > 3 else 0.014
VL = float(A[4]) / 1000 if len(A) > 4 else 0.034
O = os.path.abspath(A[2])
S = json.load(open(A[0]))
L = S["cumulus"]["list"]
sx, sy, radius = S["cumulus"].get("subject", [0.0, 0.0, 17.0])
M = {}


def model(k):
    if k not in M:
        g = vdb.read(O + "/cumulus_%d.vdb" % k, "density")
        b = g.evalActiveVoxelBoundingBox()
        s = tuple(b[1][i] - b[0][i] + 3 for i in range(3))
        a = np.zeros(s, np.float32)
        o = tuple(b[0][i] - 1 for i in range(3))
        g.copyToArray(a, ijk=o)
        M[k] = (a, np.array(g.transform.indexToWorld(o)), g.transform.voxelSize()[0])
    return M[k]


for name, v, sel in (
    ("near", VP, [c for c in L if math.hypot(c[1] - sx, c[2] - sy) < radius]),
    ("far", VL, [c for c in L if math.hypot(c[1] - sx, c[2] - sy) >= radius]),
):
    G = vdb.FloatGrid()
    G.name = "density"
    for k, x, y, z, la, ro in sel:
        a, o, p = model(int(k))
        co, si = math.cos(math.radians(ro)), math.sin(math.radians(ro))
        dim = np.array(a.shape) * p
        r = math.hypot(max(abs(o[0]), abs(o[0] + dim[0])), max(abs(o[1]), abs(o[1] + dim[1]))) * la
        i0 = np.floor(np.array([x - r, y - r, z + o[2] * la]) / v).astype(int)
        i1 = np.ceil(np.array([x + r, y + r, z + (o[2] + dim[2]) * la]) / v).astype(int)
        X, Y, Z = (np.arange(i0[d], i1[d] + 1) * v for d in range(3))
        dx, dy = np.meshgrid(X - x, Y - y, indexing="ij")
        lx = (dx * co + dy * si) / la
        ly = (-dx * si + dy * co) / la
        fx = (lx - o[0]) / p
        fy = (ly - o[1]) / p
        fz = ((Z - z) / la - o[2]) / p  # back into the frame of the model
        ok = (fx >= 0) & (fx < a.shape[0] - 1.001) & (fy >= 0) & (fy < a.shape[1] - 1.001)
        fx = np.clip(fx, 0, a.shape[0] - 1.001)
        fy = np.clip(fy, 0, a.shape[1] - 1.001)
        ix, iy = fx.astype(int), fy.astype(int)
        ux, uy = (fx - ix)[..., None], (fy - iy)[..., None]
        c2 = a[ix, iy] * (1 - ux) * (1 - uy) + a[ix + 1, iy] * ux * (1 - uy) + a[ix, iy + 1] * (1 - ux) * uy + a[ix + 1, iy + 1] * ux * uy
        okz = (fz >= 0) & (fz < a.shape[2] - 1.001)
        fz = np.clip(fz, 0, a.shape[2] - 1.001)
        iz = fz.astype(int)
        uz = (fz - iz)[None, None]
        D = (
            (c2[:, :, iz] * (1 - uz) + c2[:, :, iz + 1] * uz) * ok[..., None] * okz[None, None] / la
        )  # /la: the optical thickness of a cloud does not depend on its scale, as with a scaled object
        old = np.zeros(D.shape, np.float32)
        G.copyToArray(old, ijk=tuple(int(q) for q in i0))
        G.copyFromArray(np.maximum(old, D).astype(np.float32), ijk=tuple(int(q) for q in i0), tolerance=0.003)
    G.prune()
    G.transform = vdb.createLinearTransform(voxelSize=v)
    G.gridClass = vdb.GridClass.FOG_VOLUME
    f = O + "/%s_%s.vdb" % (N, name)
    vdb.write(f, grids=[G])
    print("field", name, len(sel), "clouds", G.activeVoxelCount() // 1000, "k voxels", round(os.path.getsize(f) / 1e6, 1), "MB", flush=True)
