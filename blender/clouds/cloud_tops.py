"""cloud_tops.py: the cumulus models seen from above (optical thickness and altitude of the top), for pictures drawn in 2D.

Usage (inside Blender, for its openvdb module):
    blender -b -P cloud_tops.py -- FOLDER

Reads FOLDER/cumulus_1.vdb … cumulus_5.vdb (cloud_models.py) and writes FOLDER/tops.npz: "t1" … "t5" the optical
thickness summed along z, "h1" … "h5" the altitude of the top (0 where there is no cloud), "p" the size of a cell.
The dive from space (`atelier space_dive`) lays these clouds and their shadows over its satellite images.
"""

import openvdb as vdb, numpy as np, os, sys

O = os.path.abspath(sys.argv[sys.argv.index("--") + 1])
d = {}
for k in range(1, 6):
    g = vdb.read(O + "/cumulus_%d.vdb" % k, "density")
    p = g.transform.voxelSize()[0]
    b = g.evalActiveVoxelBoundingBox()
    s = tuple(b[1][i] - b[0][i] + 1 for i in range(3))
    a = np.zeros(s, np.float32)
    g.copyToArray(a, ijk=b[0])
    z = (np.arange(s[2]) + b[0][2]) * p
    d["t%d" % k] = a.sum(2) * p
    m = a > 0.12
    d["h%d" % k] = np.where(m.any(2), (m * z[None, None]).max(2), 0).astype(np.float32)
    d["p"] = p
    print("tops", k, s)
np.savez_compressed(O + "/tops.npz", **d)
