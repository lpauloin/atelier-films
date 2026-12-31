"""brick_car_profile.py: the brick car alone, in profile, on a transparent background (for the "remorque" transition); writes the single frame out_dir/0000.png.
Usage: blender -b -P brick_car_profile.py -- scenario.json out_dir i0 i1 W H samples   (arguments read by brick_toolbox)
Scenario S = {duree}"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../bricks")
from brick_toolbox import *

monde(haut="#E4F3FF", bas="#7FBDEB", fond="#7CC4F5", force=0.9)
lampe((-40, -60, 70), (15, 0, 0), 0.06, 3.2, "#FFF6E6", "SUN")
from convertible import *

sc.render.film_transparent = True
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGBA"


def maj(t):
    assembler(0, 0, 0)
    rouler(0)
    c = (RA + RB) / 2
    vise((c, -150, 14), (c, 0, 7), 90)


maj(0)
sc.render.filepath = OUT + "/0000.png"
bpy.ops.render.render(write_still=True)
