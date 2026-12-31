"""brick_car_profile.py: the brick car alone, in profile, on a transparent background (for the "tow" transition); writes the single frame out_dir/0000.png.
Usage: blender -b -P brick_car_profile.py -- scenario.json out_dir i0 i1 W H samples   (arguments read by brick_toolbox)
Scenario S = {duration}"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../bricks")
from brick_toolbox import *

world(top="#E4F3FF", bottom="#7FBDEB", background="#7CC4F5", strength=0.9)
lamp((-40, -60, 70), (15, 0, 0), 0.06, 3.2, "#FFF6E6", "SUN")
from convertible import *

sc.render.film_transparent = True
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGBA"


def update(t):
    assemble(0, 0, 0)
    drive(0)
    c = (RA + RB) / 2
    aim((c, -150, 14), (c, 0, 7), 90)


update(0)
sc.render.filepath = OUT + "/0000.png"
bpy.ops.render.render(write_still=True)
