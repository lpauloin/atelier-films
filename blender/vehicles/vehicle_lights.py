"""vehicle_lights.py: a vehicle at night: headlights, tail lights that brighten when it brakes, the flash of a photographer.

Imported by fleet.py. Real lamps: the scene counts in kilometres, so their powers are tiny.

    Lights(scene, vehicle, {"headlights": 1, "brakes": [[frame, strength], …]}).at(frame)
    Viewpoint(vehicle, q).at(frame, camera object, camera data)

"viewpoint" of a vehicle: a place fixed in its frame, that of somebody following it with a camera in hand, towards which the
camera of the scene glides: {"pos": [x, y, z], "towards": [x, y, z] in metres in the frame of the vehicle, "focal": mm,
"share": [[frame, 0-1], …], "flash": [[frame, strength], …]}. At share 1, the picture is exactly the one seen from there.
"""

import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")
from bl_materials import material_node

HEADLIGHTS = ((0.12, 0.565, 0.79), (-4.93, 0.80, 0.86))  # of pickup.py: one headlight, one tail light (x forward, y aside, z), in m


def _between(keys, frame):
    k = np.array(keys, float)
    return float(np.interp(frame, k[:, 0], k[:, 1]))


def _aim(o, direction):
    o.rotation_euler = Vector(direction).to_track_quat("-Z", "Y").to_euler()


class Lights:
    """The lamps follow the vehicle; the plastic of its tail lights (materials named tail_light and amber_light) glows with them."""

    def __init__(self, scene, vehicle, q):
        self.q = q
        self.vehicle = vehicle
        self.frame = bpy.data.objects.new("vehicle_lights", None)
        scene.collection.objects.link(self.frame)
        self.red = []
        (hx, hy, hz), (tx, ty, tz) = HEADLIGHTS
        for s in (-1, 1):
            spot = bpy.data.lights.new("headlight", "SPOT")
            spot.energy = q.get("headlights", 1.0) * 1.1e-3
            spot.color = (1.0, 0.84, 0.60)
            spot.spot_size = 1.15
            spot.spot_blend = 0.75
            spot.shadow_soft_size = 0.00006
            _aim(self._lamp(scene, spot, (hx, s * hy, hz)), (1.0, s * 0.03, -0.055))
            red = bpy.data.lights.new("tail_light", "AREA")
            red.shape = "RECTANGLE"
            red.size = 0.00010
            red.size_y = 0.00034
            red.color = (1.0, 0.06, 0.02)
            _aim(self._lamp(scene, red, (tx, s * ty, tz)), (-1.0, 0.0, -0.12))
            self.red.append(red)
        used = {m for o in vehicle.children_recursive if o.type == "MESH" for m in o.data.materials if m}
        self.glow = [(material_node(m, "BSDF_PRINCIPLED"), 3.0) for m in used if m.name.startswith("tail_light")]
        self.glow += [(material_node(m, "BSDF_PRINCIPLED"), 1.2) for m in used if m.name.startswith("amber_light")]

    def _lamp(self, scene, light, at):
        o = bpy.data.objects.new(light.name, light)
        scene.collection.objects.link(o)
        o.parent = self.frame
        o.location = [v / 1000 for v in at]
        return o

    def at(self, frame):
        self.frame.location = self.vehicle.location
        self.frame.rotation_euler = self.vehicle.rotation_euler
        strength = _between(self.q.get("brakes", [[0, 1.0]]), frame)
        for red in self.red:
            red.energy = 1.6e-5 * strength
        for node, k in self.glow:
            node.inputs["Emission Strength"].default_value = k * strength


class Viewpoint:
    def __init__(self, scene, vehicle, q):
        self.scene = scene
        self.vehicle = vehicle
        self.q = q
        self.flash = None

    def at(self, frame, camera, lens):
        """Bring the camera closer to the place (call it once the camera is set for the frame), fire the flash."""
        q = self.q
        share = _between(q["share"], frame)
        share = share**3 * (share * (6 * share - 15) + 10)
        heading = Matrix.Rotation(self.vehicle.rotation_euler[2], 4, "Z") @ Matrix.Rotation(self.vehicle.rotation_euler[1], 4, "Y")
        place = Matrix.Translation(self.vehicle.location) @ heading  # without the roll: whoever holds the camera stays upright
        eye, target = (place @ (Vector(q[k]) * 0.001) for k in ("pos", "towards"))
        turn = (target - eye).to_track_quat("-Z", "Y")
        if share > 0:
            own = camera.rotation_euler.to_quaternion()
            camera.location = camera.location.lerp(eye, share)
            camera.rotation_euler = own.slerp(turn, share).to_euler()
            lens.lens = lens.lens * (1 - share) + q["focal"] * share
        if q.get("flash"):
            if self.flash is None:
                light = bpy.data.lights.new("flash", "AREA")
                light.size = 0.00003
                light.color = (1.0, 0.95, 0.9)
                self.flash = bpy.data.objects.new("flash", light)
                self.scene.collection.objects.link(self.flash)
            self.flash.location = eye + Vector((0, 0, 0.00007))
            self.flash.rotation_euler = turn.to_euler()
            self.flash.data.energy = _between(q["flash"], frame) * 1e-6
