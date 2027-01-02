"""fleet.py: the vehicles of a landscape, at their real size on the real ground, and their movement.

Not a scene on its own: terrain/landscape.py imports it when the scenario has a "vehicles" key. One dictionary per vehicle:

    on the road (see the "road" key)
      {"kind": "bus" | "pickup", "s": [km from the start of the road, one per frame],
       "right": m to the right of the axis [1.65], "bumps": how rough the ride is [1]
       "colours", "textures"     of the bus (vehicles/coach.py)
       "riders", "tailgate"      of the pick-up (vehicles/pickup.py)
       "lights", "viewpoint"     at night, and the camera of somebody who follows (vehicles/vehicle_lights.py)
       "dust"                    the dust it raises, when it differs from the "dust" key of the scenario}
    on the water
      {"kind": "ferry" | "boat", "pos": [[x, y, azimuth in degrees], one per frame], "level": km of the water,
       "wake_height": m, "passengers": true or false (ferry), their number (boat), "name", "font": painted on the boat}

    fleet = Fleet(scene, vehicles, way, dust)     builds them all; way: terrain/roadway.py
    fleet.at(frame)                               puts them where they are at a frame
    fleet.camera(frame, camera, lens)             lets the "viewpoint" of a vehicle take the camera
"""

import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coach import coach
from dust_and_wake import dust_plume, wake
from ferry import ferry
from pickup import pickup
from ride import KM, ON_ROAD, road_pose, water_pose
from small_boat import small_boat
from vehicle_lights import Lights, Viewpoint


def build(scene, q):
    """The model of one vehicle -> (parent object, [wheels])."""
    kind = q["kind"]
    if kind == "bus":
        return coach(scene, q.get("colours"), q.get("textures"))
    if kind == "pickup":
        return pickup(scene, q.get("riders"), q.get("tailgate"))
    if kind == "ferry":
        return ferry(scene, q.get("passengers", True))
    if kind == "boat":
        return small_boat(scene, int(q.get("passengers", 12)), q.get("name", ""), q.get("font"))
    raise SystemExit(f'unknown vehicle: {kind!r} ("bus", "pickup", "ferry" or "boat")')


class _Vehicle:
    def __init__(self, scene, q, way, dust):
        self.q = q
        self.way = way
        self.on_road = q["kind"] in ON_ROAD
        if self.on_road and way is None:
            raise SystemExit(f'a {q["kind"]} needs the "road" key')
        before = set(bpy.data.materials)
        self.body, self.wheels = build(scene, q)
        for m in set(bpy.data.materials) - before:  # the relief of their paint is given in metres, the scene is in kilometres
            for n in m.node_tree.nodes if m.node_tree else []:
                if n.type == "BUMP":
                    n.inputs["Distance"].default_value *= KM
        self.body.scale = (KM,) * 3
        self.lights = Lights(scene, self.body, q["lights"]) if q.get("lights") else None
        self.viewpoint = Viewpoint(scene, self.body, q["viewpoint"]) if q.get("viewpoint") else None
        self.surface = None
        if self.on_road:
            dust = q.get("dust", dust)
            if dust:
                dust_plume(self.body, dust)
        else:  # the wake follows the heading, not the pitching
            self.surface = bpy.data.objects.new("water_around", None)
            scene.collection.objects.link(self.surface)
            self.surface.scale = (KM,) * 3
            wake(scene, self.surface, q["kind"], q.get("wake_height"))

    def at(self, frame):
        if self.on_road:
            self.body.location, self.body.rotation_euler, turn = road_pose(self.way, self.q, frame)
            for w in self.wheels:
                w.rotation_euler = (0, turn, 0)
        else:
            self.body.location, self.body.rotation_euler, level = water_pose(self.q, frame)
            self.surface.location = (*self.body.location[:2], level)
            self.surface.rotation_euler = (0, 0, self.body.rotation_euler[2])
        if self.lights:
            self.lights.at(frame)


class Fleet:
    def __init__(self, scene, vehicles, way=None, dust=None):
        self.vehicles = [_Vehicle(scene, q, way, dust) for q in vehicles]

    def at(self, frame):
        for v in self.vehicles:
            v.at(frame)

    def camera(self, frame, camera, lens):
        for v in self.vehicles:
            if v.viewpoint:
                v.viewpoint.at(frame, camera, lens)
