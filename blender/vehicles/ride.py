"""ride.py: how the vehicles move: wheels on the road, a hull on the swell. Plain Python (tests/test_blender_vehicles.py).

Imported by fleet.py and by the models that need to know where their axles are.

    road_pose(way, q, frame)    a "bus" or a "pickup" whose two axles are on the road -> (x, y, z), (roll, pitch, heading),
                                angle of the wheels; way.at(s) is the road (terrain/roadway.py)
    water_pose(q, frame)        a "ferry" or a "boat" -> (x, y, z), (roll, pitch, heading), level of the water

q is the vehicle in the scenario (see fleet.py). Positions in km, angles in radians. What moves on its own (the bumps of the
road, the swell) counts 30 frames per second.
"""

import math

import coach_body
import numpy as np

KM = 0.001  # vehicles are built in metres
ON_ROAD = {"bus": (coach_body.AXLES, coach_body.WHEEL_RADIUS), "pickup": ((-0.80, -3.66), 0.355)}  # x of the front and rear axles, radius of the wheels
ON_WATER = {"ferry": (1.0, -0.7), "boat": (0.8, -3.0)}  # share of the swell, trim of the hull in degrees (the bow rises when the motor pushes)


def road_pose(way, q, frame):
    (front, rear), radius = ON_ROAD[q["kind"]]
    front, rear = -front * KM, -rear * KM
    s = float(np.interp(frame, np.arange(len(q["s"])), q["s"]))
    a, b = way.at(s - front), way.at(s - rear)
    dx, dy, dz = a[0] - b[0], a[1] - b[1], a[2] - b[2]
    heading = math.atan2(dy, dx)
    climb = math.atan2(dz, math.hypot(dx, dy))
    right, bumps = q.get("right", 1.65) * KM, q.get("bumps", 1.0)
    t = frame / 30.0
    x = a[0] + math.cos(heading) * front + math.sin(heading) * right
    y = a[1] + math.sin(heading) * front - math.cos(heading) * right
    z = a[2] + front * math.sin(climb) + 0.00006 + bumps * 0.000012 * math.sin(t * 11.3)
    roll = bumps * 0.007 * (math.sin(t * 5.1) + 0.6 * math.sin(t * 8.7 + 1))
    return (x, y, z), (roll, -climb + bumps * 0.0035 * math.sin(t * 7.3), heading), (s / (radius * KM)) % (2 * math.pi)


def water_pose(q, frame):
    heave, trim = ON_WATER[q["kind"]]
    x, y, azimuth = (float(np.interp(frame, np.arange(len(q["pos"])), [p[k] for p in q["pos"]])) for k in range(3))
    t = frame / 30.0
    z = q["level"] + 0.00001 * heave * 3 * math.sin(t * 1.25)
    roll = math.radians(1.1 * heave * math.sin(t * 1.05))
    pitch = math.radians(trim + 0.8 * heave * math.sin(t * 1.35 + 1))
    return (x, y, z), (roll, pitch, math.radians(90 - azimuth)), q["level"]
