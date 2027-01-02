"""One leg of the journey map in a shot: the dot goes to the next stage, whatever the length of the shot.

The map of a journey film is one long sequence, leg after leg (terrain/journey_map.py writes it to
visuals/sequences/SCENE/iNNNN.jpg). Each leg is shown in its own shot: its frames are stretched exactly over the
duration of the shot, so that the dot always arrives as the shot ends.

    from atelier.terrain import journey_map
    from atelier.views.map_leg import MapLeg, beats_of
    from atelier.wipes import map_prints

    PLAN = journey_map.read_plan(project.D + "/work/journey.json")
    ...
    P(MapLeg("the_map", PLAN, "harbour", where), beats_of(PLAN, "harbour", step), map_prints.settle, 1.15)

    MapLeg(scene, plan, to, where=None)   the view: the leg of `plan` that reaches the stage `to`; `where(stage, frame,
                                          W, H)` gives the place of a stage in a frame (`journey_map.ThreadMap.where`):
                                          only needed for the transitions of `wipes/map_prints.py`
    view.frame(t, d)                      the frame shown t seconds into a shot that lasts d
    view.place(shot, t, W, H, which)      where the stage the leg leaves ("from") or reaches ("to") is at time t of the film
    beats_of(plan, to, step, fps=30)      a length for the shot, in beats of `step` seconds: the leg at its own speed

`.name` is the scene and `.to` the stage: a music table (audio/score.py) or a marker can tell the legs apart.
"""

import cv2
import numpy as np

from atelier.core import settings


class MapLeg:
    """A leg of the journey map stretched over its shot: see the module docstring."""

    def __init__(self, scene, plan, to, where=None):
        self.name, self.to, self.where = scene, to, where
        self.leg = next((q for q in plan["legs"] if q["to"] == to), None)
        if self.leg is None:
            raise SystemExit(f"the plan of the journey has no leg to {to!r} (legs: {', '.join(q['to'] for q in plan['legs'])})")
        self.origin = self.leg["from"]

    def base(self, W, H):
        return None

    def inputs(self, W):
        return [f"{settings.D}/visuals/sequences/{self.name}"]

    def frame(self, t, d):
        n = self.leg["frames"]
        return self.leg["first"] + int(np.clip(round(t / d * (n - 1)), 0, n - 1))

    def image(self, t, d, W, H, under=None):
        f = f"{settings.D}/visuals/sequences/{self.name}/i{self.frame(t, d):04d}.jpg"
        a = cv2.imread(f)
        if a is None:
            raise SystemExit(f"{f} is missing: dress the map first (atelier journey_map {self.name})")
        return a if a.shape[1] == W else cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA if a.shape[1] > W else cv2.INTER_CUBIC)

    def place(self, shot, t, W, H, which="to"):
        if self.where is None:
            raise SystemExit(f"MapLeg({self.name!r}, …, {self.to!r}): give `where` (journey_map.ThreadMap.where) to join this map to its photos")
        return self.where(self.to if which == "to" else self.origin, self.frame(max(0.0, t - shot.t0 + 0.25), shot.t1 - shot.t0 + 0.5), W, H)


def beats_of(plan, to, step, fps=30, least=4):
    """Return how many beats of `step` seconds the leg to `to` lasts when played at its own speed; at least `least`."""
    q = next(q for q in plan["legs"] if q["to"] == to)
    return max(least, round(q["frames"] / fps / step))
