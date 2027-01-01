"""gas_simulation.py: simulate smoke, dust or fire with Mantaflow (Blender's fluid module) and keep it as OpenVDB files.

The simulation is made once; a scene then places it where it is needed and lights it (terrain/landscape.py: "plume",
"explosion", "dust_trails"; and any scene that loads a volume sequence).

Usage:
    blender -b -P gas_simulation.py -- CACHE KIND [frames] [resolution] [wind]

  CACHE       folder to write; the grids a scene reads are CACHE/noise/fluid_noise_0001.vdb … (density_noise, and
              flame_noise for the kinds that burn)
  KIND        plume      a column of smoke that rises from the ground and leans with the wind
                         (domain 8.4 x 6 x 12 units, source at x = -1.6; 260 frames, resolution 128, wind 0.25)
              dust       low puffs that fall back, left behind by a source that crosses the domain from x = -4.5 to 4.5
                         (domain 12 x 5 x 4; 260 frames, resolution 128, wind 0.25)
              fire       a fire on an irregular plate of 1.2 x 0.8 lying on the ground, at the centre
                         (domain 2.4 x 2.4 x 3.2; 160 frames, resolution 128, no wind)
              eruption   a Strombolian eruption: fire thrown in bursts every 28 to 46 frames, a column of ash that rises
                         and drifts (domain 7 x 7 x 12, vent at the centre of the ground; 260 frames, resolution 144, wind 0.15)
              explosion  a Vulcanian explosion: one very violent blast at frame 4, a dark column that billows, fire at its
                         base, then a breath that dies down (domain 8 x 8 x 13; 230 frames, resolution 160, wind 0.35)
  frames, resolution, wind   replace the values in brackets; the resolution is the number of cells of the longest side

Prints "simulation KIND resolution frames" before the bake and "DONE n" (the number of noise files) after it. The bake
runs on the processor and can take hours at full resolution: try 48 first.
"""

import bpy, sys, os, math, random

KINDS = {
    #            frames res  wind  domain centre   domain size     vorticity alpha beta   time  dissolve noise strength, position, time
    "plume": (260, 128, 0.25, (1.2, 0, 6), (8.4, 6, 12), 0.35, 1.0, None, 0.55, 140, (1.4, 2.0, 0.2)),
    "dust": (260, 128, 0.25, (0, 0, 2), (12, 5, 4), 0.2, 1.0, 0.15, 0.8, 45, (1.4, 2.0, 0.2)),
    "fire": (160, 128, 0.0, (0, 0, 1.6), (2.4, 2.4, 3.2), 0.3, 0.6, 1.5, 0.8, 30, (1.2, 2.5, 0.25)),
    "eruption": (260, 144, 0.15, (0, 0, 6), (7, 7, 12), 0.4, 0.8, 2.6, 0.6, 170, (1.5, 2.0, 0.2)),
    "explosion": (230, 160, 0.35, (0, 0, 6.5), (8, 8, 13), 0.5, 0.5, 3.2, 0.85, 240, (1.7, 2.2, 0.2)),
}
# what burns: burning rate, smoke made by the flames, flame vorticity, maximum temperature
FLAMES = {"fire": (0.7, 0.6, 0.6, 3.0), "eruption": (0.55, 1.6, 0.8, 3.0), "explosion": (0.8, 2.2, 1.0, 3.2)}

A = sys.argv[sys.argv.index("--") + 1 :]
if len(A) < 2 or A[1] not in KINDS:
    sys.exit("usage: blender -b -P gas_simulation.py -- CACHE KIND [frames] [resolution] [wind]   (KIND: " + ", ".join(KINDS) + ")")
OUT, KIND = os.path.abspath(A[0]), A[1]
NF0, RES0, WIND0, CENTRE, SIZE, VORTICITY, ALPHA, BETA, TIME, DISSOLVE, NOISE = KINDS[KIND]
NF = int(A[2]) if len(A) > 2 else NF0
RES = int(A[3]) if len(A) > 3 else RES0
WIND = float(A[4]) if len(A) > 4 else WIND0
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.frame_start = 1
sc.frame_end = NF
os.makedirs(OUT, exist_ok=True)

# ---- the domain
bpy.ops.mesh.primitive_cube_add(size=1, location=CENTRE)
dom = bpy.context.object
dom.name = "domain"
dom.scale = SIZE
m = dom.modifiers.new("Fluid", "FLUID")
m.fluid_type = "DOMAIN"
d = m.domain_settings
d.domain_type = "GAS"
d.resolution_max = RES
d.use_adaptive_domain = False
d.vorticity = VORTICITY
d.alpha = ALPHA
d.beta = (3.2 if WIND < 0.15 else 2.2) if KIND == "plume" else BETA  # a plume in still air rises faster
d.time_scale = TIME
if KIND in FLAMES:
    d.burning_rate, d.flame_smoke, d.flame_vorticity, d.flame_max_temp = FLAMES[KIND]
    d.flame_ignition = 1.5
d.use_noise = True
d.noise_scale = 2
d.noise_strength, d.noise_pos_scale, d.noise_time_anim = NOISE
d.use_dissolve_smoke = True
d.dissolve_speed = DISSOLVE
d.use_dissolve_smoke_log = True
d.cache_type = "ALL"
d.cache_data_format = "OPENVDB"
d.cache_noise_format = "OPENVDB"
d.cache_directory = OUT
d.cache_frame_start = 1
d.cache_frame_end = NF
d.openvdb_cache_compress_type = "BLOSC"
if KIND == "explosion":
    d.cfl_condition = 3.0
    d.timesteps_max = 6

# ---- the source: an irregular shape (noise texture) that blows upwards
if KIND in ("plume", "dust"):
    plume = KIND == "plume"
    bpy.ops.mesh.primitive_cylinder_add(radius=0.38 if plume else 0.25, depth=0.12, location=(-1.6 if plume else -4.5, 0, 0.12))
elif KIND == "fire":
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0.03))
elif KIND == "eruption":
    bpy.ops.mesh.primitive_cylinder_add(radius=0.2, depth=0.14, location=(0, 0, 0.15))
else:
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.24, location=(0, 0, 0.22), segments=20, ring_count=10)
s = bpy.context.object
s.name = "source"
if KIND == "fire":
    s.scale = (1.2, 0.8, 0.04)
mf = s.modifiers.new("Fluid", "FLUID")
mf.fluid_type = "FLOW"
f = mf.flow_settings
f.flow_type = {"plume": "SMOKE", "dust": "SMOKE", "fire": "FIRE"}.get(KIND, "BOTH")
f.flow_behavior = "INFLOW"
f.surface_distance = {"plume": 0.6, "dust": 0.6, "fire": 0.4, "eruption": 0.5, "explosion": 0.6}[KIND]
f.subframes = {"eruption": 2, "explosion": 3}.get(KIND, 1)
tx = bpy.data.textures.new("noise", "CLOUDS")
tx.noise_scale = {"plume": 0.22, "dust": 0.22, "fire": 0.18, "eruption": 0.15, "explosion": 0.16}[KIND]
tx.noise_depth = 3 if KIND == "explosion" else 2
f.use_texture = True
f.noise_texture = tx
f.texture_size = {"plume": 1.0, "dust": 1.0, "fire": 0.6}.get(KIND, 0.8)
f.use_initial_velocity = True


def key(frame, **values):
    """set these flow settings at this frame"""
    for k, v in values.items():
        setattr(f, k, v)
        f.keyframe_insert(k, frame=frame)


if KIND in ("plume", "dust"):
    f.density = 1.0
    f.temperature = 2.5 if plume else 0.2
    f.velocity_coord = (0, 0, 2.6) if plume else (0.6, 0, 0.5)
    f.velocity_normal = 0.3
    f.texture_offset = 0.0
    if not plume:  # the source moves on: the dust trails behind it
        s.keyframe_insert("location", frame=1)
        s.location.x = 4.5
        s.keyframe_insert("location", frame=NF)
        for fc in s.animation_data.action.fcurves if hasattr(s.animation_data.action, "fcurves") else []:
            for k in fc.keyframe_points:
                k.interpolation = "LINEAR"
    tx.keyframe_insert("noise_scale", frame=1)
    random.seed(3)
    for fr in range(1, NF, 12):  # the source pulses a little: puffs, not a pipe
        key(fr, density=random.uniform(0.55, 1.0), texture_offset=fr * 0.05)
elif KIND == "fire":
    f.velocity_coord = (0, 0, 0.3)
    random.seed(2)
    for fr in range(1, NF, 8):
        key(fr, fuel_amount=random.uniform(0.55, 1.0), texture_offset=fr * 0.05)
elif KIND == "eruption":
    f.temperature = 2.2
    f.density = 1.0
    f.velocity_normal = 0.4
    random.seed(6)
    fr = 1
    while fr < NF:  # the bursts: a puff of fire thrown hard, then a calmer breath
        fo = random.uniform(0.7, 1.25)
        for a, fuel, smoke, vz in ((0, 0.5, 0.7, 3.0), (3, 2.6 * fo, 1.3, 8.5 * fo), (9, 1.2, 1.0, 4.5), (18, 0.5, 0.7, 3.0)):
            key(fr + a, fuel_amount=fuel, density=smoke, velocity_coord=(0, 0, vz), texture_offset=(fr + a) * 0.04)
        fr += random.randint(28, 46)
else:
    f.temperature = 3.0
    random.seed(9)
    for fr, fuel, smoke, vz, vn in (
        (1, 0.0, 0.0, 0.0, 0.0),
        (3, 0.0, 0.0, 0.0, 0.0),
        (4, 3.2, 1.6, 17.0, 3.4),
        (9, 2.6, 1.6, 14.0, 2.4),
        (15, 1.3, 1.4, 9.0, 1.2),
        (26, 0.5, 1.1, 5.5, 0.6),
        (44, 0.35, 0.8, 3.6, 0.4),
        (70, 0.2, 0.6, 2.6, 0.3),
        (110, 0.1, 0.45, 2.0, 0.25),
        (NF, 0.05, 0.35, 1.7, 0.2),
    ):
        key(fr, fuel_amount=fuel, density=smoke, velocity_coord=(0.1 * vz, 0, vz), velocity_normal=vn, texture_offset=fr * 0.05)

# ---- the wind
if WIND:
    far = 7 if KIND == "explosion" else 6
    bpy.ops.object.effector_add(type="WIND", location=(-far, 0, far), rotation=(0, math.radians(90), 0))
    w = bpy.context.object
    w.field.strength = WIND * (0.4 if KIND == "dust" else 1.0)
    w.field.flow = 0
    w.field.noise = {"eruption": 0.5}.get(KIND, 0.6)

bpy.context.view_layer.objects.active = dom
dom.select_set(True)
print("simulation", KIND, RES, NF, flush=True)
bpy.ops.fluid.bake_all()
print("DONE", len(os.listdir(OUT + "/noise")), flush=True)
