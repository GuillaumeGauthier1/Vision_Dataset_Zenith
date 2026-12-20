"""Step 2: generate a randomized dataset of AEAC deer decoys seen by the D-80 AI zoom camera.

ONE class, "deer": the CONOPS (Task 1, §5.2.3) scores the number of deer and the clusters, with or
without antlers. Every frame we build a new "world" by randomizing:
  - the ground (baked prairie texture) and 3D clutter on it (grass clumps, dry bushes, branches, rocks)
  - the weather and sky (HDRI photo of a real sky, its rotation = sun direction, intensity)
  - a cluster of 0-6 deer: the two AEAC decoys (with / without antlers) and, sometimes, another deer
    model ("exact model may vary"). Decoys may wear the CONOPS "human artifacts" (cowboy hat, cap,
    sunglasses, bandana), an ear tag, the Task 2 leg bands or velcro patch: still labelled "deer".
    About 1 frame in 10 has no deer at all (only clutter and props): nothing to detect.
  - competition props on the ground, NOT labelled (cooler, mat, box, dung, eggs, droppings, a hat or cap
    lying around): the model must learn to ignore them
  - the drone: the Hexa body (landing gear, frame) around the camera, with the gimbal yaw and the tilt
    of a flying drone. Near the horizon the landing gear enters the view: NOT labelled (it was detected
    as deer in Gazebo).
  - the D-80 zoom (1-10x optical, then up to 3x digital = up to 30x), the drone altitude, the gimbal
    pitch and the heading
  - sensor effects: digital-zoom softness, focus / motion blur, noise, JPEG compression

Then we render one frame and save (split = train or val):
    dataset/images/<split>/000000.jpg   RGB image, 1920x1080
    dataset/labels/<split>/000000.txt   YOLO boxes: "class cx cy w h" (normalized 0-1), class 0 = deer
    dataset/masks/<split>/000000.png    mask: 0 = background, 1 = deer
    dataset/meta/<split>/000000.json    camera intrinsics + pose, drone, lighting, ground, props, every deer
    dataset/previews/000000.jpg         first frames with boxes drawn (to check by eye)
    dataset/data.yaml                   YOLO dataset file
    dataset/dataset_info.json           generator settings, D-80 specs, class names, counts

Run with Isaac Sim's Python (from the deer_dataset_generation folder):
    $ISAAC_PY scripts/generate_dataset.py --frames 20       (ISAAC_PY = Isaac Sim's python.sh)
"""

import argparse
import json
import math
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, HERE)  # sensor_effects.py (also when run through scripts/tools/isaac_run.py)

parser = argparse.ArgumentParser()
parser.add_argument("--frames", type=int, default=20)
parser.add_argument("--output", default=os.path.join(HERE, "..", "dataset"))
parser.add_argument("--val-fraction", type=float, default=0.1, help="fraction of frames that go to val")
parser.add_argument("--previews", type=int, default=20, help="how many frames get a preview with boxes")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--gui", action="store_true", help="open the Isaac Sim window and keep it open at the end")
# Used by generate_parallel.py: several workers write into the same folder with different frame numbers.
parser.add_argument("--start-index", type=int, default=0, help="number of the first frame")
parser.add_argument("--part", action="store_true", help="worker of a parallel run: write a partial summary only")
args = parser.parse_args()
args.output = os.path.abspath(args.output)
random.seed(args.seed)

# Isaac Sim must start before any omni.* / pxr import.
# Inside scripts/tools/isaac_session.py, `app` already exists: reuse it (no 30-60 s startup).
IN_SESSION = "app" in globals()
if not IN_SESSION:
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": not args.gui})

import isaacsim.core.experimental.utils.semantics as semantics
import numpy as np
import omni.kit.commands
import omni.replicator.core as rep
import omni.usd
from isaacsim.storage.native import get_assets_root_path
from PIL import Image, ImageDraw
from sensor_effects import SENSOR, apply_sensor_effects
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, UsdSkel, Vt

np.random.seed(args.seed)  # numpy has its own random generator (used by the scatter)

# ----------------------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------------------
ASSETS_DIR = os.path.join(HERE, "..", "assets")
ASSETS_ROOT = get_assets_root_path()
NVIDIA = ASSETS_ROOT + "/NVIDIA"

# D-80 AI zoom camera (D80-AI-specs.pdf, "Zoom Camera"):
#   1/2.8" CMOS, 1920x1080, pixel pitch 2.9 um, focal 4.7-47 mm (10x optical), HFOV 61.3-6.8 deg.
#   Sensor size = pixels x pitch = 1920 x 2.9 um = 5.568 mm, 1080 x 2.9 um = 3.132 mm.
D80 = {
    "model": "D-80 AI zoom camera",
    "width_px": 1920,
    "height_px": 1080,
    "pixel_pitch_mm": 0.0029,
    "sensor_width_mm": 5.568,
    "sensor_height_mm": 3.132,
    "focal_min_mm": 4.7,
    "focal_max_mm": 47.0,
    # "Equivalent Digital Zoom Rate 3x": past 10x optical, the camera crops the centre of the sensor and
    # upscales it, so the image gets soft (the blur seen when zooming in from far). Total zoom 30x.
    "digital_zoom_max": 3.0,
}
W, H = D80["width_px"], D80["height_px"]
ZOOM_MAX = D80["focal_max_mm"] / D80["focal_min_mm"] * D80["digital_zoom_max"]  # 30x

# Drone / gimbal ranges (inspired by Keen-Kestrel vol_dataset.py: 30-120 m, nadir to oblique).
ALTITUDE_M = (15.0, 120.0)
PITCH_DEG = (30.0, 90.0)          # angle below the horizon: 90 = straight down (nadir)
SHALLOW_PITCH_DEG = (2.0, 30.0)   # near the horizon
SHALLOW_PITCH_P = 0.3             # share of frames looking near the horizon
# "Drone view" frames: how the landing gear gets into the image (Gazebo: legs detected as deer). Wide
# zoom, camera looking ahead and not too steeply down, drone leaning forward in fast flight.
DRONE_VIEW_P = 0.15
DRONE_VIEW_ZOOM = (1.0, 2.5)
DRONE_VIEW_PITCH_DEG = (3.0, 50.0)
DRONE_VIEW_GIMBAL_YAW_DEG = 60.0  # camera within +-60 deg of the nose
DRONE_VIEW_TILT_DEG = (12.0, 30.0)
# "Horizon view" frames (v5): low, almost level, wide zoom, so the sky, far trees and wind turbines are in the
# image (with the normal ranges the sky showed in only ~1.3 % of the frames: a level view from high up makes
# the deer smaller than DEER_PX). The deer-size rule still applies.
HORIZON_VIEW_P = 0.12
HORIZON_ALTITUDE_M = (15.0, 35.0)
HORIZON_PITCH_DEG = (2.0, 15.0)
HORIZON_ZOOM = (1.0, 3.0)
# Drone body: ArduPilot tilts up to 30 deg (ANGLE_MAX) when flying fast; the gimbal keeps the camera
# level, so the body (and its legs) moves in the image. Half the frames hover, half fly.
TILT_HOVER_DEG, TILT_FLYING_DEG = (0.0, 5.0), (5.0, 30.0)
GIMBAL_YAW_CENTERED_P = 0.5       # camera looking straight ahead; otherwise any yaw (D-80 turns 360)
FLY_FORWARD_P = 0.7               # the drone leans towards its nose (forward flight); else any direction
DRONE_MAX_DEPTH_M = 3.0           # pixels closer than this are the drone itself (stats only)

# Keep only views where a deer is a useful size in the image.
DEER_LENGTH_M = 1.52
DEER_PX = (15, 500)  # deer length in pixels

# Deer cluster rules (Keen-Kestrel gen_scene.py / CONOPS): radius <= 10 m, >= 2.5 m apart.
MAX_DEER = 6
CLUSTER_RADIUS_M = 10.0
MIN_SPACING_M = 2.5
NO_DEER_P = 0.1  # frames with no deer at all (props, clutter, landing gear only): teach "nothing here"

# One class. Mask value = class id + 1.
CLASSES = {0: "deer"}

# Deer models: name -> (USD file, probability, can wear accessories, copies in the pool).
# The accessories are cut for the AEAC decoy mesh (Keen-Kestrel PROPS.md), so only the two decoys wear them.
# Mix (v4): the CONOPS example decoy is the Flambeau full-body decoy (Canadian Tire) -> its Meshy model
# (with / without antlers) and the Keen-Kestrel AEAC decoy ~35 % each; "exact model may vary" -> 11 other
# realistic deer (prepare_extra_deer.py, with / without antlers) ~25 %; Quaternius low-poly ~5 %.
# Pool: 6 copies of the main models; 2 of the others (some are 0.3-1.8 M triangles: 6 copies each would
# cost GPU memory for models that rarely appear twice in one frame).
PROPS_DIR = os.path.join(ASSETS_DIR, "props")
DEER_MODELS = {
    "aeac_cerf_bois":      (os.path.join(ASSETS_DIR, "aeac_cerf_bois.usd"), 0.175, True, 6),
    "aeac_cerf_sans_bois": (os.path.join(ASSETS_DIR, "aeac_cerf_sans_bois.usd"), 0.175, True, 6),
    "meshy_flambeau_buck": (os.path.join(PROPS_DIR, "deer_meshy_flambeau_buck.usd"), 0.175, False, 6),
    "meshy_flambeau_buck_no_antlers": (os.path.join(PROPS_DIR, "deer_meshy_flambeau_buck_no_antlers.usd"), 0.175, False, 6),
    "quaternius_deer":     (os.path.join(PROPS_DIR, "quaternius_deer.usd"), 0.025, False, 2),
    "quaternius_stag":     (os.path.join(PROPS_DIR, "quaternius_stag.usd"), 0.025, False, 2),
}
with open(os.path.join(PROPS_DIR, "props.json")) as f:
    # deer_neighbor: excluded, it comes out ~1.5x too big after conversion (old glTF material extension).
    _others = [n for n in json.load(f).get("clean_deer", {})
               if not n.startswith("meshy_flambeau_buck") and not n.startswith("deer_neighbor")]
for _name in _others:  # the 11 other realistic deer share 25 %
    DEER_MODELS[_name] = (os.path.join(PROPS_DIR, f"deer_{_name}.usd"), 0.25 / len(_others), False, 2)
MIRROR_P = 0.5  # mirror a deer left/right: a head turned right becomes turned left (asymmetric poses)
# Colour of the AEAC decoy towards the Flambeau's lighter tan / orange (Canadian Tire photo), and a little
# brightness variation on every model. Multiplies the texture (OmniPBR "diffuse_tint").
DECOY_TINT_P = 0.7
DECOY_TINT_RGB = ((0.95, 1.25), (0.90, 1.10), (0.75, 1.00))  # r, g, b factor ranges (more orange = r up, b down)
DEER_BRIGHTNESS = (0.45, 1.15)  # darker end: v3 missed dark, grey deer seen from above in Gazebo (v5: 0.6 -> 0.45)
# v5: Gazebo deer look darker and duller than Isaac's: some deer get a grey-brown tint (orange taken out).
DEER_DULL_P = 0.2
DEER_DULL_RGB = ((0.70, 0.85), (0.85, 1.0), (0.95, 1.15))

# Things a decoy can wear (CONOPS: "deer wearing hat", ear tags, Task 2 leg bands / velcro).
# Keen-Kestrel measured where each goes on the decoy: ancrages_cerf.json (x = head, y = left, z = up).
#   name: (probability per decoy, USD file(s), anchor; None = same origin as the deer)
# Probabilities are higher than at the competition (a few deer out of many) so the model sees enough.
ANCHORS_FILE = os.path.join(os.path.expanduser(os.environ.get("KEEN_KESTREL", "~/Documents/zenith/Keen-Kestrel")),
                            "worlds", "aeac-2027", "models", "ancrages_cerf.json")  # set KEEN_KESTREL if elsewhere
TAG_CODES = ["3V", "K7", "GR", "I4", "PT", "AL", "5B", "WQ"]
WORN = {
    "head":     (0.25, ["chapeau_cowboy.usd", "casquette.usd"], "tete"),   # one hat or one cap
    "glasses":  (0.10, ["lunettes_soleil.usd"], "yeux"),
    "bandana":  (0.10, ["bandana.usd"], "cou"),
    "tag_left": (0.25, [f"etiquette_{c}.usd" for c in TAG_CODES], "oreille_gauche_face"),
    "tag_right": (0.25, [f"etiquette_{c}.usd" for c in TAG_CODES], "oreille_droite_face"),
    "bands":    (0.10, ["bandes_cible.usd"], None),
    "velcro":   (0.10, ["velcro_gauche.usd", "velcro_droit.usd"], None),
}

# Props on the ground, NOT labelled. name: (USD file, z offset so it rests on the ground, max per frame)
# Each frame: each prop appears with probability GROUND_PROP_P, in a random number up to its max.
GROUND_PROPS = {
    "glaciere":       ("glaciere.usd", 0.0, 2),
    "tapis":          ("tapis.usd", 0.0, 2),
    "boite":          ("boite.usd", 0.0, 2),
    "bouse":          ("bouse.usd", 0.0, 3),
    "oeuf":           ("oeuf.usd", 0.0, 5),
    "crotte":         ("crotte.usd", 0.0, 8),
    "chapeau_cowboy": ("chapeau_cowboy.usd", 0.077, 1),  # lying on the ground, brim down
    "casquette":      ("casquette.usd", 0.044, 1),
}
GROUND_PROP_P = 0.35
PROPS_RADIUS_M = 20.0   # around the deer cluster (campground-like area)
COOLER_BY_DEER_P = 0.5  # a cooler, when present, stands against a deer (left / right flank or in front)
PROP_GAP_M = 0.05       # free space kept between a prop and a deer's footprint or another prop

# Sensor effects (blur, noise, exposure, JPEG...): scripts/sensor_effects.py, shared with the Gazebo frames.
# Ground: share of frames on the real competition field (bake_site_ground.py, orthophoto 2024-05-15), and a
# per-frame colour variation of the ground texture (greener / drier / brighter).
SITE_GROUND_P = 0.4
# Along natural axes: brightness, greener (green up) / drier (red up, blue down).
GROUND_BRIGHTNESS = (0.85, 1.15)
GROUND_GREENER = (-0.06, 0.08)
GROUND_DRIER = (-0.04, 0.08)

# Ground: 100 m x 100 m textures baked by bake_ground.py from Poly Haven scans (repeated beyond 100 m).
GROUND_DIR = os.path.join(ASSETS_DIR, "ground")
GROUND_TILE_M = 100.0

# 3D clutter (Poly Haven models). Each file holds several variants side by side; each variant becomes
# one scatter "prototype". Per frame, each category gets a random density (some frames bare, some lush).
#   category: (model folder, density range per m2, scale range, keep-out around deer in m, pool size)
# Pool size = max copies per frame. Big views get thinned out (far-away grass is sub-pixel anyway).
SCATTER = {
    "grass":    ("grass_medium_02",        (0.0, 1.0),  (0.8, 1.8), 0.1, 6000),
    "bush":     ("wild_rooibos_bush",      (0.0, 0.03), (0.7, 1.5), 0.5, 600),
    "branches": ("dry_branches_medium_01", (0.0, 0.01), (0.8, 1.3), 0.5, 300),
    "rocks":    ("namaqualand_rocks_01",   (0.0, 0.05), (0.5, 2.5), 0.5, 1500),
}
SCATTER_MAX_HALF_M = 100.0   # scatter over the visible ground, at most 200 m x 200 m around the aim point

# Trees (v5, NOT labelled): background and hard negatives (dark round blobs from above, shelterbelts on the
# horizon). The Medicine Hat field is open prairie, so most frames have none.
#   name: (Poly Haven model folder, scale range, pool size). Scales give the heights of prairie
#   shelterbelt trees: island_tree_02 3.4 m -> 7-12 m; searsia (shrubs 0.7-2.3 m) -> 1-7 m (caragana-like
#   hedges). tree_small_02 (4.6 M polygons) and fir_sapling_medium (2.3 M) were tried: with them one worker
#   went past 16 GB of RAM (9.7 GB with these two, same as v4), so far fewer workers fit in memory.
TREES = {
    "tree_island": ("island_tree_02", (2.0, 3.5), 40),
    "tree_shrub":  ("searsia_lucida", (1.5, 3.0), 40),
}
TREE_P = 0.4                 # share of frames with trees
TREE_ROWS = (0, 2)           # shelterbelts: rows of trees 3.5-6 m apart, up to 150 m long
TREE_SINGLES = (0, 12)       # isolated trees
TREE_MAX_HALF_M = 400.0      # placed over the visible ground, at most 800 m x 800 m around the aim point
TREE_CAMERA_CLEARANCE_M = 12.0  # never right under / around the drone (a tree in front of the lens)

# Wind turbines (v5, NOT labelled). The real field has 2 Gamesa G90 (78 m tower, 90 m rotor, Keen-Kestrel
# site.json), ~1 km east of the deer; v3 detected one as a deer in Gazebo. White tower + nacelle + 3 blades,
# random size (other turbine models), heading and rotor angle; seen near the horizon, from above or far away.
TURBINE_HORIZON_P = 0.8     # in the horizon-view frames: turbines against the sky
TURBINE_P = 0.5              # frames that TRY to place turbines: ~1 in 5 succeeds (rotor kept clear of the drone,
                             # so mostly oblique views) -> ~10 % of the frames have one
TURBINE_MAX = 3
TURBINE_HUB_M = (65.0, 95.0)
TURBINE_ROTOR_D_M = (80.0, 115.0)
TURBINE_MAX_DIST_M = 3000.0  # from the camera
TURBINE_SPACING_M = 250.0
TURBINE_DEER_CLEARANCE_M = 30.0

# People (v5, NOT labelled): judges / competitors walk the field; from above a person is about deer-sized.
# Isaac Sim characters (remote asset library), arms lowered from their T-pose (see arms_down_pose). 0-3 per frame.
PEOPLE = ["male_adult_construction_01_new/male_adult_construction_01_new.usd",
          "original_male_adult_construction_02/male_adult_construction_02.usd",
          "female_adult_police_02/female_adult_police_02.usd",
          "original_male_adult_medical_01/male_adult_medical_01.usd"]
PEOPLE_P = 0.25
PEOPLE_MAX = 3
PEOPLE_RADIUS_M = (4.0, 40.0)  # from the cluster centre
# Utility poles and fences (v5, NOT labelled): thin vertical things and long rows of posts in the view.
POLES_P = 0.2                  # a line of wooden utility poles (10-12 m, cross-arm), 40-60 m apart
FENCE_P = 0.25                 # a fence: posts 1.2 m high every 3-5 m, 3 wires
FENCE_POSTS_MAX = 60
CLEAR_SKIES = [f"{NVIDIA}/Assets/Skies/Clear/{n}_4k.hdr" for n in [
    "noon_grass", "kloppenheim_02", "mealie_road", "qwantani", "signal_hill_sunrise",
    "syferfontein_18d_clear", "white_cliff_top", "evening_road_01"]]
CLOUDY_SKIES = [f"{NVIDIA}/Assets/Skies/Cloudy/{n}_4k.hdr" for n in [
    "champagne_castle_1", "kloofendal_48d_partly_cloudy", "table_mountain_1", "lakeside"]]
SKIES = CLEAR_SKIES + CLOUDY_SKIES

# Weather. The sky is an HDRI: a 360 deg photo of a real sky, used as a light all around the scene.
# It contains the real sun, so it gives ONE consistent sun + shadow (sharp on clear days, softer on
# cloudy ones). Rotating the HDRI changes where the sun comes from. (We first added a separate sun
# light too, but then every deer had two shadows: the HDRI's sun + ours.)
# Overcast uses a plain grey dome (no photo): light from every direction = no directional shadow.
OVERCAST_SKY = [None]
#   name: (probability, skies, sky intensity range)
WEATHER = {
    "clear":         (0.50, CLEAR_SKIES,  (800, 2000)),
    "partly_cloudy": (0.25, CLOUDY_SKIES, (800, 2000)),
    "overcast":      (0.25, OVERCAST_SKY, (1000, 2000)),
}

GROUND_SIZE_M = 20000.0  # big enough that we never see its edge, even looking near the horizon

# ----------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------
def set_transform(prim, matrix: Gf.Matrix4d):
    """Replace a prim's transform by a single 4x4 matrix."""
    UsdGeom.Xformable(prim).MakeMatrixXform().Set(matrix)


def pose_matrix(x, y, z, yaw_deg=0.0) -> Gf.Matrix4d:
    rotation = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw_deg))
    return rotation * Gf.Matrix4d().SetTranslate(Gf.Vec3d(x, y, z))


def rotation_matrix(axis, angle_deg) -> Gf.Matrix4d:
    return Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(*axis), angle_deg))


def sdf_pose_matrix(pose) -> Gf.Matrix4d:
    """Keen-Kestrel / SDF pose [x, y, z, roll, pitch, yaw] (m, rad), R = Rz(yaw) Ry(pitch) Rx(roll).
    Gf matrices multiply row vectors, so the product is written in the reverse order."""
    x, y, z, roll, pitch, yaw = pose
    return (rotation_matrix((1, 0, 0), math.degrees(roll)) * rotation_matrix((0, 1, 0), math.degrees(pitch))
            * rotation_matrix((0, 0, 1), math.degrees(yaw)) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(x, y, z)))


def look_at_matrix(eye: Gf.Vec3d, target: Gf.Vec3d, up: Gf.Vec3d) -> Gf.Matrix4d:
    """Camera transform that looks from eye to target (USD cameras look down their -Z axis)."""
    return Gf.Matrix4d().SetLookAt(eye, target, up).GetInverse()


def r(values, digits=4):
    """Round numbers (or nested lists of numbers) so the JSON stays readable."""
    if isinstance(values, (list, tuple, np.ndarray)):
        return [r(v, digits) for v in values]
    return round(float(values), digits)


# ----------------------------------------------------------------------------------------------
# Build the scene once (we only change attributes afterwards, which is fast)
# ----------------------------------------------------------------------------------------------
omni.usd.get_context().new_stage()
stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
UsdGeom.Xform.Define(stage, "/World")

# Ground: one big square with texture coordinates (UVs). Changing the UV range changes how many
# times the texture repeats, i.e. the apparent size of grass blades / pebbles.
# A grid of 200 m squares, not one big square: on a single 20 km triangle the renderer runs out of float
# precision and the texture turns into a mosaic of diamonds. Each square has its own texture coordinates
# (0 -> 2 tiles, + the frame's random offset); the texture repeats, so the squares join seamlessly.
GROUND_QUAD_M = 200.0
n_quads = int(GROUND_SIZE_M / GROUND_QUAD_M)
ground = UsdGeom.Mesh.Define(stage, "/World/Ground")
h = GROUND_SIZE_M / 2
ground.CreatePointsAttr([(-h + i * GROUND_QUAD_M, -h + j * GROUND_QUAD_M, 0)
                         for j in range(n_quads + 1) for i in range(n_quads + 1)])
ground.CreateFaceVertexCountsAttr([4] * n_quads * n_quads)
indices = []
for j in range(n_quads):
    for i in range(n_quads):
        corner = j * (n_quads + 1) + i
        indices += [corner, corner + 1, corner + n_quads + 2, corner + n_quads + 1]
ground.CreateFaceVertexIndicesAttr(indices)
ground.CreateSubdivisionSchemeAttr("none")
ground_uv = UsdGeom.PrimvarsAPI(ground).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)

# Ground materials: one OmniPBR material (NVIDIA's standard material) per baked ground texture.
# Loaded once; each frame we just bind a random one.
def create_textured_material(path, albedo, normal, rough):
    omni.kit.commands.execute("CreateMdlMaterialPrim", mtl_url="OmniPBR.mdl", mtl_name="OmniPBR", mtl_path=path)
    shader = UsdShade.Shader(stage.GetPrimAtPath(path + "/Shader"))
    shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(albedo)
    normal_input = shader.CreateInput("normalmap_texture", Sdf.ValueTypeNames.Asset)
    normal_input.Set(normal)
    normal_input.GetAttr().SetColorSpace("raw")  # a normal map is data, not a color
    shader.CreateInput("reflectionroughness_texture", Sdf.ValueTypeNames.Asset).Set(rough)
    shader.CreateInput("reflection_roughness_texture_influence", Sdf.ValueTypeNames.Float).Set(1.0)
    return UsdShade.Material(stage.GetPrimAtPath(path))


with open(os.path.join(GROUND_DIR, "grounds.json")) as f:
    ground_variants = json.load(f)["variants"]
ground_names = [v["name"] for v in ground_variants]
ground_materials = []  # list of (name, material, is the real competition site)
for variant in ground_variants:
    name = variant["name"]
    files = [os.path.join(GROUND_DIR, f"{name}_{kind}.jpg") for kind in ("albedo", "normal", "rough")]
    ground_materials.append((name, create_textured_material(f"/World/Looks/{name}", *files), bool(variant.get("site"))))

# Scatter: a pool of copies of each model, created once. Each frame we move the copies we need and hide
# the others. Copies are "instanceable": the GPU stores each model once, however many copies we show.
# (We first tried a UsdGeom.PointInstancer, which is the usual tool for this, but in this Isaac Sim
#  version it broke the semantic labels: the deer stopped getting boxes.)
model_stages = []  # keep the opened model files alive: if a stage is freed, its prims die


def make_pool(parent, category, folder, pool_size):
    """`pool_size` hidden copies of a Poly Haven model under `parent`, cycling through its variants.
    Returns [(copy prim path, half width of that variant in m)]."""
    model_file = os.path.join(ASSETS_DIR, "polyhaven", "models", folder, folder + "_1k.usdc")
    model_stage = Usd.Stage.Open(model_file)
    model_stages.append(model_stage)
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    variants = []  # (path inside the file, center, half width) of each variant, e.g. grass_medium_02_a ... _e
    for variant in model_stage.GetDefaultPrim().GetChildren():
        if variant.GetTypeName() == "Xform":
            box = bbox_cache.ComputeWorldBound(variant).ComputeAlignedRange()
            size = box.GetMax() - box.GetMin()
            variants.append((variant.GetPath(), box.GetMidpoint(), max(size[0], size[1]) / 2))

    # One small in-memory layer per variant: it references the WHOLE file (default prim) and switches the
    # other variants off. Referencing the variant prim directly loses its material: the meshes are bound to
    # <root>/_materials, outside the referenced prim, and USD drops such bindings ("refers to a path outside
    # the scope of the reference"), so v3/v4 clutter rendered untextured grey (blue-grey rocks, white trees).
    variant_layers = {}
    for variant_path, _, _ in variants:
        layer_stage = Usd.Stage.CreateInMemory()
        root = layer_stage.DefinePrim("/root")
        root.GetReferences().AddReference(model_file)
        layer_stage.SetDefaultPrim(root)
        for other, _, _ in variants:
            if other != variant_path:
                layer_stage.OverridePrim(f"/root/{other.name}").SetActive(False)
        # Each Poly Haven material has a MaterialX surface (Blender Principled graph) AND a UsdPreviewSurface.
        # RTX picks MaterialX, which renders the rocks black: use the UsdPreviewSurface when there is one.
        for prim in layer_stage.Traverse():
            if prim.IsA(UsdShade.Material):
                material = UsdShade.Material(prim)
                mtlx, preview = material.GetSurfaceOutput("mtlx"), material.GetSurfaceOutput()
                if mtlx and preview and preview.HasConnectedSource():
                    mtlx.GetAttr().SetConnections([])  # empty list = no MaterialX surface
        model_stages.append(layer_stage)  # keep the in-memory layer alive
        variant_layers[variant_path] = layer_stage.GetRootLayer().identifier

    pool = []
    for i in range(pool_size):
        variant_path, center, half_width = variants[i % len(variants)]
        copy = UsdGeom.Xform.Define(stage, f"{parent}/{category}_{i}")  # moved every frame
        # Variants sit side by side in the file: shift this one back to the origin (feet on the ground).
        offset = UsdGeom.Xform.Define(stage, copy.GetPath().AppendChild("offset"))
        offset.AddTranslateOp().Set(Gf.Vec3d(-center[0], -center[1], 0))
        model = stage.DefinePrim(offset.GetPath().AppendChild("model"))
        model.GetReferences().AddReference(variant_layers[variant_path])  # this variant only, with its materials
        model.SetInstanceable(True)
        UsdGeom.Imageable(copy).MakeInvisible()
        pool.append((copy.GetPath(), half_width))
    return pool


UsdGeom.Xform.Define(stage, "/World/Scatter")  # parent of all copies: hiding it hides all clutter
scatter_pool = {}  # category -> list of copy prim paths (paths, not prims: see label pass below)
for category, (folder, *_, pool_size) in SCATTER.items():
    scatter_pool[category] = [path for path, _ in make_pool("/World/Scatter", category, folder, pool_size)]

UsdGeom.Xform.Define(stage, "/World/Trees")
tree_pool = {}  # name -> [(copy path, half width of its crown at scale 1)]
for name, (folder, _, pool_size) in TREES.items():
    tree_pool[name] = make_pool("/World/Trees", name, folder, pool_size)


# Wind turbines: built from simple shapes (like Keen-Kestrel's build_world.py), at unit size: hub at
# 1 m, rotor radius 1 m; each frame scales the parts to the turbine's real size.
def prism(path, sides, radius_bottom, radius_top, height, angle0=0.0):
    """Closed prism along +z from z=0 to `height`; radii are (x, y) so it can be flat (a blade)."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    points, counts, indices = [], [], []
    for z, (rx, ry) in [(0.0, radius_bottom), (height, radius_top)]:
        for k in range(sides):
            a = angle0 + 2 * math.pi * k / sides
            points.append((rx * math.cos(a), ry * math.sin(a), z))
    for k in range(sides):  # side faces
        counts.append(4)
        indices += [k, (k + 1) % sides, sides + (k + 1) % sides, sides + k]
    counts += [sides, sides]  # bottom and top caps
    indices += list(reversed(range(sides))) + list(range(sides, 2 * sides))
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr("none")
    return mesh


turbine_material = UsdShade.Material.Define(stage, "/World/Looks/turbine_white")
turbine_shader = UsdShade.Shader.Define(stage, "/World/Looks/turbine_white/Shader")
turbine_shader.CreateIdAttr("UsdPreviewSurface")
turbine_shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
turbine_material.CreateSurfaceOutput().ConnectToSource(turbine_shader.ConnectableAPI(), "surface")

UsdGeom.Xform.Define(stage, "/World/Turbines")
turbine_pool = []  # {"root", "tower", "head", "rotor"} paths
for i in range(TURBINE_MAX):
    root = f"/World/Turbines/turbine_{i}"
    UsdGeom.Xform.Define(stage, root)                      # base on the ground, yaw = rotor facing
    tower = UsdGeom.Xform.Define(stage, root + "/tower")   # scaled to the hub height
    prism(root + "/tower/mesh", 16, (0.028, 0.028), (0.017, 0.017), 1.0)  # G90: ~4.2 m -> ~2.6 m wide
    head = UsdGeom.Xform.Define(stage, root + "/head")     # at hub height, scaled by the rotor radius
    nacelle = UsdGeom.Cube.Define(stage, root + "/head/nacelle")  # ~10 x 3.5 x 3.5 m for a 45 m blade
    nacelle.AddTranslateOp().Set(Gf.Vec3d(-0.07, 0, 0))
    nacelle.AddScaleOp().Set(Gf.Vec3f(0.12, 0.04, 0.042))
    hub = UsdGeom.Sphere.Define(stage, root + "/head/hub")
    hub.AddTranslateOp().Set(Gf.Vec3d(0.06, 0, 0))
    hub.CreateRadiusAttr(0.04)
    rotor = UsdGeom.Xform.Define(stage, root + "/head/rotor")  # spins about the x axis (nacelle axis)
    for k in range(3):
        blade = UsdGeom.Xform.Define(stage, f"{root}/head/rotor/blade_{k}")
        blade.AddTranslateOp().Set(Gf.Vec3d(0.08, 0, 0))
        blade.AddRotateXOp().Set(120.0 * k)
        # Tapered flat blade in the rotor plane: chord ~3.5 m at the root, ~1 m at the tip, 45 m long.
        prism(f"{root}/head/rotor/blade_{k}/mesh", 6, (0.012, 0.04), (0.005, 0.012), 1.0)
    UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(root)).Bind(turbine_material)
    UsdGeom.Imageable(stage.GetPrimAtPath(root)).MakeInvisible()
    turbine_pool.append({"root": Sdf.Path(root), "tower": tower.GetPath(), "head": head.GetPath(),
                         "rotor": rotor.GetPath()})


def simple_material(path, rgb, roughness=0.8):
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def arms_down_pose(skeleton, spread_deg):
    """Local joint transforms of the character's rest pose (a T-pose) with both upper arms rotated down,
    spread_deg away from the body. (Isaac's walk / idle animations use another rig (81 joints, other names):
    Isaac retargets them at runtime, plain USD binding cannot, so the people stayed in T-pose.)"""
    joints = list(skeleton.GetJointsAttr().Get())
    local = list(skeleton.GetRestTransformsAttr().Get())
    topology = UsdSkel.Topology(joints)
    for name, side in (("L_Upperarm", 1), ("R_Upperarm", -1)):
        matches = [i for i, j in enumerate(joints) if j.split("/")[-1] == name]
        if not matches:
            continue
        i = matches[0]
        world = UsdSkel.ConcatJointTransforms(topology, Vt.Matrix4dArray(local))
        child = next(k for k, j in enumerate(joints) if j.startswith(joints[i] + "/") and j.count("/") == joints[i].count("/") + 1)
        pivot = world[i].ExtractTranslation()
        arm = (world[child].ExtractTranslation() - pivot).GetNormalized()
        a = math.radians(spread_deg)
        target = Gf.Vec3d(side * math.sin(a), 0, -math.cos(a))  # skeleton space: z up, x = the arm's side
        turn = Gf.Matrix4d().SetRotate(Gf.Rotation(arm, target))
        about_shoulder = Gf.Matrix4d().SetTranslate(-pivot) * turn * Gf.Matrix4d().SetTranslate(pivot)
        local[i] = world[i] * about_shoulder * world[topology.GetParent(i)].GetInverse()
    return joints, local


# People: Isaac Sim characters (skinned), each posed by a one-frame SkelAnimation made from its own rest pose.
UsdGeom.Xform.Define(stage, "/World/People")
people_pool = []  # {"path", "skeletons", "height", "model"}
for k in range(PEOPLE_MAX):
    for file in PEOPLE:
        name = os.path.basename(file)[:-4]
        root = UsdGeom.Xform.Define(stage, f"/World/People/{name}_{k}")    # placed every frame
        model = stage.DefinePrim(root.GetPath().AppendChild("model"))
        model.GetReferences().AddReference(f"{ASSETS_ROOT}/Isaac/People/Characters/{file}")
        skeletons = [p.GetPath() for p in Usd.PrimRange(model) if p.IsA(UsdSkel.Skeleton)]
        box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeUntransformedBound(model)
        box = box.ComputeAlignedRange()
        size = box.GetMax() - box.GetMin()
        if box.IsEmpty() or not skeletons:
            print(f"person {file}: not loaded, skipped", flush=True)
            stage.RemovePrim(root.GetPath())
            continue
        # The characters may be Y-up and/or in centimetres: stand them up (Z-up) and remember their height.
        y_up = size[1] > size[2]
        if y_up:
            UsdGeom.Xformable(model).AddRotateXOp().Set(90.0)
        # The pose is bound ONCE, here (a binding changed between frames only shows one render later).
        spread = random.uniform(6, 25)
        for n, skeleton in enumerate(skeletons):
            joints, local = arms_down_pose(UsdSkel.Skeleton(stage.GetPrimAtPath(skeleton)), spread)
            pose = UsdSkel.Animation.Define(stage, f"/World/Anims/{name}_{k}_{n}")
            translations, rotations, scales = UsdSkel.DecomposeTransforms(Vt.Matrix4dArray(local))
            pose.CreateJointsAttr(joints)
            pose.CreateTranslationsAttr(translations)
            pose.CreateRotationsAttr(rotations)
            pose.CreateScalesAttr(scales)
            UsdSkel.BindingAPI.Apply(stage.GetPrimAtPath(skeleton)).CreateAnimationSourceRel().SetTargets([pose.GetPath()])
        UsdGeom.Imageable(root).MakeInvisible()
        people_pool.append({"path": root.GetPath(), "model": name, "arm_spread_deg": round(spread, 1),
                            "height": size[1] if y_up else size[2]})
print("People:", {p["model"]: round(p["height"], 2) for p in people_pool[:len(PEOPLE)]}, "(height in file units)")

# Utility poles: wooden pole + cross-arm, unit height (scaled per pole). Fences: posts + 3 wires.
wood = simple_material("/World/Looks/wood", (0.33, 0.26, 0.19))
metal = simple_material("/World/Looks/wire", (0.45, 0.45, 0.45), 0.5)
UsdGeom.Xform.Define(stage, "/World/Structures")
pole_pool = []
for i in range(8):
    pole = UsdGeom.Xform.Define(stage, f"/World/Structures/pole_{i}")
    prism(f"{pole.GetPath()}/post", 10, (0.013, 0.013), (0.011, 0.011), 1.0)  # 11 m pole: ~0.28 -> 0.24 m wide
    arm = UsdGeom.Cube.Define(stage, f"{pole.GetPath()}/arm")                  # 2.4 m cross-arm near the top
    arm.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.93))
    arm.AddScaleOp().Set(Gf.Vec3f(0.006, 0.11, 0.006))
    UsdShade.MaterialBindingAPI.Apply(pole.GetPrim()).Bind(wood)
    UsdGeom.Imageable(pole).MakeInvisible()
    pole_pool.append(pole.GetPath())
fence_posts = []
for i in range(FENCE_POSTS_MAX):
    post = prism(f"/World/Structures/fence_post_{i}", 8, (0.05, 0.05), (0.045, 0.045), 1.2)
    UsdShade.MaterialBindingAPI.Apply(post.GetPrim()).Bind(wood)
    UsdGeom.Imageable(post).MakeInvisible()
    fence_posts.append(post.GetPath())
fence_wires = []
for i in range(3):  # unit length along x, scaled to the fence length
    wire = UsdGeom.Cube.Define(stage, f"/World/Structures/fence_wire_{i}")
    UsdShade.MaterialBindingAPI.Apply(wire.GetPrim()).Bind(metal)
    UsdGeom.Imageable(wire).MakeInvisible()
    fence_wires.append(wire.GetPath())

# Light: one dome light around the whole scene, textured with an HDRI sky (see WEATHER).
sky = UsdLux.DomeLight.Define(stage, "/World/Sky")

def add_reference(path, usd_file, matrix=None):
    """A prim at `path` that loads `usd_file`, optionally placed by `matrix`."""
    prim = stage.DefinePrim(path, "Xform")
    prim.GetReferences().AddReference(usd_file)
    if matrix is not None:
        set_transform(prim, matrix)
    return prim


# Deer pool: MAX_DEER copies of each model. Unused ones are hidden each frame.
# Each decoy copy also gets every accessory as a child prim, placed on its anchor and hidden; a frame
# shows the ones it picked. Children move with the deer and stay visible in the label pass, so a hat is
# part of the deer's box ("deer wearing hat" is still a deer).
with open(ANCHORS_FILE) as f:
    anchors = json.load(f)["modeles"]["aeac_cerf_bois"]["ancrages"]  # same anchors on both decoys


def original_colour(shader, name):
    """The colour a shader input has before we tint it (white = 1 if it was never set)."""
    shader_input = shader.GetInput(name)
    value = shader_input.Get() if shader_input else None
    return tuple(value)[:3] if value is not None else (1.0, 1.0, 1.0)


def tint_targets(root_path):
    """Shader inputs that multiply a model's colour texture, found under one deer copy (each copy has its
    own copy of the materials, so each deer can get its own tint):
      - glTF material made by Isaac's asset converter (gltf/pbr.mdl, gltf_material): "base_color_factor"
        (all our deer). Not the "scale" of its texture nodes: that one scales the UVs, not the colour;
      - OmniPBR (MDL): "diffuse_tint";
      - UsdPreviewSurface: the "scale" of the UsdUVTexture node feeding diffuseColor.
    Each target is (shader path, input, original colour): the tint MULTIPLIES the original value. Untextured
    models (Quaternius) keep their whole colour in base_color_factor, so replacing it would make them white."""
    targets = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root_path)):
        if not prim.IsA(UsdShade.Shader):
            continue
        shader = UsdShade.Shader(prim)
        source = shader.GetSourceAsset("mdl")
        if source and source.path.endswith("pbr.mdl") and shader.GetSourceAssetSubIdentifier("mdl") == "gltf_material":
            targets.append((prim.GetPath(), "base_color_factor", original_colour(shader, "base_color_factor")))
        elif source and "OmniPBR" in source.path:
            targets.append((prim.GetPath(), "diffuse_tint", original_colour(shader, "diffuse_tint")))
        elif shader.GetIdAttr().Get() == "UsdPreviewSurface":
            diffuse = shader.GetInput("diffuseColor")
            if diffuse and diffuse.HasConnectedSource():
                texture = diffuse.GetConnectedSource()[0].GetPrim()
                scale = original_colour(UsdShade.Shader(texture), "scale")
                targets.append((texture.GetPath(), "scale", scale))
    return targets


bbox_cache_local = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])


def footprint(prim):
    """(x min, x max, y min, y max) of a model on the ground, in its own frame (x = head for the deer)."""
    box = bbox_cache_local.ComputeUntransformedBound(prim).ComputeAlignedRange()
    lo, hi = box.GetMin(), box.GetMax()
    return (lo[0], hi[0], lo[1], hi[1])


deer_pool = []  # list of {"model", "path", "worn": {slot: [child paths]}, "tint": [(shader path, kind, original colour)]}
for model_name, (usd_file, _, wears, copies) in DEER_MODELS.items():
    for i in range(copies):
        prim = add_reference(f"/World/Deer/{model_name}_{i}", usd_file)
        semantics.add_labels(prim, labels="deer", taxonomy="class")
        # Same size for every model: DEER_LENGTH_M from nose to tail, like the CONOPS decoy (Flambeau, 152 cm).
        # prepare_extra_deer.py scaled the extra models by their body below the neck only, so with the
        # head they came out ~20 % longer than the AEAC decoy. Measured before the accessories are added.
        x0, x1, y0, y1 = footprint(prim)
        model_scale = DEER_LENGTH_M / (x1 - x0)
        model_footprint = tuple(v * model_scale for v in (x0, x1, y0, y1))
        worn = {}
        if wears:
            for slot, (_, files, anchor) in WORN.items():
                matrix = sdf_pose_matrix(anchors[anchor]["pose"]) if anchor else Gf.Matrix4d(1)
                worn[slot] = []
                for k, file in enumerate(files):
                    child = add_reference(f"{prim.GetPath()}/{slot}_{k}", os.path.join(PROPS_DIR, file), matrix)
                    UsdGeom.Imageable(child).MakeInvisible()
                    worn[slot].append(child.GetPath())
        deer_pool.append({"model": model_name, "path": prim.GetPath(), "worn": worn,
                          "tint": tint_targets(prim.GetPath()), "footprint": model_footprint, "scale": model_scale})
print("Deer model scale (to nose-tail DEER_LENGTH_M):",
      {name: round(next(d["scale"] for d in deer_pool if d["model"] == name), 3) for name in DEER_MODELS})
print("Deer models:", {name: len([d for d in deer_pool if d["model"] == name and d["tint"]]) > 0
                       for name in DEER_MODELS}, "(True = colour can be varied)")

# Ground props pool (not labelled): hidden with the clutter in the label pass.
UsdGeom.Xform.Define(stage, "/World/Props")
props_pool = {}  # name -> list of prim paths
# name -> (half length x, half width y, radius, centre x, centre y): its footprint, from its bounding box.
# The centre matters: the cooler's origin is on one edge (Keen-Kestrel model), not in its middle.
props_size = {}
for name, (file, _, max_count) in GROUND_PROPS.items():
    props_pool[name] = []
    for i in range(max_count):
        prim = add_reference(f"/World/Props/{name}_{i}", os.path.join(PROPS_DIR, file))
        if i == 0:
            x0, x1, y0, y1 = footprint(prim)
            props_size[name] = ((x1 - x0) / 2, (y1 - y0) / 2, math.hypot(x1 - x0, y1 - y0) / 2,
                                (x0 + x1) / 2, (y0 + y1) / 2)
        UsdGeom.Imageable(prim).MakeInvisible()
        props_pool[name].append(prim.GetPath())
print("Prop footprints (half x, half y, radius m):", {n: r(v, 2) for n, v in props_size.items()})

# The drone (Keen-Kestrel zenith_hexa, converted by convert_props.py). Placed around the camera each
# frame; hidden in the label pass. The D-80 sits CAMERA_OFFSET under the body origin.
with open(os.path.join(PROPS_DIR, "props.json")) as f:
    CAMERA_OFFSET = Gf.Vec3d(*json.load(f)["hexa"]["camera_offset_m"])
hexa = add_reference("/World/Hexa", os.path.join(PROPS_DIR, "zenith_hexa.usd"))

# Camera with the D-80 sensor size. Near clip 5 cm: the landing gear is only ~0.5 m from the lens
# (the default 1 m would hide it). Far clip 30 km: views near the horizon.
camera = UsdGeom.Camera.Define(stage, "/World/D80_Zoom")
camera.CreateHorizontalApertureAttr(D80["sensor_width_mm"])
camera.CreateVerticalApertureAttr(D80["sensor_height_mm"])
camera.CreateClippingRangeAttr(Gf.Vec2f(0.05, 30000.0))

# Replicator: a render product is "this camera at this resolution"; annotators read data from it.
render_product = rep.create.render_product(str(camera.GetPath()), (W, H))
annotators = {}
for name in ["rgb", "distance_to_image_plane"]:
    annotators[name] = rep.AnnotatorRegistry.get_annotator(name)
    annotators[name].attach([render_product])

# ----------------------------------------------------------------------------------------------
# Randomizers (plain Python). Each one returns what it chose, for the metadata file.
# ----------------------------------------------------------------------------------------------
def set_tint(shader_path, kind, rgb, original=(1.0, 1.0, 1.0)):
    """Multiply a material's colour by rgb (see tint_targets for the input used by each material type)."""
    rgb = [c * o for c, o in zip(rgb, original)]
    shader = UsdShade.Shader(stage.GetPrimAtPath(shader_path))
    if kind in ("base_color_factor", "diffuse_tint"):
        shader.CreateInput(kind, Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    else:
        shader.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*rgb, 1.0))


def randomize_ground():
    # The real competition field (orthophoto tiles) in SITE_GROUND_P of the frames, if they were baked.
    site = [m for m in ground_materials if m[2]]
    pool = site if site and random.random() < SITE_GROUND_P else [m for m in ground_materials if not m[2]]
    name, material, is_site = random.choice(pool)
    UsdShade.MaterialBindingAPI.Apply(ground.GetPrim()).Bind(material)
    brightness, greener, drier = (random.uniform(*GROUND_BRIGHTNESS), random.uniform(*GROUND_GREENER),
                                  random.uniform(*GROUND_DRIER))
    tint = [brightness * (1 + drier - greener / 2), brightness * (1 + greener), brightness * (1 - drier - greener / 2)]
    set_tint(material.GetPath().AppendChild("Shader"), "diffuse_tint", tint)
    # The baked texture covers GROUND_TILE_M at its real scale; shift it randomly each frame.
    k = GROUND_QUAD_M / GROUND_TILE_M  # texture tiles per ground square
    du, dv = random.random(), random.random()
    ground_uv.Set(Vt.Vec2fArray([(du, dv), (du + k, dv), (du + k, dv + k), (du, dv + k)] * n_quads * n_quads))
    return {"texture": name, "competition_site": is_site, "tint": r(tint, 3), "texture_offset": r([du, dv], 3)}


def randomize_lights():
    # 1. Weather decides which skies are allowed.
    names = list(WEATHER)
    weather = random.choices(names, weights=[WEATHER[n][0] for n in names])[0]
    _, skies, intensity_range = WEATHER[weather]

    # 2. Sky (dome light). None = overcast: no photo, a uniform grey sky.
    sky_file = random.choice(skies)
    intensity = random.uniform(*intensity_range)
    rotation = random.uniform(0, 360)  # spins the HDRI, so the sun comes from a random direction
    grey = random.uniform(0.75, 1.0) if sky_file is None else 1.0  # how dark the clouds are

    sky.GetTextureFileAttr().Set(sky_file or "")  # "" = no texture
    sky.GetColorAttr().Set(Gf.Vec3f(grey, grey, grey))
    sky.GetIntensityAttr().Set(intensity)
    set_transform(sky.GetPrim(), pose_matrix(0, 0, 0, yaw_deg=rotation))
    return {
        "weather": weather,
        "sky_hdri": os.path.basename(sky_file) if sky_file else "uniform_overcast",
        "sky_intensity": r(intensity, 1),
        "sky_rotation_deg": r(rotation, 2),
        "overcast_grey": r(grey, 3),
    }


def randomize_deer():
    """Place 0-6 deer in a cluster (random models and accessories), hide the rest. One dict per deer."""
    count = 0 if random.random() < NO_DEER_P else random.randint(1, MAX_DEER)
    positions = []
    while len(positions) < count:  # rejection sampling: retry until spacing is respected
        radius = CLUSTER_RADIUS_M * math.sqrt(random.random())
        angle = random.uniform(0, 2 * math.pi)
        p = (radius * math.cos(angle), radius * math.sin(angle))
        if all(math.dist(p, q) >= MIN_SPACING_M for q in positions):
            positions.append(p)

    # Pick a model for each deer (weighted, among models that still have a free copy in the pool).
    names = list(DEER_MODELS)
    free = {name: [d for d in deer_pool if d["model"] == name] for name in names}
    for copies in free.values():
        random.shuffle(copies)
    used = set()
    deer = []
    for x, y in positions:
        available = [n for n in names if free[n]]
        model = random.choices(available, weights=[DEER_MODELS[n][1] for n in available])[0]
        slot = free[model].pop()
        used.add(slot["path"])
        prim = stage.GetPrimAtPath(slot["path"])
        yaw = random.uniform(0, 360)
        mirrored = random.random() < MIRROR_P
        # Size fix (see deer_pool) and mirror = scale -1 across the deer's own left/right axis (y), before
        # turning it to its heading.
        k = slot["scale"]
        mirror = Gf.Matrix4d().SetScale(Gf.Vec3d(k, -k if mirrored else k, k))
        set_transform(prim, mirror * pose_matrix(x, y, 0, yaw_deg=yaw))
        UsdGeom.Imageable(prim).MakeVisible()

        # Colour: AEAC decoy often pushed towards the Flambeau tan/orange; every model a bit brighter/darker.
        brightness = random.uniform(*DEER_BRIGHTNESS)
        tint = [brightness] * 3
        if model.startswith("aeac_") and random.random() < DECOY_TINT_P:
            tint = [brightness * random.uniform(*rng_) for rng_ in DECOY_TINT_RGB]
        if random.random() < DEER_DULL_P:  # greyer, less orange (Gazebo's deer look like that)
            tint = [t * random.uniform(*rng_) for t, rng_ in zip(tint, DEER_DULL_RGB)]
        for shader_path, kind, original in slot["tint"]:
            set_tint(shader_path, kind, tint, original)

        # Accessories: each slot independently; at most one file per slot (e.g. hat OR cap).
        worn = []
        for name, children in slot["worn"].items():
            chosen = random.randrange(len(children)) if random.random() < WORN[name][0] else None
            for k, child in enumerate(children):
                if k == chosen:
                    UsdGeom.Imageable(stage.GetPrimAtPath(child)).MakeVisible()
                    worn.append(os.path.splitext(WORN[name][1][k])[0])
                else:
                    UsdGeom.Imageable(stage.GetPrimAtPath(child)).MakeInvisible()
        deer.append({
            "prim": str(slot["path"]),
            "class_id": 0,
            "model": model,
            "mirrored": mirrored,
            "scale": r(slot["scale"], 3),
            "tint": r(tint, 3),
            "wearing": worn,
            "position_m": r([x, y, 0.0], 3),  # feet on the ground, origin of the model
            # On the ground in the deer's own frame (x min, x max, y min, y max); mirroring flips y.
            "footprint_m": r(mirror_footprint(slot["footprint"]) if mirrored else slot["footprint"], 3),
            "yaw_deg": r(yaw, 2),             # head direction, from East, counter-clockwise
        })
    for d in deer_pool:
        if d["path"] not in used:
            UsdGeom.Imageable(stage.GetPrimAtPath(d["path"])).MakeInvisible()
    return deer


def mirror_footprint(f):
    return (f[0], f[1], -f[3], -f[2])


def inside_deer(x, y, deer, margin):
    """True if ground point (x, y) is under a deer (its model's footprint) or within `margin` of it."""
    for d in deer:
        dx, dy = x - d["position_m"][0], y - d["position_m"][1]
        yaw = math.radians(d["yaw_deg"])
        along = dx * math.cos(yaw) + dy * math.sin(yaw)    # in the deer's own frame
        across = -dx * math.sin(yaw) + dy * math.cos(yaw)
        x0, x1, y0, y1 = d["footprint_m"]
        if x0 - margin < along < x1 + margin and y0 - margin < across < y1 + margin:
            return True
    return False


def cooler_against(d, size):
    """Ground (x, y, yaw) of the CENTRE of a cooler standing against deer d: left / right flank or in front,
    just outside the model's own footprint (so it also fits the bigger models and mirrored deer)."""
    hx, hy = size[:2]
    x0, x1, y0, y1 = d["footprint_m"]
    turn = random.choice([0, 90])           # cooler along the deer or across it
    half_x, half_y = (hx, hy) if turn == 0 else (hy, hx)
    side = random.choice(["left", "right", "front"])
    if side == "front":                     # in front of the nose / chest
        lx, ly = x1 + half_x + PROP_GAP_M, random.uniform(y0 + half_y, y1 - half_y) if y1 - y0 > 2 * half_y else 0
    else:                                   # against the flank, somewhere along the body
        lx = random.uniform(x0 + 0.25 * (x1 - x0), x1 - 0.25 * (x1 - x0))
        ly = y1 + half_y + PROP_GAP_M if side == "left" else y0 - half_y - PROP_GAP_M
    yaw = math.radians(d["yaw_deg"])
    x = d["position_m"][0] + lx * math.cos(yaw) - ly * math.sin(yaw)
    y = d["position_m"][1] + lx * math.sin(yaw) + ly * math.cos(yaw)
    return x, y, d["yaw_deg"] + turn + random.choice([0, 180])


def randomize_props(deer):
    """Competition props on the ground around the cluster (NOT labelled).
    Returns ({name: count}, [(x, y) of every prop placed])."""
    placed, positions = {}, []
    occupied = []  # (x, y, radius) of the props already placed: props do not overlap each other

    def free_spot(x, y, radius, skip=None):
        """Not under any deer (except `skip`, the one a cooler leans against) and not on another prop."""
        others = [d for d in deer if d is not skip]
        return (not inside_deer(x, y, others, radius + PROP_GAP_M)
                and all(math.dist((x, y), (ox, oy)) > radius + o_r + PROP_GAP_M for ox, oy, o_r in occupied))

    for name, (_, z, _) in GROUND_PROPS.items():
        paths = props_pool[name]
        count = random.randint(1, len(paths)) if random.random() < GROUND_PROP_P else 0
        for i, path in enumerate(paths):
            prim = stage.GetPrimAtPath(path)
            if i >= count:
                UsdGeom.Imageable(prim).MakeInvisible()
                continue
            size = props_size[name][2]
            spot = None
            if name == "glaciere" and deer and random.random() < COOLER_BY_DEER_P:
                for _ in range(10):  # against a deer: flank or front, outside its footprint
                    d = random.choice(deer)
                    x, y, yaw = cooler_against(d, props_size[name])
                    if free_spot(x, y, size, skip=d):
                        spot = (x, y, yaw)
                        break
            for _ in range(50 if spot is None else 0):  # anywhere around the cluster, clear of deer and props
                radius = PROPS_RADIUS_M * math.sqrt(random.random())
                angle = random.uniform(0, 2 * math.pi)
                x, y = radius * math.cos(angle), radius * math.sin(angle)
                if free_spot(x, y, size + 0.3):
                    spot = (x, y, random.uniform(0, 360))
                    break
            if spot is None:  # crowded frame: leave this one out
                UsdGeom.Imageable(prim).MakeInvisible()
                count = i
                continue
            x, y, yaw = spot  # where the prop's centre goes; its origin may be off-centre
            occupied.append((x, y, size))
            cx, cy = props_size[name][3:]
            a = math.radians(yaw)
            x, y = x - (cx * math.cos(a) - cy * math.sin(a)), y - (cx * math.sin(a) + cy * math.cos(a))
            matrix = pose_matrix(x, y, z, yaw_deg=yaw)
            set_transform(prim, matrix)
            UsdGeom.Imageable(prim).MakeVisible()
            positions.append(tuple(matrix.ExtractTranslation())[:2])
        placed[name] = count
    return placed, positions


def randomize_camera(deer, prop_positions=()):
    """Pick zoom, altitude, pitch and heading so that a deer is DEER_PX[0]-DEER_PX[1] pixels long.

    Zoom 1-30x, log-uniform (as many frames at 2-4x as at 10-20x). Up to 10x it is optical (focal length).
    Past 10x it is digital: we render with the equivalent focal length (same field of view), and
    apply_sensor_effects() then throws away the detail the sensor would not have (crop + upscale).
    """
    mode = random.random()
    drone_view = mode < DRONE_VIEW_P
    horizon_view = not drone_view and mode < DRONE_VIEW_P + HORIZON_VIEW_P
    zoom_range = DRONE_VIEW_ZOOM if drone_view else HORIZON_ZOOM if horizon_view else (1, ZOOM_MAX)
    while True:
        zoom = math.exp(random.uniform(*[math.log(z) for z in zoom_range]))
        optical_zoom = min(zoom, D80["focal_max_mm"] / D80["focal_min_mm"])
        focal = D80["focal_min_mm"] * zoom  # equivalent focal length (field of view of the final image)
        altitude = random.uniform(*(HORIZON_ALTITUDE_M if horizon_view else ALTITUDE_M))
        if drone_view:
            pitch = random.uniform(*DRONE_VIEW_PITCH_DEG)
        elif horizon_view:
            pitch = random.uniform(*HORIZON_PITCH_DEG)
        else:
            pitch = random.uniform(*(SHALLOW_PITCH_DEG if random.random() < SHALLOW_PITCH_P else PITCH_DEG))
        distance = altitude / math.sin(math.radians(pitch))  # camera -> ground along the view
        deer_px = DEER_LENGTH_M * focal / (distance * D80["pixel_pitch_mm"])  # pinhole camera model
        if DEER_PX[0] <= deer_px <= DEER_PX[1]:
            break

    # Aim near a random deer (or the cluster centre if there is none). The offset scales with the ground
    # footprint (narrow at 30x zoom, wide at 1x), so the deer lands anywhere in the image but rarely outside.
    footprint_m = distance * D80["sensor_height_mm"] / focal  # ground covered by the image height
    # No deer: aim at a prop when there is one, so the deer-free frames show things that are NOT deer
    # (cooler, hat, mat...) instead of plain ground.
    if deer:
        tx, ty = random.choice(deer)["position_m"][:2]
    else:
        tx, ty = random.choice(prop_positions) if prop_positions else (0.0, 0.0)
    target = Gf.Vec3d(tx + random.uniform(-0.35, 0.35) * footprint_m,
                      ty + random.uniform(-0.35, 0.35) * footprint_m, 0)
    heading = random.uniform(0, 360)  # from East, counter-clockwise (same as Keen-Kestrel yaw_deg)
    forward = Gf.Vec3d(math.cos(math.radians(heading)), math.sin(math.radians(heading)), 0)
    ground_dist = altitude / math.tan(math.radians(pitch))
    eye = target - forward * ground_dist + Gf.Vec3d(0, 0, altitude)

    camera.GetFocalLengthAttr().Set(focal)
    # "up" = drone heading: keeps the horizon level and also works when looking straight down.
    camera_to_world = look_at_matrix(eye, target, forward)
    set_transform(camera.GetPrim(), camera_to_world)

    info = camera_metadata(focal, camera_to_world, altitude, pitch, heading, distance, target)
    info["zoom_ratio"] = r(zoom, 3)
    info["optical_zoom"] = r(optical_zoom, 3)
    info["digital_zoom"] = r(zoom / optical_zoom, 3)
    info["optical_focal_length_mm"] = r(D80["focal_min_mm"] * optical_zoom)
    info["drone_view"] = drone_view
    info["horizon_view"] = horizon_view
    info["sky_in_view"] = pitch < info["vfov_deg"] / 2  # the top edge of the image is above the horizon
    return info


def randomize_drone(camera_info):
    """Put the Hexa around the camera. The gimbal holds the camera still; the body has its own yaw
    (gimbal yaw = camera heading - body heading) and tilt (flying = leaning into the motion)."""
    drone_view = camera_info["drone_view"]
    if drone_view:
        gimbal_yaw = random.uniform(-DRONE_VIEW_GIMBAL_YAW_DEG, DRONE_VIEW_GIMBAL_YAW_DEG)
    else:
        gimbal_yaw = 0.0 if random.random() < GIMBAL_YAW_CENTERED_P else random.uniform(-180, 180)
    body_yaw = camera_info["heading_deg"] - gimbal_yaw
    if drone_view:
        tilt = random.uniform(*DRONE_VIEW_TILT_DEG)
    else:
        tilt = random.uniform(*(TILT_HOVER_DEG if random.random() < 0.5 else TILT_FLYING_DEG))
    # Direction the drone leans to (= flies to), from East. Mostly forward: the nose dips, and so do the
    # front legs, into the view of a camera looking ahead (what made Gazebo detect the legs as deer).
    if drone_view or random.random() < FLY_FORWARD_P:
        tilt_direction = body_yaw + random.uniform(-30, 30)
    else:
        tilt_direction = random.uniform(0, 360)
    # Lean = rotation about the horizontal axis perpendicular to the tilt direction.
    lean_axis = (-math.sin(math.radians(tilt_direction)), math.cos(math.radians(tilt_direction)), 0)
    rotation = rotation_matrix((0, 0, 1), body_yaw) * rotation_matrix(lean_axis, tilt)
    # Body origin = camera position minus the camera offset (expressed in the tilted body frame).
    camera_position = Gf.Vec3d(*camera_info["position_m"])
    body_position = camera_position - rotation.TransformDir(CAMERA_OFFSET)
    set_transform(hexa, rotation * Gf.Matrix4d().SetTranslate(body_position))
    return {"gimbal_yaw_deg": r(gimbal_yaw, 2), "body_yaw_deg": r(body_yaw % 360, 2), "tilt_deg": r(tilt, 2),
            "tilt_direction_deg": r(tilt_direction, 2), "body_position_m": r(list(body_position), 3)}


def camera_metadata(focal, camera_to_world, altitude, pitch, heading, distance, target):
    """Everything a machine vision pipeline needs about the camera for this frame."""
    # Intrinsics (pinhole, no distortion): focal length in pixels = focal_mm / pixel_pitch_mm.
    f_px = focal / D80["pixel_pitch_mm"]
    K = [[f_px, 0, W / 2], [0, f_px, H / 2], [0, 0, 1]]
    hfov = 2 * math.degrees(math.atan(D80["sensor_width_mm"] / (2 * focal)))
    vfov = 2 * math.degrees(math.atan(D80["sensor_height_mm"] / (2 * focal)))

    # Extrinsics in the OpenCV convention (x right, y down, z forward), world -> camera.
    # Gf matrices are row-vector style, so transpose to get the usual column-vector rotation.
    M = np.array(camera_to_world)
    R_cam_to_world_usd = M[:3, :3].T            # USD camera: x right, y up, looks along -z
    R_cam_to_world_cv = R_cam_to_world_usd @ np.diag([1, -1, -1])
    position = M[3, :3]
    R_world_to_cam = R_cam_to_world_cv.T
    t_world_to_cam = -R_world_to_cam @ position

    return {
        "model": D80["model"],
        "width_px": W,
        "height_px": H,
        "pixel_pitch_mm": D80["pixel_pitch_mm"],
        "sensor_size_mm": [D80["sensor_width_mm"], D80["sensor_height_mm"]],
        "focal_length_mm": r(focal),
        "zoom_ratio": r(focal / D80["focal_min_mm"], 3),  # 1x (4.7 mm) to 10x (47 mm)
        "hfov_deg": r(hfov, 3),
        "vfov_deg": r(vfov, 3),
        "K": r(K, 3),
        "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],      # ideal pinhole (k1 k2 p1 p2 k3)
        "position_m": r(position, 3),                  # world frame: x East, y North, z up
        "altitude_agl_m": r(altitude, 3),
        "gimbal_pitch_deg": r(-pitch, 3),              # D-80 convention: negative = looking down
        "heading_deg": r(heading, 3),                  # from East, counter-clockwise
        "roll_deg": 0.0,
        "R_world_to_cam": r(R_world_to_cam, 6),        # OpenCV: x_cam = R @ x_world + t
        "t_world_to_cam": r(t_world_to_cam, 4),
        "aim_point_m": r(list(target), 3),
        "slant_range_m": r(distance, 3),               # camera -> aim point
        "gsd_at_aim_m_per_px": r(distance * D80["pixel_pitch_mm"] / focal, 5),
    }


def visible_ground_box(camera_info, max_half_m=SCATTER_MAX_HALF_M):
    """Where the 4 image corners hit the ground (z = 0): a box around everything the camera sees,
    at most max_half_m around the aim point."""
    K = np.array(camera_info["K"])
    R_cam_to_world = np.array(camera_info["R_world_to_cam"]).T
    position = np.array(camera_info["position_m"])
    hits = []
    for u, v in [(0, 0), (W, 0), (0, H), (W, H)]:
        direction = R_cam_to_world @ np.linalg.inv(K) @ np.array([u, v, 1.0])  # ray of that pixel
        if direction[2] > -1e-3:  # corner above the horizon: never hits the ground, go far along it
            horizontal = direction[:2] / (np.linalg.norm(direction[:2]) + 1e-9)
            hits.append(np.append(position[:2] + horizontal * 1e4, 0.0))
        else:
            hits.append(position + direction * (-position[2] / direction[2]))  # intersect z = 0
    hits = np.array(hits)[:, :2]
    aim = np.array(camera_info["aim_point_m"][:2])
    lo = np.maximum(hits.min(axis=0), aim - max_half_m)
    hi = np.minimum(hits.max(axis=0), aim + max_half_m)
    return lo, hi


def randomize_scatter(deer, camera_info):
    """Scatter grass, bushes, branches and rocks over the visible ground, but not inside a deer."""
    lo, hi = visible_ground_box(camera_info)
    area = float(np.prod(hi - lo))
    info = {"area_m2": r(area, 1), "density_per_m2": {}, "instances": {}}

    with Sdf.ChangeBlock():  # batch thousands of small USD edits into one update (much faster)
        for category, (_, density_range, scale_range, margin, _) in SCATTER.items():
            density = random.uniform(*density_range)
            xy = np.random.uniform(lo, hi, size=(np.random.poisson(density * area), 2))

            # Keep-out: remove points inside each deer's footprint (1.52 m x 0.53 m) + a margin.
            # (Same test as inside_deer(), vectorized: thousands of points.)
            keep = np.ones(len(xy), bool)
            for d in deer:
                dx, dy = xy[:, 0] - d["position_m"][0], xy[:, 1] - d["position_m"][1]
                yaw = math.radians(d["yaw_deg"])
                along = dx * math.cos(yaw) + dy * math.sin(yaw)    # in the deer's own frame
                across = -dx * math.sin(yaw) + dy * math.cos(yaw)
                keep &= ~((np.abs(along) < 0.76 + margin) & (np.abs(across) < 0.27 + margin))
            xy = xy[keep]

            pool = random.sample(scatter_pool[category], len(scatter_pool[category]))  # random variants
            xy = xy[:len(pool)]  # more points than copies: the pool size caps it (huge views only)
            for path, (x, y) in zip(pool, xy):
                copy = stage.GetPrimAtPath(path)
                scale = random.uniform(*scale_range)
                matrix = Gf.Matrix4d().SetScale(scale) * pose_matrix(x, y, 0, yaw_deg=random.uniform(0, 360))
                set_transform(copy, matrix)
                UsdGeom.Imageable(copy).MakeVisible()
            for path in pool[len(xy):]:
                UsdGeom.Imageable(stage.GetPrimAtPath(path)).MakeInvisible()

            info["density_per_m2"][category] = r(len(xy) / area, 4)
            info["instances"][category] = len(xy)
    return info


def randomize_trees(deer, camera_info):
    """Shelterbelts (rows) and isolated trees over the visible ground, never on a deer or at the drone.
    Returns {model name: count}."""
    placed = {name: 0 for name in TREES}
    free = {name: random.sample(pool, len(pool)) for name, pool in tree_pool.items()}
    with Sdf.ChangeBlock():
        for pool in tree_pool.values():
            for path, _ in pool:
                UsdGeom.Imageable(stage.GetPrimAtPath(path)).MakeInvisible()
        if random.random() >= TREE_P:
            return placed

        # Same visible area as the clutter, but wider: trees far away are what the horizon shows.
        lo, hi = visible_ground_box(camera_info, TREE_MAX_HALF_M)
        camera_xy = camera_info["position_m"][:2]
        spots = []  # (x, y, model)
        for _ in range(random.randint(*TREE_ROWS)):  # a row: mostly one species, trees 3.5-6 m apart
            model = random.choice(list(TREES))
            x, y = np.random.uniform(lo, hi)
            angle = random.uniform(0, math.pi)
            spacing = random.uniform(3.5, 6.0)
            for k in range(int(random.uniform(20, 150) / spacing)):
                jitter = random.uniform(-0.6, 0.6)
                spots.append((x + k * spacing * math.cos(angle) - jitter * math.sin(angle),
                              y + k * spacing * math.sin(angle) + jitter * math.cos(angle),
                              model if random.random() < 0.85 else random.choice(list(TREES))))
        for _ in range(random.randint(*TREE_SINGLES)):
            x, y = np.random.uniform(lo, hi)
            spots.append((x, y, random.choice(list(TREES))))

        for x, y, model in spots:
            if not free[model]:
                continue
            path, half_width = free[model][-1]
            scale = random.uniform(*TREES[model][1])
            crown = half_width * scale  # crown radius on the ground
            if (inside_deer(x, y, deer, crown + 1.0)
                    or math.dist((x, y), camera_xy) < crown + TREE_CAMERA_CLEARANCE_M):
                continue
            free[model].pop()
            matrix = Gf.Matrix4d().SetScale(scale) * pose_matrix(x, y, 0, yaw_deg=random.uniform(0, 360))
            set_transform(stage.GetPrimAtPath(path), matrix)
            UsdGeom.Imageable(stage.GetPrimAtPath(path)).MakeVisible()
            placed[model] += 1
    return placed


def randomize_turbines(deer, camera_info):
    """0-3 wind turbines somewhere in the view: at the ground point under a random pixel (from right below
    the drone to the horizon), or along a pixel above the horizon (far away, towering into the sky).
    Returns [one dict per turbine]."""
    turbines = []
    chance = TURBINE_HORIZON_P if camera_info["horizon_view"] else TURBINE_P
    count = random.randint(1, TURBINE_MAX) if random.random() < chance else 0
    K_inv = np.linalg.inv(np.array(camera_info["K"]))
    R_cam_to_world = np.array(camera_info["R_world_to_cam"]).T
    position = np.array(camera_info["position_m"])
    grey = random.uniform(0.78, 0.95)  # white paint, a bit of dirt / exposure difference
    turbine_shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(grey, grey, grey))
    for _ in range(30):
        if len(turbines) >= count:
            break
        hub, rotor_r = random.uniform(*TURBINE_HUB_M), random.uniform(*TURBINE_ROTOR_D_M) / 2
        rotor_r = min(rotor_r, hub - 15)  # blades never reach the ground
        direction = R_cam_to_world @ K_inv @ np.array([random.uniform(0, W), random.uniform(0, H), 1.0])
        if direction[2] < -1e-3:  # this pixel sees the ground: the tower base goes there
            base = position + direction * (-position[2] / direction[2])
        else:  # above the horizon: same direction, far away
            horizontal = direction[:2] / (np.linalg.norm(direction[:2]) + 1e-9)
            base = np.append(position[:2] + horizontal * random.uniform(300, TURBINE_MAX_DIST_M), 0.0)
        x, y = base[:2]
        distance = math.dist((x, y), position[:2])
        if (distance > TURBINE_MAX_DIST_M or distance < rotor_r + 15  # the drone flies clear of the rotor
                or inside_deer(x, y, deer, TURBINE_DEER_CLEARANCE_M)
                or any(math.dist((x, y), t["position_m"][:2]) < TURBINE_SPACING_M for t in turbines)):
            continue
        slot = turbine_pool[len(turbines)]
        yaw, rotor_angle = random.uniform(0, 360), random.uniform(0, 120)
        set_transform(stage.GetPrimAtPath(slot["root"]), pose_matrix(x, y, 0, yaw_deg=yaw))
        set_transform(stage.GetPrimAtPath(slot["tower"]), Gf.Matrix4d().SetScale(hub))
        set_transform(stage.GetPrimAtPath(slot["head"]),
                      Gf.Matrix4d().SetScale(rotor_r) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(0, 0, hub)))
        set_transform(stage.GetPrimAtPath(slot["rotor"]), rotation_matrix((1, 0, 0), rotor_angle))
        UsdGeom.Imageable(stage.GetPrimAtPath(slot["root"])).MakeVisible()
        turbines.append({"position_m": r([x, y, 0.0], 2), "hub_m": r(hub, 1), "rotor_d_m": r(2 * rotor_r, 1),
                         "yaw_deg": r(yaw, 1), "rotor_angle_deg": r(rotor_angle, 1), "distance_m": r(distance, 1)})
    for slot in turbine_pool[len(turbines):]:
        UsdGeom.Imageable(stage.GetPrimAtPath(slot["root"])).MakeInvisible()
    return turbines


def randomize_people(deer):
    """0-3 standing / walking people near the cluster, never on a deer. Returns [one dict per person]."""
    people, spots = [], []
    count = random.randint(1, PEOPLE_MAX) if people_pool and random.random() < PEOPLE_P else 0
    pool = random.sample(people_pool, len(people_pool))
    for person in pool:
        UsdGeom.Imageable(stage.GetPrimAtPath(person["path"])).MakeInvisible()
    for person in pool[:count]:
        for _ in range(20):
            r_, a = random.uniform(*PEOPLE_RADIUS_M), random.uniform(0, 2 * math.pi)
            x, y = r_ * math.cos(a), r_ * math.sin(a)
            if not inside_deer(x, y, deer, 0.8) and all(math.dist((x, y), q) > 1.5 for q in spots):
                break
        else:
            continue
        spots.append((x, y))
        height = random.uniform(1.6, 1.9)
        scale = height / person["height"]  # also converts centimetres to metres
        yaw = random.uniform(0, 360)
        set_transform(stage.GetPrimAtPath(person["path"]), Gf.Matrix4d().SetScale(scale) * pose_matrix(x, y, 0, yaw))
        UsdGeom.Imageable(stage.GetPrimAtPath(person["path"])).MakeVisible()
        people.append({"model": person["model"], "position_m": r([x, y, 0.0], 2), "height_m": r(height, 2),
                       "yaw_deg": r(yaw, 1), "arm_spread_deg": person["arm_spread_deg"]})
    return people


def line_clear_of_deer(x0, y0, angle, length, deer, margin):
    """True if the straight line from (x0, y0) along `angle` for `length` m stays `margin` m from every deer."""
    for k in range(int(length) + 1):
        if inside_deer(x0 + k * math.cos(angle), y0 + k * math.sin(angle), deer, margin):
            return False
    return True


def randomize_structures(deer, camera_info):
    """A line of utility poles and / or a fence somewhere in the view. Returns {"poles": n, "fence_posts": n}."""
    info = {"poles": 0, "fence_posts": 0}
    hide = list(pole_pool) + fence_posts + fence_wires
    for path in hide:
        UsdGeom.Imageable(stage.GetPrimAtPath(path)).MakeInvisible()
    lo, hi = visible_ground_box(camera_info, TREE_MAX_HALF_M)
    camera_xy = camera_info["position_m"][:2]

    if random.random() < POLES_P:  # poles 40-60 m apart along a straight line (a road / power line)
        x0, y0 = np.random.uniform(lo, hi)
        angle, spacing = random.uniform(0, math.pi), random.uniform(40, 60)
        start = -random.randint(0, len(pole_pool) - 1)  # the line passes through (x0, y0)
        for k, path in zip(range(start, start + len(pole_pool)), pole_pool):
            x, y = x0 + k * spacing * math.cos(angle), y0 + k * spacing * math.sin(angle)
            if inside_deer(x, y, deer, 3.0) or math.dist((x, y), camera_xy) < 12:
                continue
            height = random.uniform(10, 12)
            set_transform(stage.GetPrimAtPath(path), Gf.Matrix4d().SetScale(height)
                          * pose_matrix(x, y, 0, math.degrees(angle) + random.uniform(-5, 5)))  # cross-arm across the line
            UsdGeom.Imageable(stage.GetPrimAtPath(path)).MakeVisible()
            info["poles"] += 1

    if random.random() < FENCE_P:  # a straight fence near the cluster, never through a deer
        spacing = random.uniform(3, 5)
        n = random.randint(10, FENCE_POSTS_MAX)
        for _ in range(20):
            x0, y0 = random.uniform(-60, 60), random.uniform(-60, 60)
            angle = random.uniform(0, math.pi)
            if line_clear_of_deer(x0, y0, angle, (n - 1) * spacing, deer, 1.5):
                break
        else:
            return info
        for k in range(n):
            x, y = x0 + k * spacing * math.cos(angle), y0 + k * spacing * math.sin(angle)
            set_transform(stage.GetPrimAtPath(fence_posts[k]),
                          pose_matrix(x + random.uniform(-0.1, 0.1), y + random.uniform(-0.1, 0.1), 0, random.uniform(0, 90)))
            UsdGeom.Imageable(stage.GetPrimAtPath(fence_posts[k])).MakeVisible()
        length = (n - 1) * spacing
        for i, path in enumerate(fence_wires):  # cube = 2 units wide: half sizes
            matrix = (Gf.Matrix4d().SetScale(Gf.Vec3d(length / 2, 0.006, 0.006))
                      * Gf.Matrix4d().SetTranslate(Gf.Vec3d(length / 2, 0, 0.4 + 0.35 * i))
                      * pose_matrix(x0, y0, 0, math.degrees(angle)))
            set_transform(stage.GetPrimAtPath(path), matrix)
            UsdGeom.Imageable(stage.GetPrimAtPath(path)).MakeVisible()
        info["fence_posts"] = n
    return info


# ----------------------------------------------------------------------------------------------
# Read the annotators and write one frame
# ----------------------------------------------------------------------------------------------
def label_deer(depth_with_clutter, deer, camera_info):
    """Labels from the 2nd render pass, where ONLY the deer are visible (no ground, no clutter).

    Why not Replicator's label annotators (boxes / segmentation)? In this Isaac Sim version, instanced
    geometry (our grass, bushes, rocks) corrupts the per-object ID buffer they are all built on: with
    clutter in the scene the deer lose their labels, even after the clutter is hidden. Depth is not
    affected, so we label with depth only:
      1. every pixel that has a depth in pass 2 is a deer pixel (nothing else is left);
      2. which deer? back-project the pixel to 3D and check which deer footprint contains it;
      3. visible? only if pass 1 (with clutter) saw the same depth there: otherwise a grass clump,
         bush or rock was in front of the deer at that pixel.
    Returns ({deer prim: box info}, class mask).
    """
    depth = annotators["distance_to_image_plane"].get_data()
    v, u = np.nonzero(np.isfinite(depth) & (depth > 0) & (depth < 1e6))  # pixels that hit a deer
    z = depth[v, u]

    # Back-project to 3D (OpenCV camera: x right, y down, z forward = depth), then to the world.
    K = np.array(camera_info["K"])
    x_cam = (u + 0.5 - K[0, 2]) * z / K[0, 0]
    y_cam = (v + 0.5 - K[1, 2]) * z / K[1, 1]
    R_cam_to_world = np.array(camera_info["R_world_to_cam"]).T
    world = (R_cam_to_world @ np.stack([x_cam, y_cam, z])).T + np.array(camera_info["position_m"])

    not_hidden = np.abs(depth_with_clutter[v, u] - z) < 0.02  # same surface in both passes (2 cm)

    boxes = {}
    mask = np.zeros(depth.shape[:2], dtype=np.uint8)  # 0 = background, class_id + 1 = deer
    for d in deer:
        dx, dy = world[:, 0] - d["position_m"][0], world[:, 1] - d["position_m"][1]
        yaw = math.radians(d["yaw_deg"])
        along = dx * math.cos(yaw) + dy * math.sin(yaw)    # in the deer's own frame
        across = -dx * math.sin(yaw) + dy * math.cos(yaw)
        # Deer body 1.52 x 0.53 m; with antlers / a turned head some models reach ~1 m from their centre.
        # Deer are >= 2.5 m apart, so this margin never takes pixels of a neighbour.
        mine = (np.abs(along) < 1.2) & (np.abs(across) < 0.7)
        visible = mine & not_hidden
        if visible.sum() < 8:  # fully hidden or outside the image (or a few stray pixels): no label
            continue
        us, vs = u[visible], v[visible]
        x0, y0, x1, y1 = int(us.min()), int(vs.min()), int(us.max()) + 1, int(vs.max()) + 1
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        mask[vs, us] = d["class_id"] + 1
        boxes[d["prim"]] = {
            "class_id": d["class_id"],
            "bbox_xyxy_px": [x0, y0, x1, y1],
            "visible_px": int(visible.sum()),
            "occlusion_ratio": r(1 - visible.sum() / mine.sum(), 3),  # share hidden by vegetation/rocks
        }
    return boxes, mask


def save_frame(index, split, image, mask, boxes, meta, jpeg_quality):
    name = f"{index:06d}"
    paths = {
        "image": f"images/{split}/{name}.jpg",
        "label": f"labels/{split}/{name}.txt",
        "mask": f"masks/{split}/{name}.png",
        "meta": f"meta/{split}/{name}.json",
    }
    for rel in paths.values():
        os.makedirs(os.path.dirname(os.path.join(args.output, rel)), exist_ok=True)

    image.save(os.path.join(args.output, paths["image"]), quality=jpeg_quality)
    Image.fromarray(mask).save(os.path.join(args.output, paths["mask"]))
    with open(os.path.join(args.output, paths["label"]), "w") as f:
        for box in boxes.values():
            x0, y0, x1, y1 = box["bbox_xyxy_px"]
            f.write(f"{box['class_id']} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} "
                    f"{(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}\n")
    with open(os.path.join(args.output, paths["meta"]), "w") as f:
        json.dump({"frame": index, "split": split, **paths, **meta}, f, indent=2)

    if index - args.start_index < args.previews:
        os.makedirs(os.path.join(args.output, "previews"), exist_ok=True)
        draw = ImageDraw.Draw(image)
        for box in boxes.values():
            draw.rectangle(box["bbox_xyxy_px"], outline=(255, 0, 0), width=3)
        image.save(os.path.join(args.output, "previews", name + ".jpg"), quality=85)


# ----------------------------------------------------------------------------------------------
# Generate
# ----------------------------------------------------------------------------------------------
# Warm-up: the first time a material or sky is used, Isaac Sim compiles its shader and streams its
# textures in the background. A frame captured during that time is half-loaded (we saw a patch of
# the wrong ground texture). So render every material and sky once before capturing anything.
print("Warm-up: loading ground materials, skies, scatter models, props and the drone...")
warmup_deer = randomize_deer()
_, warmup_props = randomize_props(warmup_deer)
warmup_camera = randomize_camera(warmup_deer, warmup_props)
randomize_drone(warmup_camera)
randomize_scatter(warmup_deer, warmup_camera)
randomize_turbines(warmup_deer, warmup_camera)
# One copy of each tree model at the aim point, so their textures load before the first real frame.
aim = warmup_camera["aim_point_m"]
for k, pool in enumerate(tree_pool.values()):
    for variant in range(3):  # each variant of the model
        path = pool[variant % len(pool)][0]
        set_transform(stage.GetPrimAtPath(path), pose_matrix(aim[0] + 4 * k, aim[1] + 4 * variant, 0))
        UsdGeom.Imageable(stage.GetPrimAtPath(path)).MakeVisible()
# Every person once, in a row at the aim point: textures load and the skinning (pose) is computed.
for k, person in enumerate(people_pool):
    set_transform(stage.GetPrimAtPath(person["path"]), pose_matrix(aim[0] - 2 * k, aim[1] - 6, 0))
    UsdGeom.Imageable(stage.GetPrimAtPath(person["path"])).MakeVisible()
rep.orchestrator.step(rt_subframes=16)
rep.orchestrator.step(rt_subframes=4)
for person in people_pool:
    UsdGeom.Imageable(stage.GetPrimAtPath(person["path"])).MakeInvisible()
for _, material, _ in ground_materials:
    UsdShade.MaterialBindingAPI.Apply(ground.GetPrim()).Bind(material)
    rep.orchestrator.step(rt_subframes=16)
for sky_file in SKIES:
    sky.GetTextureFileAttr().Set(sky_file)
    rep.orchestrator.step(rt_subframes=16)

counts = {"train": 0, "val": 0, "boxes": {name: 0 for name in CLASSES.values()}, "empty_frames": 0,
          "deer_models": {name: 0 for name in DEER_MODELS}, "deer_wearing": 0, "deer_mirrored": 0, "site_ground_frames": 0, "digital_zoom_frames": 0,
          "drone_in_view_frames": 0, "tree_frames": 0, "turbine_frames": 0, "horizon_view_frames": 0, "sky_frames": 0,
          "people_frames": 0, "pole_frames": 0, "fence_frames": 0}
# Everything that is NOT a deer: hidden in the label pass.
NOT_DEER = [ground.GetPath(), Sdf.Path("/World/Scatter"), Sdf.Path("/World/Props"), hexa.GetPath(),
            Sdf.Path("/World/Trees"), Sdf.Path("/World/Turbines"), Sdf.Path("/World/People"),
            Sdf.Path("/World/Structures")]
for index in range(args.start_index, args.start_index + args.frames):
    split = "val" if random.random() < args.val_fraction else "train"
    ground_info = randomize_ground()
    light_info = randomize_lights()
    deer = randomize_deer()
    props_info, prop_positions = randomize_props(deer)
    camera_info = randomize_camera(deer, prop_positions)
    drone_info = randomize_drone(camera_info)
    scatter_info = randomize_scatter(deer, camera_info)  # needs the camera: covers what it sees
    trees_info = randomize_trees(deer, camera_info)
    turbines_info = randomize_turbines(deer, camera_info)
    people_info = randomize_people(deer)
    structures_info = randomize_structures(deer, camera_info)

    # Pass 1, everything visible: the image we save. rt_subframes > 1 lets textures stream in and
    # lighting settle before we capture.
    rep.orchestrator.step(rt_subframes=8)
    image = Image.fromarray(annotators["rgb"].get_data()[:, :, :3])
    depth_with_clutter = annotators["distance_to_image_plane"].get_data().copy()
    drone_info["visible_px"] = int((depth_with_clutter < DRONE_MAX_DEPTH_M).sum())  # landing gear etc.

    # Pass 2, only the deer (and what they wear) visible: labels from depth (see label_deer).
    for path in NOT_DEER:
        UsdGeom.Imageable(stage.GetPrimAtPath(path)).MakeInvisible()
    rep.orchestrator.step(rt_subframes=1)
    boxes, mask = label_deer(depth_with_clutter, deer, camera_info)
    for path in NOT_DEER:
        UsdGeom.Imageable(stage.GetPrimAtPath(path)).MakeVisible()

    image, sensor_info = apply_sensor_effects(image, camera_info["digital_zoom"])

    # Attach the 2D result to each deer (None if outside the image or fully hidden).
    for d in deer:
        box = boxes.get(d["prim"])
        d["in_image"] = box is not None
        d["bbox_xyxy_px"] = box["bbox_xyxy_px"] if box else None
        d["occlusion_ratio"] = box["occlusion_ratio"] if box else None
        d["visible_px"] = box["visible_px"] if box else 0
        d["distance_m"] = r(math.dist(d["position_m"], camera_info["position_m"]), 3)

    meta = {"seed": args.seed, "camera": camera_info, "drone": drone_info, "sensor": sensor_info,
            "lighting": light_info, "ground": ground_info, "scatter": scatter_info, "props": props_info,
            "trees": trees_info, "turbines": turbines_info, "people": people_info, "structures": structures_info,
            "deer": deer}
    save_frame(index, split, image, mask, boxes, meta, sensor_info["jpeg_quality"])

    counts[split] += 1
    counts["empty_frames"] += len(boxes) == 0
    counts["digital_zoom_frames"] += camera_info["digital_zoom"] > 1.01
    counts["site_ground_frames"] += ground_info["competition_site"]
    counts["drone_in_view_frames"] += drone_info["visible_px"] > 0
    counts["horizon_view_frames"] += camera_info["horizon_view"]
    counts["sky_frames"] += camera_info["sky_in_view"]
    counts["tree_frames"] += sum(trees_info.values()) > 0
    counts["turbine_frames"] += len(turbines_info) > 0
    counts["people_frames"] += len(people_info) > 0
    counts["pole_frames"] += structures_info["poles"] > 0
    counts["fence_frames"] += structures_info["fence_posts"] > 0
    for box in boxes.values():
        counts["boxes"][CLASSES[box["class_id"]]] += 1
    for d in deer:
        counts["deer_models"][d["model"]] += 1
        counts["deer_wearing"] += bool(d["wearing"])
        counts["deer_mirrored"] += d["mirrored"]
    done = index - args.start_index + 1
    print(f"[{done}/{args.frames}] frame {index:06d} {split} deer={len(deer)} boxes={len(boxes)} "
          f"zoom={camera_info['zoom_ratio']:.1f}x (digital {camera_info['digital_zoom']:.1f}x) "
          f"alt={camera_info['altitude_agl_m']:.0f}m pitch={camera_info['gimbal_pitch_deg']:.0f}deg "
          f"tilt={drone_info['tilt_deg']:.0f}deg drone_px={drone_info['visible_px']} gsd={camera_info['gsd_at_aim_m_per_px'] * 100:.1f}cm/px",
          flush=True)

# Summary of how the dataset was made + YOLO dataset file.
info = {
    "frames": args.frames, "seed": args.seed, "counts": counts,
    "classes": CLASSES,
    "mask_values": {0: "background", **{cid + 1: name for cid, name in CLASSES.items()}},
    "camera": D80,
    "ranges": {"altitude_m": ALTITUDE_M, "pitch_below_horizon_deg": PITCH_DEG,
               "shallow_pitch_below_horizon_deg": SHALLOW_PITCH_DEG, "shallow_pitch_share": SHALLOW_PITCH_P,
               "zoom": [1, ZOOM_MAX], "deer_length_px": DEER_PX,
               "deer_per_frame": [0, MAX_DEER], "no_deer_share": NO_DEER_P, "cluster_radius_m": CLUSTER_RADIUS_M,
               "min_spacing_m": MIN_SPACING_M, "drone_tilt_hover_deg": TILT_HOVER_DEG,
               "drone_tilt_flying_deg": TILT_FLYING_DEG, "gimbal_yaw_centered_share": GIMBAL_YAW_CENTERED_P,
               "horizon_view_share": HORIZON_VIEW_P, "horizon_altitude_m": HORIZON_ALTITUDE_M,
               "horizon_pitch_deg": HORIZON_PITCH_DEG, "horizon_zoom": HORIZON_ZOOM},
    "deer_models": {n: {"file": os.path.basename(v[0]), "probability": round(v[1], 4), "wears_accessories": v[2], "pool_copies": v[3]}
                    for n, v in DEER_MODELS.items()},
    "worn": {n: {"probability": v[0], "files": v[1], "anchor": v[2]} for n, v in WORN.items()},
    "ground_props": {n: {"file": v[0], "max_per_frame": v[2]} for n, v in GROUND_PROPS.items()},
    "ground_prop_probability": GROUND_PROP_P,
    "mirror_probability": MIRROR_P,
    "deer_colour": {"decoy_tint_probability": DECOY_TINT_P, "decoy_tint_rgb": DECOY_TINT_RGB, "brightness": DEER_BRIGHTNESS,
                    "dull_probability": DEER_DULL_P, "dull_rgb": DEER_DULL_RGB},
    "ground_colour": {"brightness": GROUND_BRIGHTNESS, "greener": GROUND_GREENER, "drier": GROUND_DRIER}, "site_ground_probability": SITE_GROUND_P,
    "sensor": SENSOR,
    "grounds": ground_names,
    "scatter": {c: {"model": v[0], "density_per_m2": v[1], "scale": v[2], "keep_out_m": v[3]}
                for c, v in SCATTER.items()},
    "trees": {n: {"model": v[0], "scale": v[1]} for n, v in TREES.items()}, "tree_probability": TREE_P,
    "turbines": {"probability": TURBINE_P, "max": TURBINE_MAX, "hub_m": TURBINE_HUB_M,
                 "rotor_d_m": TURBINE_ROTOR_D_M, "max_distance_m": TURBINE_MAX_DIST_M},
    "people": {"models": PEOPLE, "pose": "arms lowered 6-25 deg", "probability": PEOPLE_P, "max": PEOPLE_MAX},
    "structures": {"poles_probability": POLES_P, "fence_probability": FENCE_P},
    "skies": [os.path.basename(s) for s in SKIES],
    "weather": {name: {"probability": w[0], "sky_intensity": w[2]}
                for name, w in WEATHER.items()},
    "conventions": {
        "world": "meters, x East, y North, z up, ground at z=0",
        "angles": "heading/yaw from East, counter-clockwise; gimbal pitch negative = looking down",
        "extrinsics": "OpenCV (x right, y down, z forward): x_cam = R_world_to_cam @ x_world + t_world_to_cam",
    },
}
if args.part:  # parallel worker: generate_parallel.py merges the parts and writes data.yaml at the end
    os.makedirs(os.path.join(args.output, "parts"), exist_ok=True)
    with open(os.path.join(args.output, "parts", f"info_{args.start_index:06d}.json"), "w") as f:
        json.dump(info, f, indent=2)
else:
    with open(os.path.join(args.output, "dataset_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    # Written LAST: train.py waits for this file, so it only appears when the dataset is complete.
    with open(os.path.join(args.output, "data.yaml"), "w") as f:
        # No "path:" line: Ultralytics then uses the folder holding data.yaml, so the dataset works wherever it is
        # copied (an absolute path breaks on another machine; a relative one is read from the current directory).
        f.write("train: images/train\nval: images/val\nnames:\n")
        for cid, name in CLASSES.items():
            f.write(f"  {cid}: {name}\n")
print("Counts:", counts)

rep.orchestrator.wait_until_complete()

# With --gui, keep the window open on the last generated scene so you can inspect it
# (Stage panel, Property panel, look through /World/D80_Zoom). Close the window to quit.
if args.gui and not IN_SESSION:
    print("Done. Inspect the scene in the Isaac Sim window; close it to quit.")
    while app.is_running():
        app.update()
if IN_SESSION:  # leave Isaac Sim running for the next job, but clean up what we created
    for annotator in annotators.values():
        annotator.detach()
    render_product.destroy()
else:
    app.close()
