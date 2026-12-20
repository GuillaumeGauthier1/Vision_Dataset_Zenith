"""Step 1b: convert the other Keen-Kestrel models to USD: competition props, ear tags, extra deer, the Hexa.

    $ISAAC_PY scripts/setup/convert_props.py
    python3 scripts/tools/isaac_run.py scripts/setup/convert_props.py      # same, inside a running isaac_session.py

Why these models (2027-AEAC-CONOPS v1.1, Task 1 §5.2.3 and Task 2 §5.2.4):
  - deer may wear "human artifacts" (hat, cap, sunglasses, bandana), have an ear tag, coloured leg bands or
    a velcro patch: they are still deer, the detector must not lose them;
  - other objects lie on the ground (cooler, mat, box, eggs, dung, droppings): NOT deer, they teach the
    model what to ignore;
  - "exact model may vary": two extra low-poly deer (Quaternius, CC0) so the model doesn't only learn
    one decoy;
  - the Hexa (zenith_hexa): its landing gear is in the D-80's view when the gimbal looks near the horizon,
    and was detected as deer in Gazebo. The generator renders it around the camera.

Keen-Kestrel describes each model in a Gazebo model.sdf: a list of <visual>s, each a mesh (OBJ, STL or
GLB) or a primitive (box, cylinder, sphere) with a pose and a colour. We rebuild exactly that in USD:
  - OBJ / STL meshes: read here with plain Python -> UsdGeom.Mesh (we keep the UVs of OBJs: the mat has a
    texture);
  - GLB meshes (ear tags, Quaternius deer): Isaac Sim's asset converter, like convert_assets.py;
  - colours: UsdPreviewSurface (diffuse, roughness, metalness, emissive from the SDF <material>).
Output: assets/props/<name>.usd, plus assets/props/props.json (what was converted, sizes, Hexa camera offset).
"""

import asyncio
import json
import math
import os
import struct
import xml.etree.ElementTree as ET

if "app" not in globals():  # see isaac_session.py
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    IN_SESSION = False
else:
    IN_SESSION = True

import omni.kit.asset_converter as converter
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

HERE = os.path.dirname(os.path.abspath(__file__))
# Keen-Kestrel repo (Gazebo sim with the AEAC models). Set KEEN_KESTREL if it is elsewhere.
KK_WORLDS = os.path.join(os.path.expanduser(os.environ.get("KEEN_KESTREL", "~/Documents/zenith/Keen-Kestrel")), "worlds")
KK_MODELS = os.path.join(KK_WORLDS, "aeac-2027", "models")
OUT_DIR = os.path.join(HERE, "..", "..", "assets", "props")
GLB_DIR = os.path.join(OUT_DIR, "glb")  # intermediate USDs made by the asset converter

# output name -> model.sdf (relative to KK_MODELS)
SDF_PROPS = {
    # worn by a deer (placed on the anchors of ancrages_cerf.json)
    "chapeau_cowboy": "aeac_chapeau_cowboy/model.sdf",
    "casquette": "aeac_casquette/model.sdf",
    "lunettes_soleil": "aeac_lunettes_soleil/model.sdf",
    "bandana": "aeac_bandana/model.sdf",
    "bandes_cible": "aeac_bandes_cible/model.sdf",
    "velcro_gauche": "aeac_velcro/model.sdf",
    "velcro_droit": "aeac_velcro/model_droit.sdf",
    # on the ground
    "glaciere": "aeac_glaciere/model.sdf",
    "tapis": "aeac_tapis/model.sdf",
    "boite": "aeac_boite/model.sdf",
    "bouse": "aeac_bouse/model.sdf",
    "oeuf": "aeac_oeuf/model.sdf",
    "crotte": "aeac_crotte/model.sdf",
}
# Ear tags: 8 of the 32 codes are enough (at most a few cm in the image; the code itself is unreadable
# at detection range).
TAG_CODES = ["3V", "K7", "GR", "I4", "PT", "AL", "5B", "WQ"]
# The Hexa: everything that is fixed to the body. The gimbal links are left out: they move with the
# camera and stay outside its field of view.
HEXA_SDF = "zenith_hexa/model.sdf"
HEXA_SKIP_LINKS = {"gimbal_link", "yaw_link", "roll_link", "pitch_link"}
# Extra deer models (glTF, really Y-up: unlike Keen-Kestrel's own GLBs) and the decoy length they are
# scaled to (Keen-Kestrel worlds/assets/README.md: Flambeau "Boss Buck", 152 cm nose to tail).
EXTRA_DEER = {
    "quaternius_deer": "assets/deer/quaternius_deer/Deer.glb",
    "quaternius_stag": "assets/deer/quaternius_stag/Stag.glb",
}
DECOY_LENGTH_M = 1.52


# ----------------------------------------------------------------------------------------------
# Mesh readers (plain Python)
# ----------------------------------------------------------------------------------------------
def read_obj(path):
    """Returns points, uvs, face_counts, point_indices, uv_indices (uv lists empty if the OBJ has none)."""
    points, uvs, counts, p_idx, t_idx = [], [], [], [], []
    for line in open(path):
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            points.append(tuple(float(x) for x in parts[1:4]))
        elif parts[0] == "vt":
            uvs.append(tuple(float(x) for x in parts[1:3]))
        elif parts[0] == "f":
            counts.append(len(parts) - 1)
            for corner in parts[1:]:  # "v", "v/vt", "v//vn" or "v/vt/vn", 1-based (negative = from the end)
                fields = corner.split("/")
                v = int(fields[0])
                p_idx.append(v - 1 if v > 0 else len(points) + v)
                if len(fields) > 1 and fields[1]:
                    t = int(fields[1])
                    t_idx.append(t - 1 if t > 0 else len(uvs) + t)
    if len(t_idx) != len(p_idx):  # some faces without UVs: drop UVs altogether
        uvs, t_idx = [], []
    return points, uvs, counts, p_idx, t_idx


def read_stl(path):
    """STL = a list of triangles (binary or ASCII). Returns points, face_counts, point_indices."""
    data = open(path, "rb").read()
    if data[:5] == b"solid" and b"facet" in data[:400]:
        points = [tuple(float(x) for x in line.split()[1:4])
                  for line in data.decode(errors="ignore").splitlines() if line.strip().startswith("vertex")]
    else:
        n = struct.unpack("<I", data[80:84])[0]
        points = []
        for i in range(n):  # 50 bytes per triangle: normal (3 floats), 3 vertices (9 floats), 2 spare bytes
            values = struct.unpack("<12f", data[84 + 50 * i: 84 + 50 * i + 48])
            points += [values[3:6], values[6:9], values[9:12]]
    return points, [3] * (len(points) // 3), list(range(len(points)))


# ----------------------------------------------------------------------------------------------
# SDF helpers
# ----------------------------------------------------------------------------------------------
def floats(text, default):
    return [float(x) for x in text.split()] if text is not None and text.strip() else list(default)


def sdf_pose(element):
    """<pose>x y z roll pitch yaw</pose> (radians, or degrees="true") -> Gf.Matrix4d (row-vector style)."""
    pose = element.find("pose") if element is not None else None
    if pose is None:
        return Gf.Matrix4d(1)
    x, y, z, roll, pitch, yaw = floats(pose.text, [0] * 6)
    if pose.get("degrees") == "true":
        roll, pitch, yaw = math.radians(roll), math.radians(pitch), math.radians(yaw)
    # SDF: R = Rz(yaw) Ry(pitch) Rx(roll). Gf multiplies row vectors, so the order is reversed.
    rotation = (Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), math.degrees(roll)))
                * Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 1, 0), math.degrees(pitch)))
                * Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), math.degrees(yaw))))
    return rotation * Gf.Matrix4d().SetTranslate(Gf.Vec3d(x, y, z))


def resolve_uri(uri):
    """model://aeac_x/meshes/y.obj -> path on disk."""
    return os.path.join(KK_MODELS, uri[len("model://"):]) if uri.startswith("model://") else uri


def make_material(stage, path, material_element):
    """UsdPreviewSurface from an SDF <material> (diffuse colour, roughness, metalness, emissive, albedo map)."""
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    diffuse = floats(material_element.findtext("diffuse") if material_element is not None else None, [0.6, 0.6, 0.6])
    metal = material_element.find("pbr/metal") if material_element is not None else None
    roughness = float(metal.findtext("roughness", "0.7")) if metal is not None else 0.7
    metalness = float(metal.findtext("metalness", "0.0")) if metal is not None else 0.0
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*diffuse[:3]))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metalness)
    emissive = material_element.findtext("emissive") if material_element is not None else None
    if emissive:  # Task 2 leg bands are fluorescent orange: Keen-Kestrel makes them slightly emissive
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*floats(emissive, [0, 0, 0])[:3]))
    albedo_map = metal.findtext("albedo_map") if metal is not None else None
    if albedo_map:  # textured (the mat): UV reader -> texture -> diffuseColor
        reader = UsdShade.Shader.Define(stage, path + "/uv")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        texture = UsdShade.Shader.Define(stage, path + "/albedo")
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(resolve_uri(albedo_map))
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        shader.GetInput("diffuseColor").ConnectToSource(texture.ConnectableAPI(), "rgb")
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


async def convert_glb(src, dst):
    ctx = converter.AssetConverterContext()
    ctx.use_meter_as_world_unit = True
    ctx.embed_textures = True
    task = converter.get_instance().create_converter_task(src, dst, None, ctx)
    if not await task.wait_until_finished():
        raise RuntimeError(f"asset converter failed on {src}: {task.get_error_message()}")


def glb_to_usd(src):
    """Convert a GLB once (cached in GLB_DIR) and return its path RELATIVE to OUT_DIR, where every file that
    references it is written. (Absolute paths broke every extra deer when the repo folder was moved.)"""
    os.makedirs(GLB_DIR, exist_ok=True)
    dst = os.path.join(GLB_DIR, os.path.splitext(os.path.basename(src))[0] + ".usd")
    if not os.path.exists(dst):
        asyncio.get_event_loop().run_until_complete(convert_glb(src, dst))
    return "./" + os.path.relpath(dst, OUT_DIR)


def add_geometry(stage, path, geometry, material):
    """One SDF <geometry> -> a USD prim at `path` (an Xform already placed at the visual's pose)."""
    mesh_el, box, cylinder, sphere = (geometry.find(k) for k in ("mesh", "box", "cylinder", "sphere"))
    if mesh_el is not None:
        file = resolve_uri(mesh_el.findtext("uri"))
        scale = floats(mesh_el.findtext("scale"), [1, 1, 1])
        if file.lower().endswith(".glb"):
            # Scale on a parent: the referenced GLB root already has its own transform ops.
            holder = UsdGeom.Xform.Define(stage, path + "/glb")
            holder.AddScaleOp().Set(Gf.Vec3f(*scale))
            stage.DefinePrim(path + "/glb/model").GetReferences().AddReference(glb_to_usd(file))
            return  # the GLB brings its own (textured) material
        if file.lower().endswith(".obj"):
            points, uvs, counts, p_idx, t_idx = read_obj(file)
        else:
            (points, counts, p_idx), uvs, t_idx = read_stl(file), [], []
        mesh = UsdGeom.Mesh.Define(stage, path + "/mesh")
        mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(p[0] * scale[0], p[1] * scale[1], p[2] * scale[2]) for p in points]))
        mesh.CreateFaceVertexCountsAttr(counts)
        mesh.CreateFaceVertexIndicesAttr(p_idx)
        mesh.CreateSubdivisionSchemeAttr("none")  # CAD / low-poly: flat polygons, no smoothing
        mesh.CreateDoubleSidedAttr(True)          # thin shells (hat brim, tag, mat) seen from both sides
        if uvs:
            st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
            st.Set(Vt.Vec2fArray([Gf.Vec2f(*uvs[i]) for i in t_idx]))
        prim = mesh.GetPrim()
    elif box is not None:
        size = floats(box.findtext("size"), [1, 1, 1])
        cube = UsdGeom.Cube.Define(stage, path + "/box")
        cube.CreateSizeAttr(1.0)
        cube.AddScaleOp().Set(Gf.Vec3f(*size))
        prim = cube.GetPrim()
    elif cylinder is not None:
        shape = UsdGeom.Cylinder.Define(stage, path + "/cylinder")
        shape.CreateRadiusAttr(float(cylinder.findtext("radius")))
        shape.CreateHeightAttr(float(cylinder.findtext("length")))
        shape.CreateAxisAttr("Z")
        prim = shape.GetPrim()
    elif sphere is not None:
        shape = UsdGeom.Sphere.Define(stage, path + "/sphere")
        shape.CreateRadiusAttr(float(sphere.findtext("radius")))
        prim = shape.GetPrim()
    else:
        print(f"  skip {path}: unsupported geometry")
        return
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)


def convert_sdf(sdf_file, out_file, skip_links=()):
    """Rebuild every <visual> of every <link> of a Gazebo model.sdf in one USD file (model frame kept)."""
    model = ET.parse(sdf_file).getroot().find("model")
    stage = Usd.Stage.CreateNew(out_file)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/" + model.get("name"))
    stage.SetDefaultPrim(root.GetPrim())
    n = 0
    for link in model.findall("link"):
        if link.get("name") in skip_links:
            continue
        link_pose = sdf_pose(link)
        for visual in link.findall("visual"):
            name = f"{link.get('name')}_{visual.get('name')}".replace("-", "_")
            xform = UsdGeom.Xform.Define(stage, f"{root.GetPath()}/{name}")
            xform.MakeMatrixXform().Set(sdf_pose(visual) * link_pose)  # row vectors: visual, then link
            material = make_material(stage, f"{root.GetPath()}/Looks/{name}", visual.find("material"))
            add_geometry(stage, str(xform.GetPath()), visual.find("geometry"), material)
            n += 1
    stage.GetRootLayer().Save()
    return stage, n


def bounds(stage):
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(stage.GetDefaultPrim())
    rng = box.ComputeAlignedRange()
    return [round(v, 3) for v in rng.GetMin()], [round(v, 3) for v in rng.GetMax()]


# ----------------------------------------------------------------------------------------------
os.makedirs(OUT_DIR, exist_ok=True)
summary = {"props": {}, "tags": [], "extra_deer": {}}

jobs = dict(SDF_PROPS)
jobs.update({f"etiquette_{code}": f"aeac_etiquette_{code}/model.sdf" for code in TAG_CODES})
for name, sdf in jobs.items():
    out = os.path.join(OUT_DIR, name + ".usd")
    stage, n = convert_sdf(os.path.join(KK_MODELS, sdf), out)
    lo, hi = bounds(stage)
    if name.startswith("etiquette_"):
        summary["tags"].append(name)
    summary["props"][name] = {"file": name + ".usd", "visuals": n, "bbox_min": lo, "bbox_max": hi}
    print(f"{name:16s} {n:2d} visuals  bbox {lo} .. {hi}")

# The Hexa: also record where the D-80 camera is in the body frame (pitch_link origin = rotation centre).
stage, n = convert_sdf(os.path.join(KK_MODELS, HEXA_SDF), os.path.join(OUT_DIR, "zenith_hexa.usd"), HEXA_SKIP_LINKS)
hexa = ET.parse(os.path.join(KK_MODELS, HEXA_SDF)).getroot().find("model")
camera_link = [l for l in hexa.findall("link") if l.get("name") == "pitch_link"][0]
camera_offset = list(sdf_pose(camera_link).ExtractTranslation())
lo, hi = bounds(stage)
summary["hexa"] = {"file": "zenith_hexa.usd", "visuals": n, "bbox_min": lo, "bbox_max": hi,
                   "camera_offset_m": [round(v, 4) for v in camera_offset]}
print(f"zenith_hexa      {n:2d} visuals  bbox {lo} .. {hi}  camera at {summary['hexa']['camera_offset_m']}")

# Extra deer: glTF Y-up -> rotate to Z-up, scale to the decoy length, feet on z = 0, body centred on the origin.
for name, rel in EXTRA_DEER.items():
    src_usd = glb_to_usd(os.path.join(KK_WORLDS, rel))
    out = os.path.join(OUT_DIR, name + ".usd")
    stage = Usd.Stage.CreateNew(out)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/" + name)
    stage.SetDefaultPrim(root.GetPrim())
    model = stage.DefinePrim(f"/{name}/model", "Xform")
    model.GetReferences().AddReference(src_usd)
    y_up_to_z_up = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), 90))
    UsdGeom.Xformable(model).MakeMatrixXform().Set(y_up_to_z_up)
    lo, hi = bounds(stage)
    size = [hi[i] - lo[i] for i in range(3)]
    # Longest horizontal side = nose to tail. Turn it along +x (deer frame: x towards the head).
    yaw = 0.0 if size[0] >= size[1] else 90.0
    length = max(size[0], size[1])
    s = DECOY_LENGTH_M / length
    centre = Gf.Vec3d((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2])
    fix = (y_up_to_z_up * Gf.Matrix4d().SetTranslate(-centre)
           * Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw)) * Gf.Matrix4d().SetScale(s))
    UsdGeom.Xformable(model).MakeMatrixXform().Set(fix)
    stage.GetRootLayer().Save()
    lo, hi = bounds(stage)
    summary["extra_deer"][name] = {"file": name + ".usd", "scale": round(s, 4), "yaw_fix_deg": yaw,
                                   "bbox_min": lo, "bbox_max": hi}
    print(f"{name:16s} scale {s:.3f} yaw {yaw:.0f}  bbox {lo} .. {hi}")

# Realistic deer prepared by prepare_extra_deer.py (assets/extra_deer/clean/*.glb): already scaled to the
# decoy (1.52 m), body along +X, feet at 0, centred. Only glTF's Y-up -> our Z-up remains to do.
CLEAN_DIR = os.path.join(OUT_DIR, "..", "extra_deer", "clean")
summary["clean_deer"] = {}
for glb in sorted(f for f in os.listdir(CLEAN_DIR) if f.endswith(".glb")) if os.path.isdir(CLEAN_DIR) else []:
    name = os.path.splitext(glb)[0]
    src_usd = glb_to_usd(os.path.join(CLEAN_DIR, glb))
    out = os.path.join(OUT_DIR, f"deer_{name}.usd")
    stage = Usd.Stage.CreateNew(out)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/" + name)
    stage.SetDefaultPrim(root.GetPrim())
    # The rotation goes on a parent: the referenced file's root prim already holds the normalization
    # (as translate/orient/scale), and setting a transform on the referencing prim would replace it.
    y_up_to_z_up = UsdGeom.Xform.Define(stage, f"/{name}/z_up")
    y_up_to_z_up.MakeMatrixXform().Set(Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), 90)))
    stage.DefinePrim(f"/{name}/z_up/model").GetReferences().AddReference(src_usd)
    stage.GetRootLayer().Save()
    lo, hi = bounds(stage)
    summary["clean_deer"][name] = {"file": f"deer_{name}.usd", "bbox_min": lo, "bbox_max": hi}
    print(f"deer_{name:28s} bbox {lo} .. {hi}")

with open(os.path.join(OUT_DIR, "props.json"), "w") as f:
    json.dump(summary, f, indent=2)
print("wrote", os.path.abspath(os.path.join(OUT_DIR, "props.json")))

if not IN_SESSION:
    app.close()
