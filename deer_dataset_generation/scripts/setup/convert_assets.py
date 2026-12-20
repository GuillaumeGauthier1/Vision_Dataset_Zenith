"""Step 1: convert the AEAC deer decoys from glTF (.glb) to USD, then check them.

Isaac Sim works natively with USD. Converting once (instead of importing the .glb
every run) makes the generator faster and lets us verify scale/orientation.

Run with Isaac Sim's Python:
    $ISAAC_PY scripts/setup/convert_assets.py
"""

import asyncio
import os

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import omni.kit.asset_converter as converter
from pxr import Usd, UsdGeom

# Keen-Kestrel repo (Gazebo sim with the AEAC models). Set KEEN_KESTREL if it is elsewhere.
KEEN_KESTREL_MODELS = os.path.join(os.path.expanduser(os.environ.get("KEEN_KESTREL", "~/Documents/zenith/Keen-Kestrel")),
                                   "worlds", "aeac-2027", "models")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "assets")

# The two deer variants of the competition (Gazebo labels 10 and 11).
DEER_VARIANTS = ["aeac_cerf_bois", "aeac_cerf_sans_bois"]


async def convert(src: str, dst: str) -> bool:
    ctx = converter.AssetConverterContext()
    ctx.use_meter_as_world_unit = True  # Isaac Sim stages are in meters
    ctx.embed_textures = True           # keep the deer texture inside the USD
    task = converter.get_instance().create_converter_task(src, dst, None, ctx)
    ok = await task.wait_until_finished()
    if not ok:
        print("ERROR:", task.get_error_message())
    return ok


def fix_up_axis(usd_path: str):
    """glTF files are Y-up by convention, so the converter tags the USD as Y-up.
    But Keen-Kestrel's make_models.py already baked Z-up into the vertices (for Gazebo).
    The geometry is Z-up, only the label is wrong: fix the label, don't rotate anything.
    (If we left it, Isaac Sim could 'correct' it and lay the deer on its side.)"""
    stage = Usd.Stage.Open(usd_path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.GetRootLayer().Save()


def report(usd_path: str):
    """Print units, up axis and bounding box so we can sanity-check the asset."""
    stage = Usd.Stage.Open(usd_path)
    root = stage.GetDefaultPrim()
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(root)
    size = bbox.ComputeAlignedRange()
    print(f"  {os.path.basename(usd_path)}")
    print(f"    metersPerUnit = {UsdGeom.GetStageMetersPerUnit(stage)}, upAxis = {UsdGeom.GetStageUpAxis(stage)}")
    print(f"    bbox min = {tuple(round(v, 3) for v in size.GetMin())}")
    print(f"    bbox max = {tuple(round(v, 3) for v in size.GetMax())}")


os.makedirs(OUT_DIR, exist_ok=True)
for name in DEER_VARIANTS:
    src = os.path.join(KEEN_KESTREL_MODELS, name, "meshes", name + ".glb")
    dst = os.path.join(OUT_DIR, name + ".usd")
    print(f"Converting {src}")
    if asyncio.get_event_loop().run_until_complete(convert(src, dst)):
        fix_up_axis(dst)
        report(dst)  # expect: upAxis Z, ~1.52 m long (x), height 1.51 m (bois) / 1.28 m (sans bois)

app.close()
