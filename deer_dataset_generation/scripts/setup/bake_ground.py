"""Bake large, varied ground textures from the Poly Haven scans (run once after download_assets.py).

    uv run scripts/setup/bake_ground.py

Why: a scanned texture covers only ~2 m of ground. Repeated thousands of times, the pattern is obvious
from a drone, and a whole field made of one material looks fake. Here we "paint" a 100 m x 100 m ground
(8192 px = 1.2 cm/px, about the D-80 ground resolution) by blending 3 textures with big noise masks:
  base layer  = a grass texture
  layer 1     = another grass texture, in patches of ~10-40 m
  layer 2     = bare soil / gravel, in smaller patches (5-15 % of the area)
plus a slow color variation (drier / greener zones). Everything is "tileable": when the 100 m ground
repeats in Isaac Sim, the edges match, so no seam is visible.

Writes assets/ground/ground_<k>_{albedo,normal,rough}.jpg
"""

import json
import os

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # our 8192x8192 images are bigger than Pillow's safety limit

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "assets")
TEXTURES = os.path.join(ROOT, "polyhaven", "textures")
OUT = os.path.join(ROOT, "ground")

N_VARIANTS = 5
SIZE_M = 100.0       # ground covered by one baked texture
ALBEDO_PX = 8192     # 1.2 cm/px
DETAIL_PX = 4096     # normal + roughness at half resolution (saves GPU memory, hardly visible)

GRASSES = ["grass_ground", "withered_grass", "sparse_grass", "forrest_ground_01", "leafy_grass"]
SOILS = ["dry_mud_field_001", "brown_mud_dry", "dirt_aerial_03", "gravelly_sand"]

rng = np.random.default_rng(0)


def tileable_noise(size_px, feature_m, octaves=4):
    """Smooth random pattern in [0, 1] whose blobs are about feature_m wide, and which tiles seamlessly."""
    result = np.zeros((size_px, size_px), np.float32)
    amplitude, total = 1.0, 0.0
    cells = max(2, int(SIZE_M / feature_m))
    for _ in range(octaves):
        grid = rng.random((cells, cells)).astype(np.float32)
        # Pad with the opposite edges ("wrap") before resizing, so left/right and top/bottom match.
        padded = np.pad(grid, 2, mode="wrap")
        step = size_px / cells
        big = Image.fromarray(padded).resize((int(step * (cells + 4)), int(step * (cells + 4))), Image.BICUBIC)
        start = int(2 * step)
        result += amplitude * np.asarray(big)[start:start + size_px, start:start + size_px]
        total += amplitude
        amplitude *= 0.5
        cells *= 2
    result /= total
    return (result - result.min()) / (result.max() - result.min())


def mask_from_noise(noise, coverage, softness=0.06):
    """Turn noise into a soft 0..1 mask covering about `coverage` of the area."""
    threshold = np.quantile(noise, 1 - coverage)
    return 1 / (1 + np.exp(-(noise - threshold) / softness))


def tiled(name, kind, size_px):
    """A scanned texture repeated at its real-world size to cover SIZE_M (an integer number of times)."""
    with open(os.path.join(TEXTURES, name, "info.json")) as f:
        tile_m = json.load(f)["size_m"][0]
    repeats = max(1, round(SIZE_M / tile_m))
    tile_px = size_px // repeats
    image = Image.open(os.path.join(TEXTURES, name, kind + ".jpg")).convert("RGB")
    tile = np.asarray(image.resize((tile_px, tile_px), Image.LANCZOS), np.float32) / 255
    if kind != "nor_gl":
        tile = np.rot90(tile, rng.integers(4))  # random 90 deg rotation (not for normal maps: it would flip them)
    full = np.tile(tile, (repeats, repeats, 1))
    full = np.pad(full, ((0, size_px - full.shape[0]), (0, size_px - full.shape[1]), (0, 0)), mode="wrap")
    return np.roll(full, rng.integers(tile_px, size=2), axis=(0, 1))  # random offset


def blend(layers, masks):
    """layers[0] is the base; each next layer is painted on top where its mask is 1."""
    out = layers[0]
    for layer, mask in zip(layers[1:], masks):
        out = out * (1 - mask[..., None]) + layer * mask[..., None]
    return out


def resize_mask(mask, size_px):
    return np.asarray(Image.fromarray(mask.astype(np.float32)).resize((size_px, size_px), Image.BILINEAR))


def save(array, path):
    Image.fromarray((np.clip(array, 0, 1) * 255).astype(np.uint8)).save(path, quality=92)



if __name__ == "__main__":  # bake_site_ground.py imports the helpers above
    os.makedirs(OUT, exist_ok=True)
    recipes = []
    for k in range(N_VARIANTS):
        base, grass2 = rng.choice(GRASSES, 2, replace=False)
        soil = rng.choice(SOILS)
        names = [base, grass2, soil]
        print(f"ground_{k}: base={base}, patches={grass2}, bare={soil}")

        # Masks: grass patches ~10-40 m, bare soil patches ~5-20 m (10-30 % before, too "camouflage").
        # Soft edges (softness) and modest coverage keep it subtle, like real prairie seen from the air.
        masks = [mask_from_noise(tileable_noise(ALBEDO_PX, rng.uniform(10, 40)), rng.uniform(0.25, 0.45), softness=0.15),
                 mask_from_noise(tileable_noise(ALBEDO_PX, rng.uniform(5, 20)), rng.uniform(0.05, 0.15), softness=0.10)]
        masks[0] *= rng.uniform(0.5, 0.8)  # the 2nd grass never fully replaces the base: a gentle mix

        # Albedo (color) + slow "drier / greener" variation over ~30-60 m.
        albedo = blend([tiled(n, "diff", ALBEDO_PX) for n in names], masks)
        dryness = tileable_noise(ALBEDO_PX, rng.uniform(30, 60))[..., None] - 0.5
        albedo *= 1 + dryness * np.array([0.12, 0.05, -0.08], np.float32)  # drier = more red, less blue
        albedo *= 1 + 0.08 * (tileable_noise(ALBEDO_PX, 20)[..., None] - 0.5)  # brightness variation
        save(albedo, os.path.join(OUT, f"ground_{k}_albedo.jpg"))
        del albedo

        # Normal + roughness at half resolution, blended with the same masks.
        small_masks = [resize_mask(m, DETAIL_PX) for m in masks]
        normal = blend([tiled(n, "nor_gl", DETAIL_PX) for n in names], small_masks)
        vectors = normal * 2 - 1
        vectors /= np.linalg.norm(vectors, axis=2, keepdims=True) + 1e-6  # re-normalize after blending
        save((vectors + 1) / 2, os.path.join(OUT, f"ground_{k}_normal.jpg"))
        rough = blend([tiled(n, "rough", DETAIL_PX) for n in names], small_masks)
        save(rough, os.path.join(OUT, f"ground_{k}_rough.jpg"))
        recipes.append({"name": f"ground_{k}", "base": str(base), "patches": str(grass2), "bare": str(soil)})

    with open(os.path.join(OUT, "grounds.json"), "w") as f:
        json.dump({"size_m": SIZE_M, "variants": recipes}, f, indent=2)
    print("Done:", OUT)
