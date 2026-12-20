"""Download CC0 ground textures and vegetation/rock models from Poly Haven (https://polyhaven.com).

    uv run scripts/setup/download_assets.py

Writes:
    assets/polyhaven/textures/<name>/{diff,nor_gl,rough}.jpg + info.json (real-world size)
    assets/polyhaven/models/<name>/<name>_1k.usdc + textures/

All Poly Haven assets are CC0 (public domain): free to use, no attribution required.
Run with uv (numpy + Pillow for the leaf-texture fix at the end).
"""

import glob
import json
import os
import urllib.request

import numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "assets", "polyhaven")
API = "https://api.polyhaven.com"
HEADERS = {"User-Agent": "aeac-deer-dataset/0.1"}  # the API asks clients to send a User-Agent

# Ground textures that look like a dry prairie (Medicine Hat): dry/dead grass, sparse grass, dry soil.
GROUND_TEXTURES = [
    "grass_ground", "withered_grass", "sparse_grass", "forrest_ground_01", "leafy_grass",
    "dry_mud_field_001", "brown_mud_dry", "dirt_aerial_03", "gravelly_sand", "rocky_terrain_02",
]
TEXTURE_RES = "2k"
TEXTURE_MAPS = {"Diffuse": "diff", "nor_gl": "nor_gl", "Rough": "rough"}  # API name -> our file name

# 3D clutter scattered around the deer: grass clumps, a dry bush (sagebrush-like), branches, rocks.
# Trees (v5): background / hard negatives (dark blobs from above, shelterbelts on the horizon).
MODELS = ["grass_bermuda_01", "grass_medium_02", "wild_rooibos_bush", "dry_branches_medium_01",
          "namaqualand_rocks_01",
          "island_tree_02", "searsia_lucida"]
MODEL_RES = "1k"


def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS)) as response:
        return json.load(response)


def download(url, path):
    if os.path.exists(path):
        return  # already downloaded
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print("  ", url.rsplit("/", 1)[-1])
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS)) as response:
        data = response.read()
    with open(path, "wb") as f:
        f.write(data)


for name in GROUND_TEXTURES:
    print("texture", name)
    files = get_json(f"{API}/files/{name}")
    folder = os.path.join(ROOT, "textures", name)
    for api_map, our_name in TEXTURE_MAPS.items():
        download(files[api_map][TEXTURE_RES]["jpg"]["url"], os.path.join(folder, our_name + ".jpg"))
    # Real-world size of one texture tile (Poly Haven gives millimeters), needed to scale it correctly.
    info = get_json(f"{API}/info/{name}")
    with open(os.path.join(folder, "info.json"), "w") as f:
        json.dump({"name": name, "size_m": [d / 1000 for d in info["dimensions"]]}, f, indent=2)

for name in MODELS:
    print("model", name)
    entry = get_json(f"{API}/files/{name}")["usd"][MODEL_RES]["usd"]
    folder = os.path.join(ROOT, "models", name)
    download(entry["url"], os.path.join(folder, entry["url"].rsplit("/", 1)[-1]))
    for relative_path, item in entry.get("include", {}).items():  # its textures
        download(item["url"], os.path.join(folder, relative_path))


# Leaf colour textures (tree models) are RGBA PNGs whose transparent pixels hold an arbitrary dark colour.
# The materials take opacity from a separate *_alpha texture, so the colour texture can drop its alpha: save
# it as RGB with the transparent pixels filled with the mean leaf colour, so distant (mip-mapped) leaves keep
# their colour instead of blending with those dark pixels.
for path in glob.glob(os.path.join(ROOT, "models", "*", "textures", "*_diff_*.png")):
    image = Image.open(path)
    if image.mode != "RGBA":
        continue
    pixels = np.asarray(image).astype(np.float32)
    opaque = pixels[..., 3] > 127
    rgb = pixels[..., :3]
    rgb[~opaque] = rgb[opaque].mean(axis=0)
    Image.fromarray(rgb.astype(np.uint8), "RGB").save(path)
    print("flattened to RGB:", os.path.basename(path))

print("Done:", ROOT)
