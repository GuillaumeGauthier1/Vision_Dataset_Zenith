"""Bake ground textures of the REAL competition field, from its orthophoto (run once, after bake_ground.py).

    uv run scripts/setup/bake_site_ground.py

The competition (CONOPS: Medicine Hat RC'ers Club, 2027-05-14..16) flies over a specific field. Keen-Kestrel
has its orthophoto, taken 2024-05-15: the same season (dry grass + regrowth). It is only ~19 cm/px (a deer
would be 8 pixels), so like Keen-Kestrel's prototypes/cuisson_detail.py we combine two scales:
  - colour and everything bigger than ~0.5 m (patches, mowed strips, paths): the orthophoto;
  - fine detail (grass blades, pebbles, 1.2 cm/px): the brightness variations of Poly Haven grass scans,
    divided by their own local mean, so they add texture without changing the orthophoto's colour.
Each texture is a 100 m x 100 m crop inside the flight boundary. The generator repeats ground textures, and
a photo crop does not repeat seamlessly, so we crop 15 m more and cross-fade that extra strip onto the
opposite edge (only a 15 m band at the edges is blended; the rest is the untouched photo). Normal / roughness maps come from the grass scans.

Orthophoto: Esri World Imagery (City of Medicine Hat, Pictometry 7.5 cm, 2024-05-15), EPSG:3857 GeoTIFF from
Keen-Kestrel worlds/medicine_hat/ortho/. Esri's terms apply: training use, do not redistribute the tiles.
Writes assets/ground/site_<k>_{albedo,normal,rough}.jpg and adds them to assets/ground/grounds.json.
"""

import json
import math
import os

import numpy as np
from PIL import Image, ImageFilter

from bake_ground import (ALBEDO_PX, DETAIL_PX, GRASSES, OUT, SIZE_M, blend, mask_from_noise, rng, save,
                         tileable_noise, tiled)

Image.MAX_IMAGE_PIXELS = None
SITE = os.path.join(os.path.expanduser(os.environ.get("KEEN_KESTREL", "~/Documents/zenith/Keen-Kestrel")),
                    "worlds", "medicine_hat")
ORTHO = os.path.join(SITE, "ortho", "esri_world_imagery_z19_epsg3857.tif")
N_TILES = 6
MARGIN_M = 15.0  # extra crop cross-faded onto the opposite edge to make the tile repeat seamlessly
EARTH_RADIUS = 6378137.0  # Web Mercator sphere


def lonlat_to_mercator(lon, lat):
    return EARTH_RADIUS * math.radians(lon), EARTH_RADIUS * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def inside(polygon, x, y):
    """Point in polygon (ray casting). polygon: list of (x, y)."""
    result = False
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            result = not result
    return result


def seamless(big, size):
    """Make a tile that repeats seamlessly from a crop `margin` pixels larger than `size`: the extra strip past
    the right (bottom) edge is cross-faded onto the left (top) edge. Then the left edge continues exactly what
    the right edge ends with, and the interior stays the untouched photo (only the edge band is blended)."""
    margin = big.shape[0] - size
    ramp = np.linspace(0, 1, margin, dtype=np.float32)
    x = big[:, :size].copy()                                          # columns first
    x[:, :margin] = big[:, :margin] * ramp[None, :, None] + big[:, size:] * (1 - ramp[None, :, None])
    out = x[:size].copy()                                             # then rows
    out[:margin] = x[:margin] * ramp[:, None, None] + x[size:] * (1 - ramp[:, None, None])
    return out


def luminance(rgb):
    return rgb @ np.array([0.299, 0.587, 0.114], np.float32)


# Orthophoto and its georeferencing (GeoTIFF tags: pixel size and the coordinates of pixel (0, 0)).
ortho_image = Image.open(ORTHO)
pixel_size = ortho_image.tag_v2[33550][0]                 # metres (Web Mercator) per pixel
origin_x, origin_y = ortho_image.tag_v2[33922][3:5]       # top-left corner
ortho = np.asarray(ortho_image.convert("RGB"))             # uint8 (0.2 GB); crops are converted to float
with open(os.path.join(SITE, "site.json")) as f:
    boundary = json.load(f)["hard_boundary"]               # [lat, lon] corners of the flight area
lat0 = sum(p[0] for p in boundary) / len(boundary)
ground_m_per_px = pixel_size * math.cos(math.radians(lat0))  # Web Mercator stretches distances by 1/cos(lat)
polygon = []
for lat, lon in boundary:
    x, y = lonlat_to_mercator(lon, lat)
    polygon.append(((x - origin_x) / pixel_size, (origin_y - y) / pixel_size))  # -> pixel column, row
crop_px = int(round(SIZE_M / ground_m_per_px))
margin_px = int(round(MARGIN_M / ground_m_per_px))
print(f"orthophoto {ortho.shape[1]}x{ortho.shape[0]} px, {ground_m_per_px:.3f} m/px on the ground; "
      f"one {SIZE_M:.0f} m tile = {crop_px} px")

# Tile centres: random, with the whole 100 m square inside the flight boundary.
cols, rows = [p[0] for p in polygon], [p[1] for p in polygon]
centres = []
while len(centres) < N_TILES:
    cx, cy = rng.uniform(min(cols), max(cols)), rng.uniform(min(rows), max(rows))
    half = (crop_px + margin_px) / 2
    if all(inside(polygon, cx + dx, cy + dy) for dx in (-half, half) for dy in (-half, half)):
        centres.append((cx, cy))

with open(os.path.join(OUT, "grounds.json")) as f:
    grounds = json.load(f)
grounds["variants"] = [v for v in grounds["variants"] if not v.get("site")]  # re-bake: replace old site tiles
for k, (cx, cy) in enumerate(centres):
    x0, y0 = int(cx - (crop_px + margin_px) / 2), int(cy - (crop_px + margin_px) / 2)
    big = ortho[y0:y0 + crop_px + margin_px, x0:x0 + crop_px + margin_px].astype(np.float32) / 255
    crop = seamless(big, crop_px)

    # Fine detail: two grass scans mixed with a noise mask, as brightness ratios around 1.
    # (Memory: an 8192 px colour image is 0.8 GB in float32, so only brightness is kept from the scans,
    # and big arrays are freed as soon as they are used. A 6 GB cap was hit before.)
    base, other = rng.choice(GRASSES, 2, replace=False)
    mask = mask_from_noise(tileable_noise(ALBEDO_PX, rng.uniform(10, 40)), rng.uniform(0.25, 0.45), softness=0.15)
    detail = luminance(tiled(base, "diff", ALBEDO_PX)) * (1 - mask)
    detail += luminance(tiled(other, "diff", ALBEDO_PX)) * mask
    # Local mean over ~1 m: the scans provide everything finer than that, the orthophoto everything coarser.
    # (Shrink to 1 m pixels with an area average, then enlarge back smoothly.)
    coarse_px = int(SIZE_M / 1.0)
    local_mean = np.asarray(Image.fromarray(detail).resize((coarse_px, coarse_px), Image.BOX)
                            .resize((ALBEDO_PX, ALBEDO_PX), Image.BILINEAR), np.float32)
    detail /= local_mean + 1e-3
    del local_mean
    np.clip(detail, 0.4, 1.8, out=detail)
    # Soften the orthophoto to ~0.5 m first: enlarged as is, its 19 cm pixels become soft 20 cm blobs.
    soft = Image.fromarray((crop * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.5 / ground_m_per_px))
    albedo = np.asarray(soft.resize((ALBEDO_PX, ALBEDO_PX), Image.BICUBIC), np.float32)
    albedo *= detail[..., None] / 255
    del detail
    name = f"site_{k}"
    save(albedo, os.path.join(OUT, f"{name}_albedo.jpg"))
    del albedo

    small_mask = np.asarray(Image.fromarray(mask.astype(np.float32)).resize((DETAIL_PX, DETAIL_PX), Image.BILINEAR))
    normal = blend([tiled(base, "nor_gl", DETAIL_PX), tiled(other, "nor_gl", DETAIL_PX)], [small_mask])
    vectors = normal * 2 - 1
    vectors /= np.linalg.norm(vectors, axis=2, keepdims=True) + 1e-6
    save((vectors + 1) / 2, os.path.join(OUT, f"{name}_normal.jpg"))
    save(blend([tiled(base, "rough", DETAIL_PX), tiled(other, "rough", DETAIL_PX)], [small_mask]),
         os.path.join(OUT, f"{name}_rough.jpg"))
    # Small preview of the colour layer (whole 100 m tile) to check it by eye.
    Image.fromarray((crop * 255).astype(np.uint8)).save(os.path.join(OUT, f"{name}_preview.jpg"), quality=90)
    grounds["variants"].append({"name": name, "site": True, "ortho_pixel": [round(cx), round(cy)],
                                "detail": [str(base), str(other)]})
    print(f"{name}: centre pixel ({cx:.0f}, {cy:.0f}), detail {base} + {other}")

grounds["site_source"] = ("Esri World Imagery (City of Medicine Hat, Pictometry 7.5 cm, 2024-05-15) via "
                          "Keen-Kestrel worlds/medicine_hat/ortho; Esri terms apply, do not redistribute")
with open(os.path.join(OUT, "grounds.json"), "w") as f:
    json.dump(grounds, f, indent=2)
print("Done:", OUT)
