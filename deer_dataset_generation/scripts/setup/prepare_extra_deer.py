"""Step 1c: clean up downloaded / generated deer models (GLB) before converting them to USD.

    uv run scripts/setup/prepare_extra_deer.py              # all models in MODELS below -> assets/extra_deer/clean/
    uv run scripts/setup/prepare_extra_deer.py --preview    # also draw side/top views to assets/extra_deer/clean/previews/

Plain Python + numpy (no Isaac Sim). Every model comes from a different author and tool, so they disagree on
scale (0.5 to 98 units), on which axis the body lies along, and where the head points. For each model:
  1. Normalize: glTF is Y-up. Find the body axis from the footprint (principal axis of the points seen from
     above), turn it to +X with the head on +X (the higher end: head and antlers), feet on y = 0, centred,
     scaled to the decoy length (1.52 m, Keen-Kestrel worlds/assets/README.md). Antlers are left out of the
     length measurement (only points below 60 % of the height count).
  2. Optionally write a variant WITHOUT antlers (more deer looks from the same model, like the AEAC decoy
     with / without antlers):
       - "components": the antlers are separate pieces of the mesh -> drop the smaller pieces that are high
         up on average;
       - "cut": the antlers are fused to the head -> drop the triangles above a height (fraction of the
         model height; the body never gets that high). Chosen per model just above the ear tips, so the ears stay;
         short antler stubs remain (like a young buck), invisible at detection range.
The result is written as a new GLB: same meshes, textures and materials, with a root node holding the
normalization, and shorter index lists for the no-antler variant. convert_props.py then converts it to USD.
"""

import argparse
import json
import os
import struct

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "..", "..", "assets")
OUT = os.path.join(ASSETS, "extra_deer", "clean")
DECOY_LENGTH_M = 1.52

# name: (source GLB relative to assets/, antler removal: None | ("components",) | ("cut", height fraction))
# Cut heights picked on the previews (blue lines at 0.7 / 0.8 / 0.9 of the height): just above the ear tips.
# roe_deer: no variant, its antlers are already short spikes.
MODELS = {
    "meshy_flambeau_buck": ("extra_deer/raw/Meshy_AI_Alert_Buck_20261129_texture.glb", ("cut", 0.87)),
    "deer_neighbor":       ("extra_deer/raw/deer.glb", ("components",)),
    "mule_deer":           ("extra_deer/raw/mule_deer.glb", ("cut", 0.87)),
    "realistic_deer":      ("extra_deer/raw/realistic_deer.glb", ("cut", 0.83)),
    "realistic_whitetail": ("extra_deer/raw/realistic_whitetailed_deer__free_commercial_use.glb", ("cut", 0.82)),
    "roe_deer":            ("extra_deer/raw/roe_deer.glb", None),
    "white_tailed_deer":   ("extra_deer/raw/white-tailed_deer.glb", ("cut", 0.85)),
    "deer_full_body":      ("extra_deer/raw/2205809f7e61444db62640b2d02c89f3.glb", ("cut", 0.74)),
}

COMPONENT_TYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
N_COMPONENTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


# ----------------------------------------------------------------------------------------------
# GLB reading / writing
# ----------------------------------------------------------------------------------------------
def read_glb(path):
    """GLB = 12-byte header, then a JSON chunk (the scene description) and a BIN chunk (all the arrays)."""
    data = open(path, "rb").read()
    assert data[:4] == b"glTF", f"{path} is not a GLB file"
    offset, js, binary = 12, None, b""
    while offset < len(data):
        length, kind = struct.unpack("<II", data[offset:offset + 8])
        chunk = data[offset + 8: offset + 8 + length]
        if kind == 0x4E4F534A:
            js = json.loads(chunk)
        elif kind == 0x004E4942:
            binary = chunk
        offset += 8 + length
    return js, bytearray(binary)


def write_glb(path, js, binary):
    js["buffers"] = [{"byteLength": len(binary)}]
    text = json.dumps(js, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)  # chunks are 4-byte aligned
    binary = bytes(binary) + b"\0" * (-len(binary) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(text) + 8 + len(binary)))
        f.write(struct.pack("<II", len(text), 0x4E4F534A) + text)
        f.write(struct.pack("<II", len(binary), 0x004E4942) + binary)


def read_accessor(js, binary, index):
    accessor = js["accessors"][index]
    view = js["bufferViews"][accessor["bufferView"]]
    dtype, n = COMPONENT_TYPES[accessor["componentType"]], N_COMPONENTS[accessor["type"]]
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    item = np.dtype(dtype).itemsize * n
    stride = view.get("byteStride", 0) or item
    rows = [binary[start + i * stride: start + i * stride + item] for i in range(accessor["count"])] \
        if stride != item else [binary[start: start + item * accessor["count"]]]
    return np.frombuffer(b"".join(rows), dtype).reshape(accessor["count"], n)


def node_matrix(node):
    """4x4 matrix (column vectors) of a glTF node: either "matrix" or translation / rotation (xyzw) / scale."""
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T  # glTF stores column-major
    t, (x, y, z, w), s = node.get("translation", [0, 0, 0]), node.get("rotation", [0, 0, 0, 1]), node.get("scale", [1, 1, 1])
    rotation = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m = np.eye(4)
    m[:3, :3] = rotation * np.array(s)
    m[:3, 3] = t
    return m


def triangles_by_primitive(js, binary):
    """[(mesh index, primitive index, world triangles (n, 3, 3)), ...] in the glTF frame, as displayed."""
    out = []

    def walk(node_index, parent):
        node = js["nodes"][node_index]
        matrix = parent @ node_matrix(node)
        if "mesh" in node:
            for k, primitive in enumerate(js["meshes"][node["mesh"]]["primitives"]):
                if primitive.get("mode", 4) != 4:  # triangles only
                    continue
                points = read_accessor(js, binary, primitive["attributes"]["POSITION"]).astype(float)
                world = (np.c_[points, np.ones(len(points))] @ matrix.T)[:, :3]
                indices = read_accessor(js, binary, primitive["indices"]).ravel() if "indices" in primitive \
                    else np.arange(len(points))
                out.append((node["mesh"], k, world[indices.reshape(-1, 3)]))
        for child in node.get("children", []):
            walk(child, matrix)

    for root in js["scenes"][js.get("scene", 0)]["nodes"]:
        walk(root, np.eye(4))
    return out


# ----------------------------------------------------------------------------------------------
# Normalization and antler removal
# ----------------------------------------------------------------------------------------------
def normalization(points):
    """4x4 matrix (glTF frame, Y up) that puts the body along +X (head on +X), feet on y = 0, centred,
    DECOY_LENGTH_M long. Also returns the normalized points."""
    low = points[points[:, 1] < points[:, 1].min() + 0.6 * np.ptp(points[:, 1])]  # without the antlers
    footprint = low[:, [0, 2]] - low[:, [0, 2]].mean(0)
    _, _, axes = np.linalg.svd(footprint, full_matrices=False)  # axes[0] = main direction seen from above
    ax, az = axes[0]
    yaw = np.arctan2(az, ax)  # rotate about Y by this angle so the main axis lands on +X
    rotation = np.eye(4)
    rotation[0, 0], rotation[0, 2], rotation[2, 0], rotation[2, 2] = np.cos(yaw), np.sin(yaw), -np.sin(yaw), np.cos(yaw)
    p = points @ rotation[:3, :3].T
    # Head on +X: the end that reaches higher (head, antlers) vs the tail end.
    x = p[:, 0]
    front, back = x > x.min() + 0.75 * np.ptp(x), x < x.min() + 0.25 * np.ptp(x)
    if p[back, 1].max() > p[front, 1].max():
        flip = np.diag([-1.0, 1.0, -1.0, 1.0])  # 180 deg about Y
        rotation = flip @ rotation
        p = points @ rotation[:3, :3].T
    low_p = p[p[:, 1] < p[:, 1].min() + 0.6 * np.ptp(p[:, 1])]
    scale = DECOY_LENGTH_M / np.ptp(low_p[:, 0])
    centre = np.array([(low_p[:, 0].min() + low_p[:, 0].max()) / 2, p[:, 1].min(), (low_p[:, 2].min() + low_p[:, 2].max()) / 2])
    matrix = np.diag([scale, scale, scale, 1.0]) @ np.block([[np.eye(3), -centre[:, None]], [0, 0, 0, 1]]) @ rotation
    return matrix, (np.c_[points, np.ones(len(points))] @ matrix.T)[:, :3]


def antler_mask(tris, method):
    """True for the triangles to drop. tris: normalized (n, 3, 3), Y up, head on +X."""
    points = tris.reshape(-1, 3)
    height = points[:, 1].max()
    centroid = tris.mean(1)
    if method[0] == "cut":
        # Everything above the cut: no part of the body gets that high (the back is at ~60 % of the height).
        # No head-region test: on scans with the head turned, the antlers stand above the neck.
        return centroid[:, 1] > method[1] * height
    if method[0] == "components":
        # Weld vertices at the same position, then group triangles that share vertices (union-find).
        key = np.round(points * 1e4).astype(np.int64)
        _, vertex = np.unique(key, axis=0, return_inverse=True)
        vertex = vertex.ravel().reshape(-1, 3)
        parent = np.arange(vertex.max() + 1)

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        for a, b, c in vertex:
            for u, v in ((a, b), (b, c)):
                ru, rv = find(u), find(v)
                if ru != rv:
                    parent[ru] = rv
        group = np.array([find(v) for v in vertex[:, 0]])
        drop = np.zeros(len(tris), bool)
        for g in np.unique(group):
            members = group == g
            if members.sum() < 0.5 * len(tris) and centroid[members, 1].mean() > 0.7 * height:
                drop |= members  # a separate, smaller piece, high up on average: an antler (may reach back/down)
        return drop
    raise ValueError(method)


def add_index_accessor(js, binary, indices):
    """Append a uint32 index list to the binary chunk; return its accessor index."""
    binary += b"\0" * (-len(binary) % 4)
    js["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": indices.nbytes, "target": 34963})
    binary += indices.astype(np.uint32).tobytes()
    js["accessors"].append({"bufferView": len(js["bufferViews"]) - 1, "componentType": 5125,
                            "count": int(indices.size), "type": "SCALAR"})
    return len(js["accessors"]) - 1


def write_variant(src_js, src_binary, matrix, drop_by_primitive, path):
    """Copy of the GLB with a normalization root node and, optionally, triangles removed."""
    js, binary = json.loads(json.dumps(src_js)), bytearray(src_binary)
    for (mesh, k), drop in drop_by_primitive.items():
        primitive = js["meshes"][mesh]["primitives"][k]
        indices = read_accessor(js, binary, primitive["indices"]).ravel().reshape(-1, 3) if "indices" in primitive \
            else np.arange(len(drop) * 3).reshape(-1, 3)
        primitive["indices"] = add_index_accessor(js, binary, indices[~drop].ravel())
    scene = js["scenes"][js.get("scene", 0)]
    js["nodes"].append({"name": "normalized", "matrix": matrix.T.ravel().tolist(), "children": scene["nodes"]})
    scene["nodes"] = [len(js["nodes"]) - 1]
    write_glb(path, js, binary)


def preview(tris_list, path, title):
    """Side and top views (normalized frame), flat-shaded, at most 60k triangles per image."""
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(0)
    size = 360
    image = Image.new("RGB", (size * 2 * len(tris_list), size + 20), "white")
    draw = ImageDraw.Draw(image)
    for i, (label, tris) in enumerate(tris_list):
        if len(tris) > 60000:
            tris = tris[rng.choice(len(tris), 60000, replace=False)]
        lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
        span = (hi - lo).max()
        for v, (a, b, depth, sign) in enumerate([(0, 1, 2, 1), (0, 2, 1, -1)]):  # side (x, y), top (x, z)
            normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
            shade = 0.3 + 0.7 * np.abs(normal[:, depth]) / (np.linalg.norm(normal, axis=1) + 1e-12)
            order = np.argsort(tris[:, :, depth].mean(1) * sign)
            x0 = (2 * i + v) * size
            for t in order:
                u = (tris[t, :, a] - lo[a]) / span * (size - 20) + 10 + x0
                w = size + 10 - ((tris[t, :, b] - lo[b]) / span * (size - 20) + 10)
                c = int(60 + 150 * shade[t])
                draw.polygon(list(zip(u, w)), fill=(c, int(c * 0.75), int(c * 0.5)))
            for frac in (0.7, 0.8, 0.9) if v == 0 else ():  # height guides for choosing the antler cut
                y = size + 10 - ((frac * hi[1] - lo[b]) / span * (size - 20) + 10)
                draw.line([(x0, y), (x0 + size, y)], fill=(0, 120, 255))
                draw.text((x0 + 2, y - 10), f"{frac:.1f}", fill=(0, 120, 255))
        draw.text((2 * i * size + 4, 2), f"{title} {label}", fill=(0, 0, 0))
    image.save(path)


# ----------------------------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--preview", action="store_true", help="also save side/top views of each result")
parser.add_argument("--only", nargs="*", help="only these model names")
args = parser.parse_args()
os.makedirs(os.path.join(OUT, "previews"), exist_ok=True)
summary = {}
for name, (source, antlers) in MODELS.items():
    if args.only and name not in args.only:
        continue
    js, binary = read_glb(os.path.join(ASSETS, source))
    parts = triangles_by_primitive(js, binary)
    all_points = np.concatenate([t.reshape(-1, 3) for _, _, t in parts])
    matrix, _ = normalization(all_points)
    normalized = [(m, k, (np.c_[t.reshape(-1, 3), np.ones(t.size // 3)] @ matrix.T)[:, :3].reshape(-1, 3, 3))
                  for m, k, t in parts]
    write_variant(js, binary, matrix, {}, os.path.join(OUT, name + ".glb"))
    everything = np.concatenate([t for _, _, t in normalized])
    size = np.ptp(everything.reshape(-1, 3), axis=0)
    summary[name] = {"source": source, "size_m": [round(float(s), 3) for s in size], "triangles": len(everything)}
    views = [("", everything)]
    if antlers:
        drop = antler_mask(everything, antlers)
        start, drops = 0, {}
        for m, k, t in normalized:  # split the global mask back per primitive
            drops[(m, k)] = drop[start:start + len(t)]
            start += len(t)
        write_variant(js, binary, matrix, drops, os.path.join(OUT, name + "_no_antlers.glb"))
        summary[name + "_no_antlers"] = {"source": source, "antlers_removed": list(antlers),
                                         "triangles": int((~drop).sum()), "dropped": int(drop.sum())}
        views.append(("no antlers", everything[~drop]))
    print(f"{name:22s} {len(everything):8d} tris  size (x long, y up, z wide) {np.round(size, 2)}"
          + (f"  antlers: dropped {int(drop.sum())} tris" if antlers else ""))
    if args.preview:
        preview(views, os.path.join(OUT, "previews", name + ".png"), name)
with open(os.path.join(OUT, "clean.json"), "w") as f:
    json.dump(summary, f, indent=2)
