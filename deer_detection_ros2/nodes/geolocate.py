"""Geometry of the deer survey: image pixel <-> ground point, merging clicks, 10 m clusters, report text.

No ROS here, so it can be tested on its own (python3 nodes/geolocate.py runs the self-test).

Frames
- World: local ENU in meters around an origin (lat0, lon0): x East, y North, z up = altitude above home
  (ArduPilot's relative_alt). In the Keen-Kestrel sim the origin is home and the ground at home is z = 0.
- Camera: where it looks is given by a heading (degrees from North, clockwise, like a compass), a pitch
  (negative = looking down) and a roll. Image x goes right, image y goes down (OpenCV).

How a click becomes a deer position: pixel -> ray from the camera (pinhole model, focal length from the
zoom) -> first point where the ray goes below the ground (flat plane or terrain tiles).
"""

import json
import math
from pathlib import Path

import numpy as np

R_EARTH = 6378137.0  # m, WGS-84 equatorial radius: plenty for a few km (same as Keen-Kestrel)


# ---------------------------------------------------------------------------- lat/lon <-> local meters
def latlon_to_en(lat, lon, lat0, lon0):
    """East/North (m) of (lat, lon) from the origin (lat0, lon0). Flat-earth approximation: < 1 cm at 1 km."""
    east = math.radians(lon - lon0) * R_EARTH * math.cos(math.radians(lat0))
    north = math.radians(lat - lat0) * R_EARTH
    return east, north


def en_to_latlon(east, north, lat0, lon0):
    lat = lat0 + math.degrees(north / R_EARTH)
    lon = lon0 + math.degrees(east / (R_EARTH * math.cos(math.radians(lat0))))
    return lat, lon


# ---------------------------------------------------------------------------- camera
class Camera:
    """Pinhole camera at `position` (world x, y, z) looking along heading/pitch/roll (degrees).

    hfov_1x_deg is the horizontal field of view at zoom 1 (D-80: 61.3 deg). Zoom multiplies the focal
    length (rectilinear lens; Gazebo's CameraZoomPlugin does the same), so it does NOT divide the angle.
    """

    def __init__(self, position, heading_deg, pitch_deg, roll_deg, width, height, hfov_1x_deg, zoom=1.0):
        self.position = np.asarray(position, float)
        self.width, self.height = width, height
        self.cx, self.cy = width / 2, height / 2
        # Focal length in pixels: half the width over tan(half the field of view), times the zoom.
        self.focal = zoom * (width / 2) / math.tan(math.radians(hfov_1x_deg) / 2)

        # Three unit vectors in world ENU: forward (optical axis), right (image x), down (image y).
        h, p, r = (math.radians(a) for a in (heading_deg, pitch_deg, roll_deg))
        forward = np.array([math.sin(h) * math.cos(p), math.cos(h) * math.cos(p), math.sin(p)])
        right = np.array([math.cos(h), -math.sin(h), 0.0])   # horizontal, 90 deg clockwise from the heading
        down = np.cross(forward, right)                      # completes a right-handed camera frame
        # Roll turns the image around the optical axis (positive = right side goes down).
        self.forward = forward
        self.right = math.cos(r) * right + math.sin(r) * down
        self.down = -math.sin(r) * right + math.cos(r) * down

    def ray(self, u, v):
        """Unit direction (world) of the ray through pixel (u, v)."""
        direction = (self.forward + (u - self.cx) / self.focal * self.right
                     + (v - self.cy) / self.focal * self.down)
        return direction / np.linalg.norm(direction)

    def project(self, point):
        """World point -> pixel (u, v), or None when it is behind the camera."""
        d = np.asarray(point, float) - self.position
        depth = d @ self.forward
        if depth <= 0.1:
            return None
        return (self.cx + self.focal * (d @ self.right) / depth, self.cy + self.focal * (d @ self.down) / depth)


# ---------------------------------------------------------------------------- ground
class FlatGround:
    """Ground = horizontal plane at `z` meters above home. Good enough on a flat field (Medicine Hat):
    an error dz in ground height moves a point by dz / tan(depression angle), the same for every deer
    seen from about the same place, so clusters keep their shape."""

    def __init__(self, z=0.0):
        self.z = z

    def height(self, x, y):
        return self.z


class TerrainTiles:
    """Ground height from a Keen-Kestrel site (the meshes Gazebo uses): worlds/<site>/build/models/
    <site>_terrain/meshes/tuile_XX_YY.obj, 256 m tiles on a regular grid, interpolated bilinearly.
    Same lookup as Keen-Kestrel's check_world.ground_z, with each tile read once."""

    def __init__(self, site_dir):
        site_dir = Path(site_dir)
        self.name = site_dir.name
        self.extent = json.loads((site_dir / "site.json").read_text())["extent_m"]
        meta = json.loads((site_dir / "build" / "site_meta.json").read_text())
        self.origin = (meta["origin_lat"], meta["origin_lon"])   # world (0, 0) = SITL home
        self.meshes = site_dir / "build" / "models" / f"{site_dir.name}_terrain" / "meshes"
        self.tiles = {}   # tag -> (xs, ys, z grid), or None when the file does not exist

    def tile(self, x, y):
        tag = f"{int((x - self.extent['west']) // 256):02d}_{int((y - self.extent['south']) // 256):02d}"
        if tag not in self.tiles:
            path = self.meshes / f"tuile_{tag}.obj"
            if not path.exists():
                self.tiles[tag] = None
            else:
                v = np.array([line.split()[1:4] for line in open(path) if line.startswith("v ")], float)
                xs, ys = np.unique(v[:, 0]), np.unique(v[:, 1])
                self.tiles[tag] = (xs, ys, v[:, 2].reshape(len(ys), len(xs)))
        return self.tiles[tag]

    def height(self, x, y):
        tile = self.tile(x, y)
        if tile is None:   # outside the built terrain: carry on as if flat at home height
            return 0.0
        xs, ys, z = tile
        i = int(np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2))
        j = int(np.clip(np.searchsorted(ys, y) - 1, 0, len(ys) - 2))
        tx = (x - xs[i]) / (xs[i + 1] - xs[i])
        ty = (y - ys[j]) / (ys[j + 1] - ys[j])
        return float((1 - tx) * (1 - ty) * z[j, i] + tx * (1 - ty) * z[j, i + 1]
                     + (1 - tx) * ty * z[j + 1, i] + tx * ty * z[j + 1, i + 1])


def intersect_ground(origin, direction, ground, height=0.0, max_range=3000.0):
    """First point where the ray origin + t * direction goes below the surface `height` m above the ground,
    or None. Returns that point (its z is ground + height).

    Walk along the ray with steps of half the height above the ground (big steps high up, small ones
    near the ground), then bisect the last step. Flat ground needs no walk, but one code path is simpler.
    """
    if direction[2] >= -1e-6:   # looking at or above the horizon: never reaches the ground
        return None
    t_prev, t = 0.0, 0.0
    while t < max_range:
        p = origin + t * direction
        above = p[2] - ground.height(p[0], p[1]) - height
        if above <= 0:
            break
        t_prev, t = t, t + max(0.25, 0.5 * above / -direction[2])
    else:
        return None
    for _ in range(30):   # bisection between t_prev (above ground) and t (below)
        mid = (t_prev + t) / 2
        p = origin + mid * direction
        if p[2] - ground.height(p[0], p[1]) - height > 0:
            t_prev = mid
        else:
            t = mid
    return origin + t * direction


def pixel_to_ground(camera, u, v, ground, height=0.0):
    """Ground point (x, y, z) under what pixel (u, v) shows, assuming that thing is `height` m above the
    ground; None if the ray misses. A click on a deer's body: height ~0.7 m. With height 0, the ray through
    the body would hit the ground behind the deer (0.7 m / tan(depression): 0.7 m at -45 deg, 2 m at -20)."""
    point = intersect_ground(camera.position, camera.ray(u, v), ground, height)
    if point is not None:
        point[2] -= height
    return point


# ---------------------------------------------------------------------------- survey
def clusters(points, link_distance=10.0):
    """Group deer: two deer closer than link_distance are in the same cluster (single linkage, so a chain
    of deer 8 m apart is one cluster). Returns lists of indices into `points`, largest cluster first.

    The CONOPS says "10m radius per cluster; deer alone in a 10m radius are a cluster of one": reading it
    as "a deer within 10 m of a deer of the cluster" is the definition Keen-Kestrel's scenes call
    grappes_chaine_10m. Test scenes have well separated clusters where every definition agrees."""
    remaining = list(range(len(points)))
    groups = []
    while remaining:
        group = [remaining.pop(0)]
        k = 0
        while k < len(group):   # grow the cluster with every deer close to one of its members
            near = [i for i in remaining if math.dist(points[i][:2], points[group[k]][:2]) < link_distance]
            for i in near:
                remaining.remove(i)
            group += near
            k += 1
        groups.append(sorted(group))
    return sorted(groups, key=len, reverse=True)


def join_words(items):
    """['4', '3', '1'] -> '4, 3 and 1' (the CONOPS example's style)."""
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def report_text(deer, link_distance=10.0):
    """The Task 1 .txt content (CONOPS 5.2.3 item 9): plain text labels for each piece of information.
    deer: list of dicts with x, y, tag ('' if none) and note (anomaly description, '' if none)."""
    groups = clusters([(d["x"], d["y"]) for d in deer], link_distance)
    sizes = [str(len(g)) for g in groups]
    tags = sorted(d["tag"].upper() for d in deer if d["tag"])
    notes = [d["note"].strip().rstrip(".") for d in deer if d["note"].strip()]
    lines = [
        f"{len(deer)} deer total in {len(groups)} cluster{'s' if len(groups) != 1 else ''} of "
        f"{join_words(sizes)}." if deer else "0 deer total.",
        f"ID tags: {join_words(tags)}." if tags else "ID tags: none read.",
        f"Anomalous deer: {'; '.join(notes)}." if notes else "Anomalous deer: none seen.",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------- self-test
def _self_test():
    # A camera 30 m above flat ground, looking North at -45 deg: the image center hits 30 m ahead.
    cam = Camera((0, 0, 30), heading_deg=0, pitch_deg=-45, roll_deg=0, width=1280, height=720, hfov_1x_deg=61.3)
    p = pixel_to_ground(cam, 640, 360, FlatGround(0))
    assert np.allclose(p, (0, 30, 0), atol=1e-3), p
    # Heading East (90): the center goes to +x. Right of the image (u > cx) is then South (-y).
    cam = Camera((0, 0, 30), 90, -45, 0, 1280, 720, 61.3)
    assert np.allclose(pixel_to_ground(cam, 640, 360, FlatGround(0)), (30, 0, 0), atol=1e-3)
    assert pixel_to_ground(cam, 1000, 360, FlatGround(0))[1] < 0
    # Lower in the image = closer to the drone. Above the horizon = no ground.
    assert pixel_to_ground(cam, 640, 600, FlatGround(0))[0] < 30
    assert pixel_to_ground(Camera((0, 0, 30), 0, 0, 0, 1280, 720, 61.3), 640, 100, FlatGround(0)) is None
    # A point 1 m above the ground at -45 deg: its ground point is 1 m closer than where the ray lands.
    cam = Camera((0, 0, 30), 0, -45, 0, 1280, 720, 61.3)
    assert np.allclose(pixel_to_ground(cam, 640, 360, FlatGround(2), height=1.0), (0, 27, 2), atol=1e-3)
    # Round trip pixel -> ground -> pixel, with roll and zoom; and ground lower than home (-5 m).
    cam = Camera((10, -20, 40), 37, -30, 4, 1920, 1080, 61.3, zoom=3.5)
    for u, v in [(100, 900), (960, 540), (1800, 700)]:
        g = pixel_to_ground(cam, u, v, FlatGround(-5))
        assert abs(g[2] + 5) < 1e-6 and np.allclose(cam.project(g), (u, v), atol=1e-3), (u, v)
    # Zoom 2 doubles the focal length: a pixel 100 px off-center at 2x = 50 px at 1x.
    a, b = Camera((0, 0, 0), 0, 0, 0, 1280, 720, 61.3, 2), Camera((0, 0, 0), 0, 0, 0, 1280, 720, 61.3, 1)
    assert np.allclose(a.ray(740, 360), b.ray(690, 360))
    # Clusters: chain of 3 (8 m steps), a pair, a single.
    pts = [(0, 0), (8, 0), (16, 0), (100, 0), (105, 0), (200, 200)]
    assert [len(g) for g in clusters(pts)] == [3, 2, 1]
    deer = [{"x": x, "y": y, "tag": t, "note": n} for (x, y), t, n in
            zip(pts, ["h7", "", "3P", "", "K4", ""], ["", "", "", "deer wearing hat", "", ""])]
    text = report_text(deer)
    assert text.startswith("6 deer total in 3 clusters of 3, 2 and 1.\nID tags: 3P, H7 and K4."), text
    print(text, end="")
    print("geolocate self-test OK")


if __name__ == "__main__":
    _self_test()
