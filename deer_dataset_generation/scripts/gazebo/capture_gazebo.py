#!/usr/bin/env python3
"""Gazebo training frames of the AEAC deer seen by a virtual D-80 zoom camera (teleported, no ArduPilot; a static Hexa copy around it puts its legs in view).

Runs INSIDE the Keen-Kestrel container, next to a `gz sim -s -r <world>.sdf` server that stays open for the
whole run (started by scripts/gazebo_capture.py, which also runs several of these in parallel).

Camera rig, created ONCE: one static model per zoom LEVEL (11 levels, 1x to 10x optical, x1.26 apart), each
holding a camera + a boundingbox_camera with the D-80 field of view of that level. (A Gazebo camera's FOV is
fixed when it is created. Creating and removing cameras for every batch crashed the renderer after ~15-30
batches: Ogre2 "node definition 'AutoGen [Hash ...]' already exists", and deer vanished from the frames.)

Each batch:
  1. random views with the same rules as the Isaac generator (generate_dataset.py): zoom 1-30x, altitude
     15-120 m above the deer, gimbal pitch 30-90 deg down (30 %: 2-30 deg: horizon, sky, turbines), any
     heading, a deer 15-500 px long; 10 % aimed away from the deer. Each view goes to the level just below its
     zoom (one view per level and batch);
  2. ONE set_pose_vector call teleports those cameras to their views;
  3. the first image + box list each camera renders after the move is kept.
add_gazebo_frames.py then crops the centre by zoom / level (<= 1.26 below 10x; the D-80 digital zoom, <= 3,
above) and scales it back to 1920x1080, like the camera's digital zoom. The plain camera gives the clean image
(the bbox camera's image has green boxes drawn on it); the bbox camera gives the true visible boxes (Label
system: deer = 10 with antlers, 11 without).

Output: <out>/<frame>.jpg (1920x1080 at the level's FOV) + <frame>.json (camera, crop, boxes of every label).

    python3 capture_gazebo.py medicine_hat /ardu_ws/worlds/aeac-2027/scenes/test_04_ambigu_t1.json OUT --frames 100
"""
import argparse
import copy
import json
import math
import os
import random
import re
import subprocess
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np
from gz.msgs10.annotated_axis_aligned_2d_box_v_pb2 import AnnotatedAxisAligned2DBox_V
from gz.msgs10.image_pb2 import Image as GzImage
from gz.msgs10.world_stats_pb2 import WorldStatistics
from gz.transport13 import Node
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("world")
parser.add_argument("scene", help="scene JSON (the deer positions come from Gazebo, the names from here)")
parser.add_argument("out")
parser.add_argument("--frames", type=int, default=100)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--prefix", default="", help="frame name prefix (unique per worker)")
args = parser.parse_args()
random.seed(args.seed)
os.makedirs(args.out, exist_ok=True)

# Same camera and view rules as generate_dataset.py (D80-AI-specs.pdf).
W, H = 1920, 1080
SENSOR_W_MM, PIXEL_MM = 5.568, 0.0029
FOCAL_MIN_MM, OPTICAL_MAX, DIGITAL_MAX = 4.7, 10.0, 3.0
ALTITUDE_M = (15.0, 120.0)
PITCH_DEG, SHALLOW_PITCH_DEG, SHALLOW_PITCH_P = (30.0, 90.0), (2.0, 30.0), 0.3
DEER_LENGTH_M, DEER_PX = 1.52, (15, 500)
NO_DEER_P = 0.1
# Horizon views (same as generate_dataset.py): low, almost level, wide zoom -> sky, far terrain and the site's 2
# real wind turbines (~1 km east of the deer) in the image. With the normal ranges only ~1 % of views showed it.
HORIZON_VIEW_P = 0.12
HORIZON_ALTITUDE_M, HORIZON_PITCH_DEG, HORIZON_ZOOM = (15.0, 35.0), (2.0, 15.0), (1.0, 3.0)
# The drone around each camera (same rules as randomize_drone() in generate_dataset.py): its landing gear was
# detected as a deer in Gazebo, so the model must also see Gazebo's rendering of it (not labelled).
HEXA_SDF = "/ardu_ws/worlds/aeac-2027/models/zenith_hexa/model.sdf"
CAMERA_OFFSET_M = (0.0, 0.0, -0.195)  # D-80 under the body origin (convert_props.py, props.json)
DRONE_VIEW_P = 0.15                   # wide, fairly level views, drone leaning forward: the legs get in view
DRONE_VIEW_ZOOM, DRONE_VIEW_PITCH_DEG = (1.0, 2.5), (3.0, 50.0)
DRONE_VIEW_GIMBAL_YAW_DEG, DRONE_VIEW_TILT_DEG = 60.0, (12.0, 30.0)
TILT_HOVER_DEG, TILT_FLYING_DEG = (0.0, 5.0), (5.0, 30.0)
GIMBAL_YAW_CENTERED_P, FLY_FORWARD_P = 0.5, 0.7
DEER_LABELS = {10, 11}
LEVELS = [10 ** (i / 10) for i in range(11)]  # optical zoom of each camera pair: 1, 1.26, 1.58 ... 10
SETTLE_S = 0.6  # sim seconds after a teleport before a frame counts
PARK = (0.0, 0.0, -500.0)  # cameras / drones without a view this batch wait under the ground


def gz(*cmd, timeout=30):
    return subprocess.run(["gz", *cmd], capture_output=True, text=True, timeout=timeout)


def pose_of(model):
    for _ in range(60):  # the server answers before it has finished loading the world: retry
        m = re.search(r"\[([-\d.e+ ]+)\]\s*\n\s*\[", gz("model", "-m", model, "-p").stdout)
        if m:
            return [float(v) for v in m.group(1).split()]
        time.sleep(2)
    raise SystemExit(f"model not found in the world: {model}")


scene = json.load(open(args.scene))
deer = {o["name"]: pose_of(o["name"])[:3] for o in scene["objects"] if o["model"].startswith("aeac_cerf")}
centre = np.mean(list(deer.values()), axis=0)
print(f"{len(deer)} deer, centre {centre.round(1).tolist()}", flush=True)


def random_view():
    """Camera pose and zoom, like randomize_camera() in generate_dataset.py."""
    mode = random.random()
    drone_view = mode < DRONE_VIEW_P
    horizon_view = not drone_view and mode < DRONE_VIEW_P + HORIZON_VIEW_P
    zoom_range = DRONE_VIEW_ZOOM if drone_view else HORIZON_ZOOM if horizon_view else (1, OPTICAL_MAX * DIGITAL_MAX)
    while True:
        zoom = math.exp(random.uniform(*[math.log(z) for z in zoom_range]))
        focal = FOCAL_MIN_MM * zoom  # equivalent focal length (field of view of the final image)
        altitude = random.uniform(*(HORIZON_ALTITUDE_M if horizon_view else ALTITUDE_M))
        if drone_view:
            pitch = random.uniform(*DRONE_VIEW_PITCH_DEG)
        elif horizon_view:
            pitch = random.uniform(*HORIZON_PITCH_DEG)
        else:
            pitch = random.uniform(*(SHALLOW_PITCH_DEG if random.random() < SHALLOW_PITCH_P else PITCH_DEG))
        distance = altitude / math.sin(math.radians(pitch))
        if DEER_PX[0] <= DEER_LENGTH_M * focal / (distance * PIXEL_MM) <= DEER_PX[1]:
            break
    footprint = distance * (SENSOR_W_MM * H / W) / focal  # ground covered by the image height
    if random.random() < NO_DEER_P:  # somewhere around the cluster, usually without a deer in view
        a, d = random.uniform(0, 2 * math.pi), random.uniform(30, 150)
        target = centre + [d * math.cos(a), d * math.sin(a), 0]
    else:
        name = random.choice(list(deer))
        target = np.array(deer[name]) + [random.uniform(-0.35, 0.35) * footprint,
                                         random.uniform(-0.35, 0.35) * footprint, 0]
    heading = random.uniform(0, 360)
    h = math.radians(heading)
    ground = altitude / math.tan(math.radians(pitch))
    position = target + [-ground * math.cos(h), -ground * math.sin(h), altitude]
    level = max(k for k, z in enumerate(LEVELS) if z <= min(zoom, OPTICAL_MAX) + 1e-9)
    vfov = 2 * math.degrees(math.atan(SENSOR_W_MM * H / W / (2 * focal)))  # final image (after the crop)
    return {"zoom_ratio": round(zoom, 3), "optical_zoom": round(min(zoom, OPTICAL_MAX), 3),
            "digital_zoom": round(zoom / min(zoom, OPTICAL_MAX), 3), "focal_length_mm": round(focal, 4),
            "level": level, "render_zoom": round(LEVELS[level], 4),
            "crop": round(zoom / LEVELS[level], 4),  # add_gazebo_frames.py crops the centre by this factor
            "render_hfov_deg": round(math.degrees(2 * math.atan(SENSOR_W_MM / (2 * FOCAL_MIN_MM * LEVELS[level]))), 4),
            "position_m": [round(v, 3) for v in position], "aim_point_m": [round(v, 3) for v in target],
            "altitude_above_aim_m": round(altitude, 2), "gimbal_pitch_deg": round(-pitch, 3),
            "heading_deg": round(heading, 2), "slant_range_m": round(distance, 2),
            "horizon_view": horizon_view, "drone_view": drone_view, "sky_in_view": pitch < vfov / 2}


def rig_sdf(level):
    hfov = 2 * math.atan(SENSOR_W_MM / (2 * FOCAL_MIN_MM * LEVELS[level]))
    camera = (f"<camera><horizontal_fov>{hfov:.6f}</horizontal_fov><image><width>{W}</width>"
              f"<height>{H}</height></image><clip><near>0.05</near><far>6000</far></clip>")
    return (f'<sdf version="1.9"><model name="deer_cam_{level}"><static>true</static>'
            f'<pose>{PARK[0]} {PARK[1]} {PARK[2]} 0 0 0</pose><link name="l">'
            f'<sensor name="img" type="camera"><topic>/deer_cam/img{level}</topic><update_rate>2</update_rate>'
            f"<always_on>1</always_on>{camera}</camera></sensor>"
            f'<sensor name="box" type="boundingbox_camera"><topic>/deer_cam/box{level}</topic>'
            f"<update_rate>2</update_rate><always_on>1</always_on>{camera}<box_type>visible_2d</box_type>"
            f"</camera></sensor></link></model></sdf>")


def hexa_sdf(level):
    """Visual-only copy of Keen-Kestrel's zenith_hexa (frame, landing gear, motors, propellers + their blur
    disks): no plugins, sensors, collisions or joints, static. Without the gimbal / camera links: the D-80 sits
    inside them. Mesh paths made absolute (the model folder may not be on the resource path)."""
    tree = ET.parse(HEXA_SDF)
    source = tree.getroot().find("model")
    model = ET.Element("model", name=f"deer_hexa_{level}")
    ET.SubElement(model, "static").text = "true"
    ET.SubElement(model, "pose").text = f"{PARK[0]} {PARK[1]} {PARK[2] - 10} 0 0 0"
    folder = os.path.dirname(HEXA_SDF)
    for link in source.findall("link"):
        if "gimbal" in link.get("name") or "camera" in link.get("name"):
            continue
        new_link = ET.SubElement(model, "link", name=link.get("name"))
        if link.find("pose") is not None:
            new_link.append(copy.deepcopy(link.find("pose")))
        for visual in link.findall("visual"):
            new_link.append(copy.deepcopy(visual))
        for uri in new_link.iter("uri"):
            uri.text = uri.text.replace("model://zenith_hexa", folder)
    return '<sdf version="1.9">' + ET.tostring(model, encoding="unicode") + "</sdf>"


def quat_axis(axis, angle_rad):
    n = math.sqrt(sum(a * a for a in axis)) or 1.0
    s_ = math.sin(angle_rad / 2)
    return (math.cos(angle_rad / 2), axis[0] / n * s_, axis[1] / n * s_, axis[2] / n * s_)


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw)


def quat_rotate(q, v):
    w, x, y, z = quat_mul(quat_mul(q, (0.0, *v)), (q[0], -q[1], -q[2], -q[3]))
    return (x, y, z)


def random_drone(view):
    """The Hexa around the camera: the gimbal keeps the camera still, the body has its own yaw (gimbal yaw =
    camera heading - body heading) and leans into its motion (mostly forward: the front legs dip into the
    view of a camera looking ahead). Returns its pose and the values for the metadata."""
    if view["drone_view"]:
        gimbal_yaw = random.uniform(-DRONE_VIEW_GIMBAL_YAW_DEG, DRONE_VIEW_GIMBAL_YAW_DEG)
        tilt = random.uniform(*DRONE_VIEW_TILT_DEG)
    else:
        gimbal_yaw = 0.0 if random.random() < GIMBAL_YAW_CENTERED_P else random.uniform(-180, 180)
        tilt = random.uniform(*(TILT_HOVER_DEG if random.random() < 0.5 else TILT_FLYING_DEG))
    body_yaw = view["heading_deg"] - gimbal_yaw
    if view["drone_view"] or random.random() < FLY_FORWARD_P:
        tilt_direction = body_yaw + random.uniform(-30, 30)
    else:
        tilt_direction = random.uniform(0, 360)
    lean_axis = (-math.sin(math.radians(tilt_direction)), math.cos(math.radians(tilt_direction)), 0.0)
    q = quat_mul(quat_axis(lean_axis, math.radians(tilt)), quat_axis((0, 0, 1), math.radians(body_yaw)))
    offset = quat_rotate(q, CAMERA_OFFSET_M)  # body origin = camera position - offset (in the tilted body frame)
    body = [c - o for c, o in zip(view["position_m"], offset)]
    return {"gimbal_yaw_deg": round(gimbal_yaw, 2), "body_yaw_deg": round(body_yaw % 360, 2),
            "tilt_deg": round(tilt, 2), "tilt_direction_deg": round(tilt_direction % 360, 2),
            "body_position_m": [round(v, 3) for v in body], "quaternion_wxyz": [round(v, 6) for v in q]}


def quaternion(pitch_rad, yaw_rad):
    """Orientation Rz(yaw) * Ry(pitch) as (w, x, y, z). Camera looks along +x; pitch > 0 looks down."""
    cp, sp, cy, sy = math.cos(pitch_rad / 2), math.sin(pitch_rad / 2), math.cos(yaw_rad / 2), math.sin(yaw_rad / 2)
    return cy * cp, -sy * sp, cy * sp, sy * cp


def teleport(poses):
    """Move several models in one request. poses: {model name: (x, y, z, (w, x, y, z))}."""
    entries = []
    for name, (x, y, z, (w, qx, qy, qz)) in poses.items():
        entries.append(f'pose {{ name: "{name}" position {{ x: {x} y: {y} z: {z} }} '
                       f"orientation {{ w: {w} x: {qx} y: {qy} z: {qz} }} }}")
    reply = gz("service", "-s", f"/world/{args.world}/set_pose_vector", "--reqtype", "gz.msgs.Pose_V",
               "--reptype", "gz.msgs.Boolean", "--timeout", "10000", "--req", " ".join(entries)).stdout
    if "true" not in reply:
        raise SystemExit(f"set_pose_vector failed: {reply.strip()}")


# Sim time (from the world statistics) and the latest message of each sensor topic.
node = Node()
lock = threading.Lock()
sim_time = [0.0]
latest = {}  # topic -> (stamp s, message)


def stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9


def on_stats(msg):
    sim_time[0] = msg.sim_time.sec + msg.sim_time.nsec * 1e-9


def keep(topic):
    def callback(msg):
        with lock:
            latest[topic] = (stamp(msg), msg)
    return callback


node.subscribe(WorldStatistics, f"/world/{args.world}/stats", on_stats)
for level in range(len(LEVELS)):
    node.subscribe(GzImage, f"/deer_cam/img{level}", keep(f"img{level}"))
    node.subscribe(AnnotatedAxisAligned2DBox_V, f"/deer_cam/box{level}", keep(f"box{level}"))
while sim_time[0] == 0.0:
    time.sleep(0.1)

# The rig: created once, only moved afterwards. One file per camera: the server reads the file AFTER the
# create call returns, so a single reused file would make every create load the last camera written.
# Each camera has its own Hexa, moved with it.
for level in range(len(LEVELS)):
    for kind, sdf in (("cam", rig_sdf(level)), ("hexa", hexa_sdf(level))):
        sdf_file = f"/tmp/{args.prefix}deer_{kind}_{level}.sdf"
        with open(sdf_file, "w") as f:
            f.write(sdf)
        reply = gz("service", "-s", f"/world/{args.world}/create", "--reqtype", "gz.msgs.EntityFactory",
                   "--reptype", "gz.msgs.Boolean", "--timeout", "10000", "--req", f'sdf_filename: "{sdf_file}"').stdout
        if "true" not in reply:
            raise SystemExit(f"could not create {kind} level {level} (see the gz server log): {reply.strip()}")
for _ in range(60):  # creation is asynchronous: wait until all the models exist before moving them
    listed = gz("model", "--list").stdout
    if all(f"deer_{kind}_{level}" in listed for level in range(len(LEVELS)) for kind in ("cam", "hexa")):
        break
    time.sleep(1)
else:
    raise SystemExit("the camera rig did not appear in the world (see the gz server log)")

saved, batch_index, pending, start, timeouts = 0, 0, [], time.time(), 0
while saved < args.frames:
    # One view per level: views whose level is taken wait for the next batch (keeps the zoom distribution).
    views, tries = {}, 0
    for view in list(pending):
        if view["level"] not in views:
            views[view["level"]] = view
            pending.remove(view)
    while len(views) < min(len(LEVELS), args.frames - saved) and tries < 40:
        view = random_view()
        tries += 1
        if view["level"] in views:
            pending.append(view)
        else:
            views[view["level"]] = view
    poses = {}
    for level, v in views.items():
        v["drone"] = random_drone(v)
        poses[f"deer_cam_{level}"] = (*v["position_m"], quaternion(math.radians(-v["gimbal_pitch_deg"]),
                                                                    math.radians(v["heading_deg"])))
        poses[f"deer_hexa_{level}"] = (*v["drone"]["body_position_m"], v["drone"]["quaternion_wxyz"])
    for level in set(range(len(LEVELS))) - set(views):  # unused this batch: out of every other camera's view
        poses[f"deer_cam_{level}"] = (*PARK, (1.0, 0.0, 0.0, 0.0))
        poses[f"deer_hexa_{level}"] = (PARK[0], PARK[1], PARK[2] - 10, (1.0, 0.0, 0.0, 0.0))
    teleport(poses)
    t_move = sim_time[0]
    if batch_index == 0:
        time.sleep(6)  # first batch: let the terrain textures finish loading (wall time)
    wanted = [f"{kind}{level}" for level in views for kind in ("img", "box")]
    deadline = time.time() + 120
    while True:
        threshold = t_move + SETTLE_S + (6 if batch_index == 0 else 0)
        with lock:
            ready = all(t in latest and latest[t][0] >= threshold for t in wanted)
            frames = {t: latest[t][1] for t in wanted} if ready else None
        if ready or time.time() > deadline:
            break
        time.sleep(0.05)
    batch_index += 1
    if frames is None:
        timeouts += 1
        print(f"batch {batch_index}: timeout, cameras did not all render, skipped", flush=True)
        if timeouts >= 3:  # the gz server died or hangs: stop with an error instead of waiting forever
            raise SystemExit("3 timeouts in a row: gz server not rendering (see its log), worker stopped")
        continue
    timeouts = 0

    deer_counts = []
    for level, view in views.items():
        image, boxes_msg = frames[f"img{level}"], frames[f"box{level}"]
        boxes = []
        for b in boxes_msg.annotated_box:
            x0, y0, x1, y1 = b.box.min_corner.x, b.box.min_corner.y, b.box.max_corner.x, b.box.max_corner.y
            if x1 - x0 >= 2 and y1 - y0 >= 2:
                boxes.append({"label": int(b.label), "bbox_xyxy_px": [round(v, 1) for v in (x0, y0, x1, y1)]})
        frame = f"{args.prefix}{saved:06d}"
        Image.frombytes("RGB", (image.width, image.height), image.data).save(
            os.path.join(args.out, frame + ".jpg"), quality=97)
        meta = {"frame": frame, "width_px": image.width, "height_px": image.height, "sim_stamp_s": stamp(image),
                "camera": view, "deer_boxes": sum(b["label"] in DEER_LABELS for b in boxes), "boxes": boxes}
        with open(os.path.join(args.out, frame + ".json"), "w") as f:
            json.dump(meta, f, indent=1)
        deer_counts.append(meta["deer_boxes"])
        saved += 1
        if saved >= args.frames:
            break
    print(f"[{saved}/{args.frames}] {saved / (time.time() - start):.2f} frames/s, last batch deer boxes {deer_counts}",
          flush=True)
print(f"done: {saved} frames in {args.out}", flush=True)
