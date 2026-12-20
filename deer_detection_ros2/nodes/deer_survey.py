"""ROS 2 node: human-in-the-loop deer survey for AEAC Task 1. The operator clicks the deer, the node does the rest.

Window "Deer survey" (the drone camera):
    left click        a deer: its ground position is computed and added to the survey. A click close to a
                      deer already counted (its marker, or < merge_radius m on the ground) adds a sighting to
                      that deer instead of creating a new one, so the same deer seen from several places is
                      counted once.
    Ctrl/Shift+click  always a NEW deer (two deer standing closer than merge_radius)
    right click       select a deer (its marker) without adding a sighting
    SPACE             freeze / unfreeze the video (click calmly on a still frame: its telemetry is kept)
    ENTER             type the selected deer's tag (2 characters), ENTER to confirm, ESC to cancel
    A                 describe the selected deer's anomaly ("deer wearing hat"), ENTER to confirm
    U                 undo the last click       X  delete the selected deer
    Y                 show / hide the YOLO suggestions (/deer/detections, if the detector runs)
    [ ]               flat ground: lower / raise it by 0.5 m (no effect with terrain tiles)
    R                 write the report: <output_dir>/<team>_task1_survey.txt
    Shift+Q           quit (the survey is saved after every change and reloaded at the next start)
Window "Survey map": the deer seen from above, 10 m clusters, the drone and what the camera sees.
Click a deer there to select it; right-click it for a menu with one item, "Delete deer #N".

YOLO boxes (if the detector runs): orange = a deer not counted yet, click it to count it (the box turns
green); green = counted, clicking it again does nothing (only selects it for ENTER / A). A counted deer is
drawn as its green box when YOLO boxes it in the frame, as a circle otherwise. Nothing reaches the report
without a click.

Inputs: /camera/image (sensor_msgs/Image), /drone/telemetry (std_msgs/String JSON from drone_teleop.py:
position, attitude, camera heading/pitch/roll, zoom), /deer/detections (vision_msgs/Detection2DArray, optional).
Each frame keeps the telemetry received with it, so a frozen frame is geolocated with its own pose.

Parameters (--ros-args -p name:=value): image_topic, team, output_dir, hfov_deg, terrain_site, ground_z,
click_height, merge_radius, snap_px, cluster_distance, zoom_settle_s, resume, show_yolo.
"""

import json
import math
from collections import OrderedDict, deque
import os
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String
from vision_msgs.msg import Detection2DArray

from geolocate import (Camera, FlatGround, TerrainTiles, clusters, latlon_to_en, pixel_to_ground,
                       report_text)

VIDEO, MAP = "Deer survey", "Survey map"
MAP_SIZE = 600   # px: fits beside the 1280 px video on a 1920 px screen
FONT = cv2.FONT_HERSHEY_SIMPLEX
# One color per cluster on the map (BGR), reused when there are more clusters.
CLUSTER_COLORS = [(80, 200, 255), (255, 160, 60), (120, 255, 120), (255, 90, 220), (90, 120, 255),
                  (255, 255, 90), (200, 160, 255), (60, 220, 180)]
HELP = ("click deer | Ctrl+click new | right-click select | SPACE freeze | ENTER tag | A anomaly | "
        "U undo | X delete | Y yolo | R report | Shift+Q quit")


def image_to_bgr(msg: Image) -> np.ndarray:
    """sensor_msgs/Image -> OpenCV BGR array (same as deer_detector.py, without cv_bridge)."""
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}[msg.encoding]
    array = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * channels]
    array = array.reshape(msg.height, msg.width, channels)
    conversions = {"rgb8": cv2.COLOR_RGB2BGR, "rgba8": cv2.COLOR_RGBA2BGR,
                   "bgra8": cv2.COLOR_BGRA2BGR, "mono8": cv2.COLOR_GRAY2BGR}
    return cv2.cvtColor(array, conversions[msg.encoding]) if msg.encoding in conversions else array.copy()


def text(img, s, org, scale=0.5, color=(255, 255, 255), thickness=1):
    """Text with a dark outline, readable on any background."""
    cv2.putText(img, s, org, FONT, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, color, thickness, cv2.LINE_AA)


class DeerSurvey(Node):
    def __init__(self):
        super().__init__("deer_survey")
        self.declare_parameter("image_topic", "/camera/image")
        self.declare_parameter("team", "zenith")            # report file: <team>_task1_survey.txt
        self.declare_parameter("output_dir", "/survey")     # report + survey_session.json
        self.declare_parameter("hfov_deg", 61.3)            # D-80 AI horizontal field of view at zoom 1
        self.declare_parameter("terrain_site", "")          # Keen-Kestrel worlds/<site> dir; "" = flat ground
        self.declare_parameter("ground_z", 0.0)             # flat ground, m above home
        self.declare_parameter("click_height", 0.7)         # m: a click / YOLO box center is on the deer's body
        self.declare_parameter("merge_radius", 2.5)         # m: a click this close to a deer = same deer
        self.declare_parameter("snap_px", 25)               # px: a click this close to a marker = that deer
        self.declare_parameter("cluster_distance", 10.0)    # m (CONOPS: 10 m clusters)
        self.declare_parameter("zoom_settle_s", 4.0)        # s: Gazebo / the D-80 zoom is still moving
        self.declare_parameter("resume", True)              # reload the saved survey at start
        self.declare_parameter("image_latency_s", 0.0)      # s: how much older an image is than its arrival
        self.declare_parameter("show_yolo", True)
        p = lambda name: self.get_parameter(name).value
        self.team, self.hfov = p("team"), p("hfov_deg")
        self.merge_radius, self.snap_px, self.cluster_distance = p("merge_radius"), p("snap_px"), p("cluster_distance")
        self.zoom_settle_s, self.show_yolo = p("zoom_settle_s"), p("show_yolo")
        self.click_height, self.image_latency = p("click_height"), p("image_latency_s")
        self.output_dir = Path(p("output_dir"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.session_path = self.output_dir / "survey_session.json"

        # Survey state (saved in survey_session.json after every change).
        self.origin = None          # (lat0, lon0) of the local frame
        self.deer = []              # dicts: id, sightings [[x, y, z], ...], tag, note
        self.next_id = 1
        self.history = []           # deer id of each sighting, in click order (for undo)
        self.ground_z = p("ground_z")
        if p("resume") and self.session_path.exists():
            self.load()

        # Ground model. With Keen-Kestrel terrain tiles the origin must be the sim's world origin (= home).
        self.terrain = None
        if p("terrain_site") and p("terrain_site") != "none":
            try:
                self.terrain = TerrainTiles(p("terrain_site"))
                if self.origin is not None and math.dist(self.origin, self.terrain.origin) > 1e-6:
                    self.get_logger().warn("saved survey has another origin than the terrain: positions shift")
                self.origin = self.terrain.origin
                self.get_logger().info(f"terrain tiles of {self.terrain.name}, origin {self.origin}")
            except (OSError, KeyError, ValueError) as error:
                self.get_logger().warn(f"no terrain ({error}): flat ground at {self.ground_z:+.1f} m")

        # Video: the newest frame (live) and the one on screen (= the newest unless frozen).
        self.telemetry = None       # latest /drone/telemetry dict
        self.telemetry_log = deque(maxlen=300)   # last ~6 s of telemetry, to find the pose of each image
        self.live = None            # (image, telemetry, stamp key)
        self.shown = None
        self.frames = OrderedDict() # stamp key -> frame, last ~1 s: the frame a late YOLO result belongs to
        self.last_detection_time = 0.0
        self.frozen = False
        self.detections = {}        # stamp key -> [(x0, y0, x1, y1, score)], last ~50 frames
        self.selected = None        # deer id
        self.entry = None           # text being typed: {"field": "tag"|"note", "id": deer id, "text": str}
        self.message, self.message_time = "", 0.0
        self.map_view = None        # (center x, center y, pixels per meter) of the last map drawn
        self.map_menu = None        # right-click menu on the map: (deer id, x, y of its top-left corner)

        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(Image, p("image_topic"), self.on_image, qos)
        self.create_subscription(String, "/drone/telemetry", self.on_telemetry, 10)
        self.create_subscription(Detection2DArray, "/deer/detections", self.on_detections, 10)

        # WINDOW_GUI_NORMAL: without it, OpenCV's Qt backend adds a toolbar and its own right-click menu
        # (zoom, save image, properties...) over our right-click actions.
        cv2.namedWindow(VIDEO, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
        cv2.resizeWindow(VIDEO, 1280, 720)
        cv2.namedWindow(MAP, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
        cv2.moveWindow(VIDEO, 0, 0)
        cv2.moveWindow(MAP, 1290, 0)   # beside the video: both open at the same place otherwise
        cv2.setMouseCallback(VIDEO, self.on_video_mouse)
        cv2.setMouseCallback(MAP, self.on_map_mouse)
        # Keys are polled at 100 Hz, apart from the drawing (30 Hz): OpenCV keeps only the LAST key pressed
        # between two waitKey calls, so a slow redraw would drop letters while typing a description.
        self.create_timer(1 / 100, self.poll_keys)
        self.create_timer(1 / 30, self.refresh)
        self.say(f"{len(self.deer)} deer loaded from {self.session_path}" if self.deer else "click on a deer to count it")

    # ---------------------------------------------------------------- inputs
    def on_telemetry(self, msg: String):
        self.telemetry = json.loads(msg.data)
        self.telemetry_log.append(self.telemetry)
        if self.origin is None:   # no terrain, new survey: the first position is the origin
            self.origin = (self.telemetry["lat"], self.telemetry["lon"])
            self.save()

    def telemetry_at(self, t):
        """Pose at host time t, interpolated between the two telemetry messages around it (a moving drone
        changes a lot in the 20 ms between two messages: taking the last one puts markers behind the video)."""
        log = self.telemetry_log
        if not log:
            return None
        if t >= log[-1]["time"]:   # newer than the last message: carry it on at its velocity (< ~20 ms)
            before, after, k = log[-1], log[-1], 0.0
        elif t <= log[0]["time"]:
            return log[0]
        else:
            i = len(log) - 1
            while log[i - 1]["time"] > t:
                i -= 1
            before, after = log[i - 1], log[i]
            k = (t - before["time"]) / max(after["time"] - before["time"], 1e-6)
        tel = dict(after)
        for key in ("lat", "lon", "alt_rel", "cam_pitch", "cam_roll", "drone_roll", "drone_pitch"):
            tel[key] = before[key] + k * (after[key] - before[key])
        for key in ("cam_heading", "drone_yaw"):   # angles: interpolate across 360 -> 0 the short way
            tel[key] = (before[key] + k * ((after[key] - before[key] + 180) % 360 - 180)) % 360
        dt = t - after["time"]
        if dt > 0:   # extrapolation: position at the drone's velocity
            tel["lat"] += math.degrees(dt * after.get("vn", 0) / 6378137.0)
            tel["lon"] += math.degrees(dt * after.get("ve", 0) / (6378137.0 * math.cos(math.radians(tel["lat"]))))
            tel["alt_rel"] -= dt * after.get("vd", 0)
        tel["time"] = t
        return tel

    def on_image(self, msg: Image):
        stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        # The image's pose: the telemetry at the time the image was taken (arrival - latency).
        self.live = (image_to_bgr(msg), self.telemetry_at(time.time() - self.image_latency), stamp)
        self.frames[stamp] = self.live
        while len(self.frames) > 30:
            self.frames.popitem(last=False)
        if not self.frozen and not self.yolo_running():
            self.shown = self.live

    def yolo_running(self):
        return self.show_yolo and time.time() - self.last_detection_time < 1.0

    def on_detections(self, msg: Detection2DArray):
        boxes = []
        for d in msg.detections:
            cx, cy, w, h = d.bbox.center.position.x, d.bbox.center.position.y, d.bbox.size_x, d.bbox.size_y
            score = d.results[0].hypothesis.score if d.results else 0.0
            boxes.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, score))
        stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        self.detections[stamp] = boxes
        self.last_detection_time = time.time()
        while len(self.detections) > 50:
            self.detections.pop(next(iter(self.detections)))   # dicts keep insertion order: oldest first
        # With YOLO on, show the frame these boxes come from (a few tens of ms old), not the newest one:
        # boxes drawn on a newer frame trail behind the deer when the drone moves.
        if not self.frozen and self.show_yolo and stamp in self.frames:
            self.shown = self.frames[stamp]

    # ---------------------------------------------------------------- geometry
    def ground(self):
        return self.terrain if self.terrain is not None else FlatGround(self.ground_z)

    def camera(self, frame):
        """Camera of a frame (image, telemetry, stamp), or (None, reason)."""
        image, tel, _ = frame
        if tel is None or self.origin is None:
            return None, "no /drone/telemetry (is drone_teleop running?)"
        east, north = latlon_to_en(tel["lat"], tel["lon"], *self.origin)
        h, w = image.shape[:2]
        cam = Camera((east, north, tel["alt_rel"]), tel["cam_heading"], tel["cam_pitch"], tel["cam_roll"],
                     w, h, self.hfov, tel["zoom"])
        return cam, ""

    def deer_position(self, d):
        """Mean of the sightings: a ground point under the deer."""
        return np.mean(d["sightings"], axis=0)

    def marker(self, cam, d):
        """Pixel of a deer's body (click_height above its ground point), or None if behind the camera."""
        return cam.project(self.deer_position(d) + (0, 0, self.click_height))

    def boxes_shown(self):
        """YOLO boxes of the frame on screen (only that frame's own boxes)."""
        if not self.show_yolo or self.shown is None:
            return []
        return self.detections.get(self.shown[2], [])

    @staticmethod
    def box_anchor(box):
        """Pixel to geolocate for a YOLO box: its center, on the deer's body like an operator's click."""
        x0, y0, x1, y1 = box[:4]
        return (x0 + x1) / 2, (y0 + y1) / 2

    def match_boxes(self, cam, boxes):
        """Pair the YOLO boxes of a frame with counted deer: [(box, deer or None)], each deer in one box at most.

        A box holds a deer when the deer's marker falls inside it, or when the box's ground point is within
        merge_radius of the deer (the deer seen again from elsewhere, with a few meters of geolocation error).
        Closest pairs first, one to one, so two deer standing close don't both turn green from one click."""
        ground = self.ground()
        pairs = []   # (ground distance, box index, deer)
        for i, box in enumerate(boxes):
            point = pixel_to_ground(cam, *self.box_anchor(box), ground, self.click_height)
            for d in self.deer:
                uv = self.marker(cam, d)
                inside = uv is not None and box[0] <= uv[0] <= box[2] and box[1] <= uv[1] <= box[3]
                dist = math.dist(self.deer_position(d)[:2], point[:2]) if point is not None else math.inf
                if inside or dist < self.merge_radius:
                    pairs.append((dist, i, d))
        matched, used = {}, set()
        for dist, i, d in sorted(pairs, key=lambda pair: pair[0]):
            if i not in matched and d["id"] not in used:
                matched[i] = d
                used.add(d["id"])
        return [(box, matched.get(i)) for i, box in enumerate(boxes)]

    # ---------------------------------------------------------------- survey edits
    def find(self, deer_id):
        return next((d for d in self.deer if d["id"] == deer_id), None)

    def deer_near_pixel(self, cam, u, v, max_px):
        """Deer whose marker is closest to (u, v) on the image, within max_px; else None."""
        best, best_dist = None, max_px
        for d in self.deer:
            uv = self.marker(cam, d)
            if uv is not None and math.dist(uv, (u, v)) < best_dist:
                best, best_dist = d, math.dist(uv, (u, v))
        return best

    def add_sighting(self, u, v, force_new):
        if self.shown is None:
            return self.say("no image yet")
        cam, why = self.camera(self.shown)
        if cam is None:
            return self.say(why)
        tel = self.shown[1]
        if tel["time"] - tel["zoom_time"] < self.zoom_settle_s:
            return self.say("zoom still moving: wait a few seconds")
        # A click inside a YOLO box: green (deer already counted) = nothing to do, it is only selected for
        # ENTER / A; orange = a new deer, at the box's center (more precise than the click).
        in_box = False
        for box, deer in self.match_boxes(cam, self.boxes_shown()):
            if box[0] <= u <= box[2] and box[1] <= v <= box[3]:
                if deer is not None and not force_new:
                    self.selected = deer["id"]
                    return self.say(f"deer #{deer['id']} already counted")
                u, v = self.box_anchor(box)
                in_box = True
                break
        point = pixel_to_ground(cam, u, v, self.ground(), self.click_height)
        if point is None:
            return self.say("this pixel does not hit the ground (above the horizon?)")
        target = None
        if not force_new and not in_box:   # an orange box matched no deer: it is a new one
            target = self.deer_near_pixel(cam, u, v, self.snap_px)
            if target is None:   # not on a marker: same deer if close enough on the ground
                near = [(math.dist(self.deer_position(d)[:2], point[:2]), d) for d in self.deer]
                near = [(dist, d) for dist, d in near if dist < self.merge_radius]
                target = min(near, key=lambda pair: pair[0])[1] if near else None
        if target is None:
            target = {"id": self.next_id, "sightings": [], "tag": "", "note": ""}
            self.next_id += 1
            self.deer.append(target)
            self.say(f"NEW deer #{target['id']} at E{point[0]:.1f} N{point[1]:.1f}  ({len(self.deer)} deer)")
        else:
            moved = math.dist(self.deer_position(target)[:2], point[:2])
            self.say(f"deer #{target['id']} seen again ({moved:.1f} m from its position)"
                     + ("  - Ctrl+click if it is another deer" if moved > 1 else ""))
        target["sightings"].append([round(float(c), 3) for c in point])
        self.history.append(target["id"])
        self.selected = target["id"]
        self.save()

    def undo(self):
        while self.history:
            d = self.find(self.history.pop())
            if d is None:   # deleted since
                continue
            d["sightings"].pop()
            if not d["sightings"]:
                self.deer.remove(d)
                self.say(f"undo: deer #{d['id']} removed")
            else:
                self.say(f"undo: last sighting of deer #{d['id']} removed")
            self.save()
            return
        self.say("nothing to undo")

    def delete_selected(self):
        d = self.find(self.selected)
        if d is None:
            return self.say("select a deer first (right click)")
        self.deer.remove(d)
        self.selected = None
        self.say(f"deer #{d['id']} deleted")
        self.save()

    def write_report(self):
        report = report_text(self.report_deer(), self.cluster_distance)
        path = self.output_dir / f"{self.team}_task1_survey.txt"
        path.write_text(report)
        os.chmod(path, 0o666)   # the container runs as root: let the user edit / delete it
        self.get_logger().info(f"report written to {path}:\n{report}")
        self.say(f"report written: {path.name}")

    def report_deer(self):
        out = []
        for d in self.deer:
            x, y, _ = self.deer_position(d)
            out.append({"x": x, "y": y, "tag": d["tag"], "note": d["note"]})
        return out

    # ---------------------------------------------------------------- save / load
    def save(self):
        """Saved after every change: a crash or a restart loses nothing (atomic: write then rename)."""
        data = {"origin": self.origin, "ground_z": self.ground_z, "next_id": self.next_id,
                "history": self.history, "deer": self.deer, "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
        tmp = self.session_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1))
        os.chmod(tmp, 0o666)
        tmp.replace(self.session_path)

    def load(self):
        data = json.loads(self.session_path.read_text())
        self.origin = tuple(data["origin"]) if data["origin"] else None
        self.ground_z, self.next_id = data["ground_z"], data["next_id"]
        self.history, self.deer = data["history"], data["deer"]

    # ---------------------------------------------------------------- mouse / keys
    def on_video_mouse(self, event, x, y, flags, _):
        if self.entry is not None:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            self.add_sighting(x, y, force_new=bool(flags & (cv2.EVENT_FLAG_CTRLKEY | cv2.EVENT_FLAG_SHIFTKEY)))
        elif event == cv2.EVENT_RBUTTONDOWN and self.shown is not None:
            cam, _ = self.camera(self.shown)
            d = self.deer_near_pixel(cam, x, y, 40) if cam is not None else None
            self.selected = d["id"] if d else None

    MENU_W, MENU_H = 170, 28   # px, the map's right-click menu (one item)

    def deer_near_map(self, x, y, max_px=15):
        """Deer whose dot on the map is closest to (x, y), within max_px; else None."""
        cx, cy, scale = self.map_view
        best, best_dist = None, max_px
        for d in self.deer:
            px, py = self.map_xy(self.deer_position(d), cx, cy, scale)
            if math.dist((px, py), (x, y)) < best_dist:
                best, best_dist = d, math.dist((px, py), (x, y))
        return best

    def on_map_mouse(self, event, x, y, flags, _):
        if self.map_view is None or self.entry is not None:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            menu = self.map_menu
            self.map_menu = None
            if menu is not None:   # a menu is open: its item deletes, a click anywhere else closes it
                deer_id, mx, my = menu
                if mx <= x <= mx + self.MENU_W and my <= y <= my + self.MENU_H:
                    self.selected = deer_id
                    self.delete_selected()
                return
            d = self.deer_near_map(x, y)
            self.selected = d["id"] if d else None
        elif event == cv2.EVENT_RBUTTONDOWN:
            d = self.deer_near_map(x, y)
            if d is None:
                self.map_menu = None
                return
            self.selected = d["id"]
            # Open the menu at the click, kept inside the map.
            self.map_menu = (d["id"], min(x, MAP_SIZE - self.MENU_W), min(y, MAP_SIZE - self.MENU_H))

    def on_key(self, key):
        if self.entry is not None:
            return self.on_entry_key(key)
        k = chr(key) if 32 <= key < 127 else "\x00"   # not "": "" is "in" every string
        if k == " ":
            self.frozen = not self.frozen
            if not self.frozen:
                self.shown = self.live
            self.say("FROZEN: click calmly, SPACE to resume" if self.frozen else "live")
        elif key in (13, 10) or k in "aA":
            if self.find(self.selected) is None:
                return self.say("select a deer first (click or right click it)")
            field = "tag" if key in (13, 10) else "note"
            self.entry = {"field": field, "id": self.selected, "text": self.find(self.selected)[field]}
        elif k in "uU":
            self.undo()
        elif k in "xX":
            self.delete_selected()
        elif k in "yY":
            self.show_yolo = not self.show_yolo
        elif k in "rR":
            self.write_report()
        elif k in "[]":
            if self.terrain is not None:
                return self.say("terrain tiles in use: ground height comes from them")
            self.ground_z += 0.5 if k == "]" else -0.5
            self.say(f"flat ground at {self.ground_z:+.1f} m from home (new clicks only)")
            self.save()
        elif key == 27:
            self.selected, self.map_menu = None, None
        elif k == "Q":
            raise KeyboardInterrupt

    def on_entry_key(self, key):
        e = self.entry
        if key == 27:
            self.entry = None
        elif key in (13, 10):
            d = self.find(e["id"])
            if d is not None:
                d[e["field"]] = e["text"].strip()
                self.say(f"deer #{d['id']} {e['field']}: {d[e['field']] or '(none)'}")
                self.save()
            self.entry = None
        elif key == 8:
            e["text"] = e["text"][:-1]
        elif 32 <= key < 127:
            c = chr(key)
            if e["field"] == "tag":   # 2 capital letters / digits (CONOPS 5.2.3 item 7)
                if c.isalnum() and len(e["text"]) < 2:
                    e["text"] += c.upper()
            elif len(e["text"]) < 80:
                e["text"] += c

    def say(self, message):
        self.message, self.message_time = message, time.time()
        self.get_logger().info(message)

    # ---------------------------------------------------------------- drawing
    def poll_keys(self):
        key = cv2.waitKey(1)   # also runs the window events (mouse callbacks)
        if key != -1:
            self.on_key(key & 0xFF)

    def refresh(self):
        cv2.imshow(VIDEO, self.draw_video())
        cv2.imshow(MAP, self.draw_map())

    def draw_video(self):
        if self.shown is None:
            img = np.zeros((720, 1280, 3), np.uint8)
            text(img, "Waiting for /camera/image ...", (40, 360), 0.9)
            return img
        img = self.shown[0].copy()
        cam, why = self.camera(self.shown)
        if cam is not None:
            # YOLO boxes: green = a counted deer (its label, no circle), orange = not counted yet (click it).
            in_a_box = set()
            for box, d in self.match_boxes(cam, self.boxes_shown()):
                p0, p1 = (int(box[0]), int(box[1])), (int(box[2]), int(box[3]))
                if d is None:
                    cv2.rectangle(img, p0, p1, (0, 140, 255), 2)
                    text(img, f"new? {box[4]:.2f}", (p0[0], max(14, p0[1] - 4)), 0.45, (0, 140, 255))
                    continue
                in_a_box.add(d["id"])
                selected = d["id"] == self.selected   # always green; selected = thicker, with a ">"
                cv2.rectangle(img, p0, p1, (0, 255, 0), 4 if selected else 2)
                label = (">" if selected else "") + f"#{d['id']}" + (f" {d['tag']}" if d["tag"] else "") \
                    + (" !" if d["note"] else "")
                text(img, label, (p0[0], max(14, p0[1] - 4)), 0.55, (0, 255, 0))
            # Counted deer without a box in this frame (YOLO missed them or is off): a circle.
            for d in self.deer:
                if d["id"] in in_a_box:
                    continue
                uv = self.marker(cam, d)
                if uv is None or not (-50 < uv[0] < img.shape[1] + 50 and -50 < uv[1] < img.shape[0] + 50):
                    continue
                u, v = int(uv[0]), int(uv[1])
                selected = d["id"] == self.selected
                color = (255, 255, 0) if selected else (0, 255, 0)
                cv2.circle(img, (u, v), 14 if selected else 10, color, 3 if selected else 2)
                label = f"#{d['id']}" + (f" {d['tag']}" if d["tag"] else "") + (" !" if d["note"] else "")
                text(img, label, (u + 14, v - 10), 0.55, color)
        # Top status bar.
        tel = self.shown[1]
        cv2.rectangle(img, (0, 0), (img.shape[1], 50), (0, 0, 0), -1)
        if tel is not None:
            status = (f"{'FROZEN' if self.frozen else 'LIVE'} | alt {tel['alt_rel']:5.1f} m | cam hdg "
                      f"{tel['cam_heading']:5.1f} pitch {tel['cam_pitch']:+5.1f} ({tel['gimbal_source']}) | zoom "
                      f"{tel['zoom']:.1f}x | ground "
                      + (f"terrain {self.terrain.name}" if self.terrain else f"flat {self.ground_z:+.1f} m"))
            if tel["time"] - tel["zoom_time"] < self.zoom_settle_s:
                status += " | ZOOM MOVING"
        else:
            status = why
        text(img, status, (8, 18), 0.5, (0, 140, 255) if self.frozen else (255, 255, 255))
        groups = clusters([self.deer_position(d) for d in self.deer], self.cluster_distance)
        tags = [d["tag"] for d in self.deer if d["tag"]]
        summary = (f"{len(self.deer)} deer, clusters {[len(g) for g in groups]}, tags {tags}"
                   + (f"   |   {self.message}" if time.time() - self.message_time < 8 else ""))
        text(img, summary, (8, 42), 0.5, (0, 255, 255))
        # Bottom: help, or the text being typed.
        h = img.shape[0]
        cv2.rectangle(img, (0, h - 26), (img.shape[1], h), (0, 0, 0), -1)
        if self.entry is not None:
            what = "TAG (2 characters)" if self.entry["field"] == "tag" else "ANOMALY description"
            cv2.rectangle(img, (0, h - 70), (img.shape[1], h), (60, 0, 0), -1)
            text(img, f"Deer #{self.entry['id']} {what}: {self.entry['text']}_", (12, h - 38), 0.8, (255, 255, 0), 2)
            text(img, "ENTER confirm   ESC cancel   BACKSPACE erase", (12, h - 10), 0.5)
        else:
            text(img, HELP, (8, h - 9), 0.45, (220, 220, 220))
        cv2.circle(img, (img.shape[1] // 2, img.shape[0] // 2), 3, (255, 255, 255), 1)   # image center
        return img

    @staticmethod
    def map_xy(point, cx, cy, scale):
        """World (x East, y North) -> map pixel (North up)."""
        return int(MAP_SIZE / 2 + (point[0] - cx) * scale), int(MAP_SIZE / 2 - (point[1] - cy) * scale)

    def draw_map(self):
        img = np.full((MAP_SIZE + 110, MAP_SIZE, 3), 25, np.uint8)
        positions = [self.deer_position(d) for d in self.deer]
        drone, footprint = None, []
        frame = self.live if self.live is not None else self.shown
        if frame is not None and frame[1] is not None and self.origin is not None:
            cam, _ = self.camera(frame)
            drone = cam.position
            ground = self.ground()
            w, h = cam.width, cam.height
            for u, v in [(0, 0), (w, 0), (w, h), (0, h)]:   # image corners on the ground
                g = pixel_to_ground(cam, u, v, ground)
                if g is None or math.dist(g[:2], drone[:2]) > 400:   # above the horizon: cut at 400 m
                    ray = cam.ray(u, v)
                    flat = ray[:2] / (np.linalg.norm(ray[:2]) or 1)
                    g = (drone[0] + 400 * flat[0], drone[1] + 400 * flat[1])
                footprint.append(g[:2])
        # Fit the deer and the drone (the camera footprint too when there is no deer yet), at least 60 m wide.
        # Not the footprint with deer: its far side reaches 400 m and would shrink the deer to dots.
        pts = [p[:2] for p in positions] + ([drone[:2]] if drone is not None else [])
        if not positions:
            pts += footprint
        pts = pts or [(0, 0)]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        span = max(60.0, max(xs) - min(xs) + 30, max(ys) - min(ys) + 30)
        scale = MAP_SIZE / span
        self.map_view = (cx, cy, scale)
        # 10 m grid.
        for k in range(int((cx - span) // 10), int((cx + span) // 10) + 1):
            x = self.map_xy((k * 10, 0), cx, cy, scale)[0]
            cv2.line(img, (x, 0), (x, MAP_SIZE), (45, 45, 45), 1)
        for k in range(int((cy - span) // 10), int((cy + span) // 10) + 1):
            y = self.map_xy((0, k * 10), cx, cy, scale)[1]
            cv2.line(img, (0, y), (MAP_SIZE, y), (45, 45, 45), 1)
        # Camera footprint and drone.
        if footprint:
            poly = np.array([self.map_xy(p, cx, cy, scale) for p in footprint], np.int32)
            cv2.polylines(img, [poly], True, (120, 120, 120), 1)
        if drone is not None:
            heading = math.radians(frame[1]["drone_yaw"])
            tip = (drone[0] + 6 / scale * 3 * math.sin(heading), drone[1] + 6 / scale * 3 * math.cos(heading))
            dx, dy = self.map_xy(drone, cx, cy, scale)
            cv2.circle(img, (dx, dy), 6, (255, 255, 255), 2)
            cv2.line(img, (dx, dy), self.map_xy(tip, cx, cy, scale), (255, 255, 255), 2)
        # Deer, colored by cluster; 5 m circles (half the 10 m link): touching circles = same cluster.
        for n, group in enumerate(clusters(positions, self.cluster_distance)):
            color = CLUSTER_COLORS[n % len(CLUSTER_COLORS)]
            for i in group:
                d, (x, y) = self.deer[i], self.map_xy(positions[i], cx, cy, scale)
                cv2.circle(img, (x, y), max(2, int(self.cluster_distance / 2 * scale)), color, 1)
                cv2.circle(img, (x, y), 5, color, -1)
                if d["id"] == self.selected:
                    cv2.circle(img, (x, y), 10, (255, 255, 0), 2)
                text(img, f"#{d['id']}" + (f" {d['tag']}" if d["tag"] else "") + (" !" if d["note"] else ""),
                     (x + 8, y - 6), 0.45, color)
        text(img, f"10 m grid   {span:.0f} m wide   North up", (8, 18), 0.45, (160, 160, 160))
        # Report preview under the map.
        cv2.rectangle(img, (0, MAP_SIZE), (MAP_SIZE, MAP_SIZE + 110), (0, 0, 0), -1)
        for i, line in enumerate(report_text(self.report_deer(), self.cluster_distance).splitlines()):
            text(img, line[:80], (8, MAP_SIZE + 24 + 22 * i), 0.45, (230, 230, 230))
        d = self.find(self.selected)
        if d is not None:
            x, y, _ = self.deer_position(d)
            text(img, f"selected #{d['id']}: E{x:.1f} N{y:.1f}, {len(d['sightings'])} sighting(s), "
                 f"tag '{d['tag']}', note '{d['note']}'"[:80], (8, MAP_SIZE + 96), 0.45, (255, 255, 0))
        if self.map_menu is not None and self.find(self.map_menu[0]) is not None:
            deer_id, mx, my = self.map_menu
            cv2.rectangle(img, (mx, my), (mx + self.MENU_W, my + self.MENU_H), (40, 40, 40), -1)
            cv2.rectangle(img, (mx, my), (mx + self.MENU_W, my + self.MENU_H), (0, 0, 255), 1)
            text(img, f"Delete deer #{deer_id}", (mx + 10, my + 19), 0.5, (90, 90, 255))
        return img


def main():
    rclpy.init()
    node = DeerSurvey()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):   # Shift+Q, Ctrl+C or docker stop
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
