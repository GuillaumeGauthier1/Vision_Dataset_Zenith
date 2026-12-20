"""ROS 2 node: fly the Keen-Kestrel Hexa, move its D-80 gimbal and zoom, with the keyboard.

Click on the "Drone teleop" window, then:
    T  arm + take off          G  GUIDED (take control back)    L  land    H  return to launch (RTL)
    W/S forward/back   A/D left/right   R/F up/down   Q/E turn left/right   SPACE stop
    I/K gimbal pitch   J/O gimbal yaw   C/V/B gimbal nadir/oblique/horizon
    Z/X zoom in/out    +/- speed        ESC quit           (the list is also shown in the window)

How it talks to the drone (same as Keen-Kestrel's vol_dataset.py): MAVLink over TCP 5763, the "scripts"
port of the SITL. Moves are velocity commands in GUIDED mode, in the drone's own frame (forward = where
it points). The gimbal uses MAV_CMD_DO_MOUNT_CONTROL. The zoom is a ROS topic, /camera/zoom
(std_msgs/Float64), that the zoom_bridge container forwards to Gazebo's camera zoom plugin.

Zoom in the sim: Keen-Kestrel's CameraZoomPlugin (ardupilot_gazebo) does not read the camera's field of view:
after the first command it sets HFOV = 2.0 rad / command (its default reference, 114.6 deg at command 1),
dividing the angle instead of multiplying the focal length. With gazebo_zoom_fix (default) we keep the
real D-80 optics: optical zoom z (focal length x z, 61.3 deg at 1x) and send Gazebo the command that gives
that field of view. The plugin clamps commands to 9, so the sim reaches ~5.3x at most (the real D-80: 10x).

It also publishes /drone/telemetry (std_msgs/String, JSON, ~50 Hz): drone position + attitude and where the
camera looks, for the deer survey window (deer_survey.py). The SITL serves only one client per TCP port,
so the survey reads this topic instead of opening its own MAVLink link.

Keys are read from an OpenCV window: hold a key to keep moving (the keyboard auto-repeat refreshes it),
release it and the drone stops. Only one key at a time.
"""

import json
import math
import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from pymavlink import mavutil
from rclpy.node import Node
from pymavlink.quaternion import QuaternionBase
from std_msgs.msg import Float64, String

WINDOW = "Drone teleop"
HELP = [
    "FLIGHT   T take off    G GUIDED    L land    H RTL    SPACE stop",
    "MOVE     W/S fwd/back  A/D left/right  R/F up/down  Q/E turn",
    "GIMBAL   I/K pitch up/down   J/O yaw left/right",
    "         C nadir (-90)   V oblique (-45)   B horizon (0)",
    "ZOOM     Z in   X out (1x - 9x)",
    "SPEED    + / -           ESC quit",
]
HOLD_S = 0.6  # a key press keeps the drone moving this long (covers the keyboard auto-repeat delay)

# Velocity command, in MAVLink's "ignore" bits: use vx, vy, vz and yaw rate, ignore the rest.
TYPE_MASK = (mavutil.mavlink.POSITION_TARGET_TYPEMASK_X_IGNORE | mavutil.mavlink.POSITION_TARGET_TYPEMASK_Y_IGNORE
             | mavutil.mavlink.POSITION_TARGET_TYPEMASK_Z_IGNORE | mavutil.mavlink.POSITION_TARGET_TYPEMASK_AX_IGNORE
             | mavutil.mavlink.POSITION_TARGET_TYPEMASK_AY_IGNORE | mavutil.mavlink.POSITION_TARGET_TYPEMASK_AZ_IGNORE
             | mavutil.mavlink.POSITION_TARGET_TYPEMASK_YAW_IGNORE)

# key -> (forward, right, down, yaw) direction; multiplied by the current speed.
MOVES = {"w": (1, 0, 0, 0), "s": (-1, 0, 0, 0), "d": (0, 1, 0, 0), "a": (0, -1, 0, 0),
         "f": (0, 0, 1, 0), "r": (0, 0, -1, 0), "e": (0, 0, 0, 1), "q": (0, 0, 0, -1)}


def euler_matrix(roll, pitch, yaw):
    """Rotation matrix (body -> North-East-Down) of aerospace angles in radians: yaw, then pitch, then roll."""
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def gimbal_matrix(roll, pitch, yaw):
    """Rotation of a yaw -> roll -> pitch gimbal (outer to inner axis, like the D-80 and the sim's joints):
    yaw first, then roll, then pitch. NOT the aircraft order of euler_matrix (yaw, pitch, roll): with the
    camera 30 deg down, mixing them up turns a 22 deg roll of the drone into a 13 deg heading error."""
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    yaw_m = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    roll_m = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    pitch_m = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    return yaw_m @ roll_m @ pitch_m


def matrix_euler(m):
    """Inverse of euler_matrix: (yaw, pitch, roll) in degrees."""
    return (math.degrees(math.atan2(m[1, 0], m[0, 0])), math.degrees(math.asin(-np.clip(m[2, 0], -1, 1))),
            math.degrees(math.atan2(m[2, 1], m[2, 2])))


class DroneTeleop(Node):
    def __init__(self):
        super().__init__("drone_teleop")
        self.declare_parameter("mavlink_url", "tcp:127.0.0.1:5763")
        self.declare_parameter("takeoff_alt", 30.0)   # m above home
        self.declare_parameter("speed", 4.0)          # m/s horizontal (vertical = half), changed with +/-
        self.declare_parameter("hfov_deg", 61.3)      # D-80 AI horizontal field of view at 1x
        self.declare_parameter("gazebo_zoom_fix", True)   # see the module docstring
        self.declare_parameter("gimbal_report", "servo")  # servo (sim) | device (real gimbal): see camera_angles
        p = lambda name: self.get_parameter(name).value
        self.url, self.takeoff_alt, self.speed = p("mavlink_url"), p("takeoff_alt"), p("speed")
        self.hfov, self.gazebo_zoom_fix = math.radians(p("hfov_deg")), p("gazebo_zoom_fix")
        self.gimbal_report = p("gimbal_report")
        # Highest optical zoom: 9 (plugin clamp) or, with the fix, the zoom whose FOV is 2.0 rad / 9.
        self.zoom_max = math.tan(self.hfov / 2) / math.tan(2.0 / 9 / 2) if self.gazebo_zoom_fix else 9.0

        self.zoom_pub = self.create_publisher(Float64, "/camera/zoom", 10)
        self.telemetry_pub = self.create_publisher(String, "/drone/telemetry", 10)
        # Latest values for /drone/telemetry (None until the first message of each kind).
        self.position = None        # GLOBAL_POSITION_INT
        self.attitude = None        # ATTITUDE
        self.gimbal = None          # (time received, GIMBAL_DEVICE_ATTITUDE_STATUS)
        self.zoom_time = 0.0        # when the zoom was last changed (Gazebo takes a few s to get there)
        self.new_telemetry = False  # a new ATTITUDE / GLOBAL_POSITION_INT since the last publish
        self.mav = None
        self.last_connect_try = 0.0
        self.state = {"mode": "?", "armed": False, "alt": 0.0, "heading": 0.0, "speed": 0.0, "msg": ""}
        self.pending_takeoff = False
        self.move = (0, 0, 0, 0)
        self.move_until = 0.0
        self.moving = False
        self.gimbal_pitch, self.gimbal_yaw, self.zoom = -45.0, 0.0, 1.0

        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        # 50 Hz: read keys, MAVLink messages, send commands. As fast as the attitude stream, so the
        # survey gets each new pose without waiting (slower = markers lag behind the video when flying).
        self.create_timer(0.02, self.loop)

    # ---------------------------------------------------------------- MAVLink
    def connect(self):
        """(Re)connect to the SITL. Retries every 2 s while the sim isn't up."""
        if time.time() - self.last_connect_try < 2:
            return
        self.last_connect_try = time.time()
        mav = None
        try:
            mav = mavutil.mavlink_connection(self.url, source_system=250)
            # The SITL sends no heartbeat until Gazebo is up; wait long enough not to give up on a good link.
            if mav.wait_heartbeat(timeout=5) is None:
                raise TimeoutError("no heartbeat")
            # Ask for position/attitude messages (the scripts port may not stream them by default).
            mav.mav.request_data_stream_send(mav.target_system, mav.target_component,
                                             mavutil.mavlink.MAV_DATA_STREAM_ALL, 5, 1)
            # The pose of the camera at 50 Hz (the streams above are 5 Hz: at 8 m/s the drone moves 1.6 m
            # between two positions, and markers in the survey jump / lag when the drone moves).
            for message_id in (mavutil.mavlink.MAVLINK_MSG_ID_ATTITUDE,
                               mavutil.mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT,
                               mavutil.mavlink.MAVLINK_MSG_ID_GIMBAL_DEVICE_ATTITUDE_STATUS):
                mav.mav.command_long_send(mav.target_system, mav.target_component,
                                          mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                                          message_id, 20000, 0, 0, 0, 0, 0)   # interval in microseconds
            self.mav = mav
            self.state["msg"] = f"connected to {self.url}"
            # Send our zoom once, so Gazebo's camera and /drone/telemetry agree (Gazebo may keep an old zoom).
            self.send_zoom()
            self.get_logger().info(self.state["msg"])
        except Exception as error:  # sim not started yet, port refused...
            # Close the socket: SITL serves only ONE client per TCP port, the first it accepted. A leaked
            # socket would keep that slot and every later connection would wait forever.
            if mav is not None:
                mav.close()
            self.state["msg"] = f"waiting for SITL on {self.url} ({error})"

    def command(self, cmd, *params):
        params = list(params) + [0] * (7 - len(params))
        self.mav.mav.command_long_send(self.mav.target_system, self.mav.target_component, cmd, 0, *params)

    def read_messages(self):
        while (msg := self.mav.recv_match(blocking=False)) is not None:
            kind = msg.get_type()
            if kind == "HEARTBEAT" and msg.get_srcComponent() == 1:  # the autopilot, not a GCS/gimbal
                self.state["mode"] = mavutil.mode_string_v10(msg)
                self.state["armed"] = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
            elif kind == "GLOBAL_POSITION_INT":
                self.state["alt"], self.state["heading"] = msg.relative_alt / 1000, msg.hdg / 100
                self.position = msg
                self.new_telemetry = True
            elif kind == "ATTITUDE":
                self.attitude = msg
                self.new_telemetry = True
            elif kind == "GIMBAL_DEVICE_ATTITUDE_STATUS":
                self.gimbal = (time.time(), msg)
            elif kind == "VFR_HUD":
                self.state["speed"] = msg.groundspeed
            elif kind == "STATUSTEXT":
                self.state["msg"] = msg.text

    def send_velocity(self, forward, right, down, yaw_rate_deg):
        """Velocity in the drone's frame (MAV_FRAME_BODY_OFFSET_NED: x forward, y right, z down)."""
        self.mav.mav.set_position_target_local_ned_send(
            0, self.mav.target_system, self.mav.target_component, mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED,
            TYPE_MASK, 0, 0, 0, forward, right, down, 0, 0, 0, 0, np.radians(yaw_rate_deg))

    def camera_angles(self):
        """(heading, pitch, roll, source) of the camera, degrees; heading from North, clockwise.

        From ArduPilot's GIMBAL_DEVICE_ATTITUDE_STATUS (quaternion q + flags), read according to gimbal_report:
        - "servo" (the sim, MNT1_TYPE 1): ArduPilot puts the servo angles in q, RELATIVE TO THE DRONE BODY,
          even though the flags say roll/pitch are locked to the horizon (flags 44). The camera is then the
          drone attitude composed with those angles, in the gimbal's axis order (gimbal_matrix). Measured: with the drone pitched -1.4 deg in hover, q
          said -38.6 deg while the camera was at the commanded -40 deg (1.3-2 m error on the ground).
        - "device" (a real gimbal that reports its own attitude): roll/pitch relative to the horizon, yaw
          relative to the drone (flag YAW_IN_VEHICLE_FRAME, 32) or to North (YAW_IN_EARTH_FRAME, 64).
        Without that message, fall back to the angles we commanded."""
        a = self.attitude
        if self.gimbal is None or time.time() - self.gimbal[0] > 2.0:
            return (math.degrees(a.yaw) + self.gimbal_yaw) % 360, self.gimbal_pitch, 0.0, "commanded"
        msg = self.gimbal[1]
        g_roll, g_pitch, g_yaw = QuaternionBase(list(msg.q)).euler   # radians
        if self.gimbal_report == "servo":
            # Camera axes in North-East-Down = drone rotation (yaw-pitch-roll) x gimbal rotation (yaw-roll-pitch).
            # Checked against Gazebo's true camera pose while flying: heading error mean 0.3, max 1.8 deg.
            rotation = euler_matrix(a.roll, a.pitch, a.yaw) @ gimbal_matrix(g_roll, g_pitch, g_yaw)
            heading, pitch, roll = matrix_euler(rotation)
            return heading % 360, pitch, roll, "servo"
        earth_yaw = msg.flags & 64 or (msg.flags & 16 and not msg.flags & 32)   # 16 = old "yaw lock" flag
        heading = math.degrees(g_yaw) + (0 if earth_yaw else math.degrees(a.yaw))
        return heading % 360, math.degrees(g_pitch), math.degrees(g_roll), "device"

    def publish_telemetry(self):
        """/drone/telemetry on each new pose: everything the survey needs to turn a click into a ground point."""
        if self.position is None or self.attitude is None or not self.new_telemetry:
            return
        self.new_telemetry = False
        heading, pitch, roll, source = self.camera_angles()
        telemetry = {
            "time": time.time(),                       # host clock (containers share it)
            "lat": self.position.lat / 1e7, "lon": self.position.lon / 1e7,
            "alt_rel": self.position.relative_alt / 1000,   # m above home
            "alt_amsl": self.position.alt / 1000,
            # Velocity North / East / Down, m/s: lets the survey estimate the pose between two messages.
            "vn": self.position.vx / 100, "ve": self.position.vy / 100, "vd": self.position.vz / 100,
            "drone_roll": math.degrees(self.attitude.roll), "drone_pitch": math.degrees(self.attitude.pitch),
            "drone_yaw": math.degrees(self.attitude.yaw) % 360,
            "cam_heading": heading, "cam_pitch": pitch, "cam_roll": roll, "gimbal_source": source,
            "zoom": self.zoom, "zoom_time": self.zoom_time,
        }
        self.telemetry_pub.publish(String(data=json.dumps(telemetry)))

    def send_zoom(self):
        """Publish the zoom for Gazebo. self.zoom is the optical zoom (focal length / widest focal length)."""
        command = self.zoom
        if self.gazebo_zoom_fix:   # the plugin's HFOV is 2.0 rad / command: ask for the D-80's HFOV at this zoom
            command = 2.0 / (2 * math.atan(math.tan(self.hfov / 2) / self.zoom))
        self.zoom_pub.publish(Float64(data=command))
        self.zoom_time = time.time()

    def send_gimbal(self):
        self.command(mavutil.mavlink.MAV_CMD_DO_MOUNT_CONTROL, self.gimbal_pitch, 0, self.gimbal_yaw,
                     0, 0, 0, mavutil.mavlink.MAV_MOUNT_MODE_MAVLINK_TARGETING)

    # ---------------------------------------------------------------- keys
    def on_key(self, key):
        if key in MOVES:
            self.move, self.move_until = MOVES[key], time.time() + HOLD_S
        elif key == " ":
            self.move_until = 0
        elif key == "t":  # GUIDED + arm now, take off once the autopilot reports "armed"
            self.mav.set_mode("GUIDED")
            self.mav.arducopter_arm()
            self.pending_takeoff = True
            self.state["msg"] = "arming..."
        elif key == "g":
            self.mav.set_mode("GUIDED")
        elif key == "l":
            self.mav.set_mode("LAND")
        elif key == "h":
            self.mav.set_mode("RTL")
        elif key in "ikjocvb":
            step = {"i": (5, 0), "k": (-5, 0), "j": (0, -10), "o": (0, 10)}.get(key, (0, 0))
            self.gimbal_pitch = float(np.clip(self.gimbal_pitch + step[0], -90, 30))  # MNT1_PITCH_MIN/MAX
            self.gimbal_yaw = float(np.clip(self.gimbal_yaw + step[1], -180, 180))
            if key in "cvb":
                self.gimbal_pitch, self.gimbal_yaw = {"c": -90.0, "v": -45.0, "b": 0.0}[key], 0.0
            self.send_gimbal()
        elif key in "zx":
            self.zoom = float(np.clip(self.zoom * (1.25 if key == "z" else 1 / 1.25), 1.0, self.zoom_max))
            self.send_zoom()
        elif key in "+=-":
            self.speed = float(np.clip(self.speed * (1.5 if key in "+=" else 1 / 1.5), 0.5, 15))

    # ---------------------------------------------------------------- main loop
    def loop(self):
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            raise KeyboardInterrupt
        if self.mav is None:
            self.connect()
        else:
            try:
                self.read_messages()
                self.publish_telemetry()
                if key != 255:
                    self.on_key(chr(key).lower())
                if self.pending_takeoff and self.state["armed"]:
                    self.command(mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, self.takeoff_alt)
                    self.pending_takeoff = False
                    self.state["msg"] = f"taking off to {self.takeoff_alt:.0f} m"
                # Hold a key = keep sending the velocity; released = one "stop" command.
                if time.time() < self.move_until:
                    f, r, d, y = self.move
                    self.send_velocity(f * self.speed, r * self.speed, d * self.speed / 2, y * 30)
                    self.moving = True
                elif self.moving:
                    self.send_velocity(0, 0, 0, 0)
                    self.moving = False
            except (ConnectionError, OSError) as error:  # sim stopped: reconnect
                self.mav, self.state["msg"] = None, f"connection lost ({error})"
                self.get_logger().warn(self.state["msg"])
        self.draw()

    def draw(self):
        s = self.state
        canvas = np.full((330, 640, 3), 30, np.uint8)
        lines = [
            (f"MAVLink: {'connected' if self.mav else 'not connected'}   {self.url}", (200, 200, 200)),
            (f"Mode {s['mode']}   {'ARMED' if s['armed'] else 'disarmed'}   alt {s['alt']:5.1f} m   "
             f"heading {s['heading']:5.1f}   {s['speed']:4.1f} m/s", (0, 255, 0) if s["armed"] else (0, 200, 255)),
            (f"Gimbal pitch {self.gimbal_pitch:+5.0f}  yaw {self.gimbal_yaw:+5.0f}   zoom {self.zoom:.1f}x   "
             f"speed {self.speed:.1f} m/s", (255, 255, 0)),
            (s["msg"][:80], (180, 180, 255)),
            ("", None),
        ] + [(line, (230, 230, 230)) for line in HELP]
        for i, (text, color) in enumerate(lines):
            if text:
                cv2.putText(canvas, text, (12, 28 + i * 27), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        cv2.imshow(WINDOW, canvas)


def main():
    rclpy.init()
    node = DroneTeleop()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):  # q/ESC in the window, Ctrl+C or docker stop
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
