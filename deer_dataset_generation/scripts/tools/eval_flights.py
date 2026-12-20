#!/usr/bin/env python3
"""Scripted Hexa flights for the live evaluation of a deer model in Keen-Kestrel (make t1 GUI=0, nominal_t1).
Runs INSIDE kk-gazebo (pymavlink, gz CLI), MAVLink TCP 5763 like vol_dataset.py. Prints START <name> / END <name>
around each segment so the recorded frames can be split.

    python3 eval_flights.py deer | legs | turbines

  deer:     passes over the nominal_t1 deer (north 760-836, east -420..-357 of home) at 35 m:
            gimbal -45 deg zoom 1x, -90 deg zoom 1x, -45 deg zoom 3x.
  legs:     fast flight (12 m/s) WEST, away from the deer, gimbal -30 then -45 deg, zoom 1x: the drone leans
            forward and its landing gear can enter the view. No deer there: every detection is a false positive.
  turbines: hover at 40 m facing each of the site's 2 wind turbines (site.json), gimbal 0 / -8 deg, zoom 1x / 3x.
"""
import math
import re
import subprocess
import sys
import time

from pymavlink import mavutil

ZOOM_TOPIC = "/model/zenith_hexa/sensor/camera/zoom/cmd_zoom"
# Turbines relative to home (Keen-Kestrel site.json, lat/lon -> east/north metres).
TURBINES = {"BSW2": (601.0, 288.0), "BSW1": (591.0, 847.0)}

m = mavutil.mavlink_connection("tcp:127.0.0.1:5763")
m.wait_heartbeat(timeout=60)
# Ask for the telemetry streams (GPS, position...): this port sends none by default (vol_dataset.py does the same).
m.mav.request_data_stream_send(m.target_system, m.target_component, mavutil.mavlink.MAV_DATA_STREAM_ALL, 10, 1)


def cmd(command, *params):
    p = list(params) + [0] * (7 - len(params))
    m.mav.command_long_send(m.target_system, m.target_component, command, 0, *p)


def gimbal(pitch_deg):
    cmd(mavutil.mavlink.MAV_CMD_DO_MOUNT_CONTROL, pitch_deg, 0, 0, 0, 0, 0, mavutil.mavlink.MAV_MOUNT_MODE_MAVLINK_TARGETING)


def zoom(level):
    subprocess.run(["gz", "topic", "-t", ZOOM_TOPIC, "-m", "gz.msgs.Double", "-p", f"data: {level}"], check=False)


def speed(v):
    cmd(mavutil.mavlink.MAV_CMD_DO_CHANGE_SPEED, 1, v, -1)


def position():
    while m.recv_match(blocking=False):  # drop the backlog: we want the current position
        pass
    msg = m.recv_match(type="LOCAL_POSITION_NED", blocking=True, timeout=5)
    return (msg.y, msg.x, -msg.z) if msg else None  # east, north, up


def goto(east, north, up, yaw_deg=None, tol=3.0, timeout=300):
    """Fly to a point relative to home (ENU metres). yaw_deg: heading, clockwise from north (None = keep)."""
    mask = 0b0000_1111_1111_1000 if yaw_deg is None else 0b0000_1011_1111_1000
    yaw = math.radians(yaw_deg) if yaw_deg is not None else 0
    t0 = time.time()
    while time.time() - t0 < timeout:
        m.mav.set_position_target_local_ned_send(0, m.target_system, m.target_component,
                                                 mavutil.mavlink.MAV_FRAME_LOCAL_NED, mask,
                                                 north, east, -up, 0, 0, 0, 0, 0, 0, yaw, 0)
        p = position()
        if p and math.dist(p, (east, north, up)) < tol:
            return
    print(f"goto ({east:.0f}, {north:.0f}, {up:.0f}) timed out", flush=True)


def face(yaw_deg, hold_s):
    """Turn on the spot to a heading and stay there."""
    p = position()
    t0 = time.time()
    while time.time() - t0 < hold_s:
        goto(p[0], p[1], p[2], yaw_deg, tol=1e9, timeout=0.5)


def sim_time():
    """Gazebo sim time in s (the recorder names frames by sim time, which drifts from wall time)."""
    out = subprocess.run(["gz", "topic", "-e", "-n", "1", "-t", "/world/medicine_hat/clock"],
                         capture_output=True, text=True, timeout=20).stdout
    sec = re.search(r"sim\s*{\s*sec:\s*(\d+)(?:\s*nsec:\s*(\d+))?", out)
    return int(sec.group(1)) + int(sec.group(2) or 0) * 1e-9 if sec else -1.0


def segment(name):
    print(f"START {name} {sim_time():.2f}", flush=True)
    return name


def end(name):
    print(f"END {name} {sim_time():.2f}", flush=True)


# Take off (waits for GPS like vol_dataset.py).
while True:
    msg = m.recv_match(type="GPS_RAW_INT", blocking=True, timeout=5)
    if msg and msg.fix_type >= 3:
        break
time.sleep(5)
# Arm, retrying: right after a landing ArduPilot can refuse once, and motors_armed_wait() would then wait forever.
for _ in range(24):
    m.set_mode("GUIDED")
    m.arducopter_arm()
    hb = m.recv_match(type="HEARTBEAT", blocking=True, timeout=5)
    if hb and hb.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED:
        break
    time.sleep(5)
else:
    sys.exit("could not arm")
cmd(mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, 35)
while (position() or (0, 0, 0))[2] < 32:
    pass
zoom(1)

mission = sys.argv[1]
if mission == "deer":
    speed(10)
    gimbal(-45)
    goto(-390, 650, 35, yaw_deg=0)
    for name, pitch, z, a, b in (("deer_p45_z1", -45, 1, 650, 900), ("deer_p90_z1", -90, 1, 900, 700),
                                 ("deer_p45_z3", -45, 3, 650, 900)):
        gimbal(pitch)
        zoom(z)
        goto(-390, a, 35, yaw_deg=0 if b > a else 180)
        time.sleep(3)
        speed(4)
        s = segment(name)
        goto(-390, b, 35, yaw_deg=0 if b > a else 180)
        end(s)
        speed(10)
        if name == "deer_p90_z1":
            goto(-390, 650, 35, yaw_deg=0)
    zoom(1)
elif mission == "legs":
    for name, pitch, a, b in (("legs_p30", -30, 0, -500), ("legs_p45", -45, -500, 0)):
        gimbal(pitch)
        speed(4)
        goto(a, 0, 35, yaw_deg=270 if b < a else 90)
        time.sleep(3)
        speed(12)
        s = segment(name)
        goto(b, 0, 35, yaw_deg=270 if b < a else 90, tol=5)
        end(s)
elif mission == "turbines":
    goto(0, 0, 40)
    for turbine, (e, n) in TURBINES.items():
        heading = math.degrees(math.atan2(e, n)) % 360
        for pitch in (0, -8):
            for z in (1, 3):
                gimbal(pitch)
                zoom(z)
                face(heading, 4)
                s = segment(f"turbine_{turbine}_p{-pitch}_z{z}")
                face(heading, 8)
                end(s)
    zoom(1)
m.set_mode("RTL")
print("FLIGHT_DONE", flush=True)
