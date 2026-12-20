# ROS 2 deer survey, detector + keyboard teleop for Keen-Kestrel

**Survey** (human in the loop, AEAC Task 1): the operator clicks each deer on the drone video; the node turns
the click into a ground position (drone GPS + attitude + gimbal + zoom), merges repeated clicks on the same deer,
forms the 10 m clusters, keeps the tag codes and anomaly notes, and writes the report `.txt` with one key.
YOLO is optional: its boxes are drawn as suggestions, only clicks reach the report.

The detector runs the YOLO26 model trained in `deer_dataset_generation/` on the drone camera of the
[Keen-Kestrel](../../Keen-Kestrel) Gazebo sim, and lets you fly the Hexa, aim its D-80 gimbal and zoom
with the keyboard. Everything runs in Docker; Keen-Kestrel itself is not modified.

```
 Keen-Kestrel (kk-gazebo)                         this folder (docker compose)
 ┌────────────────────────────┐   /camera/image   ┌───────────────────────────────────────────┐
 │ Gazebo: Hexa + D-80 camera ├──────────────────►│ detector: YOLO26 (GPU) + "Deer detector"   │
 │                            │                   │   window -> /deer/detections, /deer/image_ │
 │                            │                   │   annotated                                │
 │ ArduPilot SITL             │◄── MAVLink 5763 ──┤ teleop: "Drone teleop" keyboard window     │
 │                            │                   │   -> /camera/zoom                          │
 │ CameraZoomPlugin (gz)      │◄── gz Double ─────┤ zoom_bridge: /camera/zoom -> Gazebo        │
 └────────────────────────────┘                   └───────────────────────────────────────────┘
        DDS: domain 3, CycloneDDS, host network (same as Keen-Kestrel's .env)
```

## Run

```bash
# 1. The sim, in Keen-Kestrel (first terminal)
cd $KEEN_KESTREL && make t1          # Hexa + deer scene nominal_t1 (CAS=dense|epars|ambigu)

# 2. The nodes, here (second terminal). First time: make build (~10 min)
cd deer_detection_ros2 && make up
```

Four windows open: **Deer survey** + **Survey map** (see "Survey" below), **Deer detector** (camera + boxes;
v3+ models (default: v5): one class `deer`, red; v1/v2: red = antlers, blue = no antlers) and **Drone teleop**.
Wait ~30 s after the sim starts (ArduPilot pre-arm checks, GPS), click the teleop window, press **T**.

| Keys | Action |
|---|---|
| T / G / L / H | arm + take off (30 m) / GUIDED (take control back) / land / RTL |
| W S / A D / R F / Q E | forward-back / left-right / up-down / turn (hold the key; release = stop) |
| SPACE | stop |
| I K / J O | gimbal pitch up-down / yaw left-right |
| C / V / B | gimbal nadir (-90°) / oblique (-45°) / horizon (0°) |
| Z / X | zoom in / out (D-80 optical zoom, 1× to ~5.3× in the sim, see "Zoom" below) |
| + / - | speed ×1.5 / ÷1.5 |
| ESC (teleop), q (detector) | close the window |

Other targets: `make survey` (survey + teleop, no YOLO), `make detector` (detector only, e.g. while flying with QGroundControl), `make teleop`,
`make topics` (checks the DDS link to the sim), `make down`. Default model: `yolo26s_1280_v5`; another one: `make up RUN=<run name>` (e.g. `RUN=yolo26s_1280_v3`).

## Survey (click-to-geolocate)

```bash
make survey            # survey + teleop windows + zoom bridge (no YOLO)
make up                # same + the YOLO detector (suggestions in the survey window)
```

Windows **Deer survey** (the camera) and **Survey map** (top view, North up, 10 m grid, clusters, report preview).

| Input | Action |
|---|---|
| left click on a deer | count it. Close to a deer already counted (its marker, or < 2.5 m on the ground) = same deer seen again |
| Ctrl / Shift + click | always a new deer (two deer closer than 2.5 m) |
| right click (or click on the map) | select a deer |
| SPACE | freeze / unfreeze the video: click on a still frame, geolocated with that frame's telemetry |
| ENTER | type the selected deer's tag (2 characters), ENTER to confirm, ESC to cancel |
| A | anomaly description of the selected deer ("deer wearing hat"), ENTER to confirm |
| U / X | undo the last click / delete the selected deer |
| Y | show / hide the YOLO suggestions (orange = not counted yet, click it; green = counted) |
| [ / ] | flat ground lower / higher by 0.5 m (only without terrain tiles) |
| R | write `survey/<TEAM>_task1_survey.txt` |
| Shift+Q | quit |

The report reads like the CONOPS example:

```
9 deer total in 3 clusters of 4, 3 and 2.
ID tags: 50, 6H, 6T, LJ and ME.
Anomalous deer: deer next to a cooler.
```

- **Saved after every change** in `survey/survey_session.json` and reloaded at the next start (crash-safe).
  New survey: delete that file (or `-p resume:=false`).
- **Workflow**: zoom in (Z) until the deer is clear, wait for "ZOOM MOVING" to go away, SPACE, click, ENTER + tag,
  SPACE. Seen again from elsewhere, click it again: the click merges and refines the position.
- **Geometry** (`nodes/geolocate.py`, `python3 nodes/geolocate.py` runs its self-test): pinhole camera, focal =
  zoom × 1080 px at 1280 px width (61.3° at 1×); the click is taken as a point on the deer's body,
  `click_height` = 0.7 m above the ground; the ray is intersected with the ground: Keen-Kestrel's terrain tiles
  in the sim (`TERRAIN=/kk_worlds/<site>`), a flat plane at `ground_z` m from home otherwise (`TERRAIN=`).
- **Clusters**: single linkage at 10 m (two deer < 10 m apart are in the same cluster; = `grappes_chaine_10m`
  of Keen-Kestrel's scenes).
- **Measured in the sim** (scene `nominal_t1`, 30 m, gimbal -35° to -45°, zoom 1× and 2.4×, 4 viewpoints):
  0.2 to 1.35 m between geolocated and true deer, mean ~0.7 m; the 4 deer of a cluster seen again from the
  other side merged into the right deer. The CONOPS only needs ~2-3 m (10 m clusters).
- **Real flight**: the survey only needs `/camera/image` and `/drone/telemetry` (JSON: lat, lon, alt_rel,
  drone and camera angles, zoom; see `drone_teleop.publish_telemetry`). Things to set: the camera's `hfov_deg`,
  teleop `-p gimbal_report:=device` for a gimbal that reports its own attitude, `-p gazebo_zoom_fix:=false`, and
  the ground (`TERRAIN=`, `ground_z`, or [ ]). Untested on the real drone.

## Topics

| Topic | Type | Who |
|---|---|---|
| `/camera/image` | `sensor_msgs/Image` 1280×720 | Keen-Kestrel (D-80 gimbal camera) → detector |
| `/deer/detections` | `vision_msgs/Detection2DArray` (`class_id` = `deer`, score; v1/v2 models: `cerf_bois` / `cerf_sans_bois`) | detector |
| `/deer/image_annotated` | `sensor_msgs/Image` bgr8 | detector |
| `/camera/zoom` | `std_msgs/Float64` (1–9, Gazebo's command, see below) | teleop → zoom_bridge → Gazebo |
| `/drone/telemetry` | `std_msgs/String` JSON, 10 Hz: position, attitude, camera heading/pitch/roll, optical zoom | teleop → survey, detector |

## How it fits Keen-Kestrel

- **DDS**: domain 3, CycloneDDS, `ROS_LOCALHOST_ONLY=0`, host network: the values of Keen-Kestrel's `.env`.
  Override the domain with `KK_ROS_DOMAIN_ID=<n> make up`.
- **Control**: MAVLink TCP 5763, the SITL's "scripts" port (like `vol_dataset.py`). Mission Planner / QGC
  (UDP 14550) and mavros (TCP 5762) keep working alongside. `MAVLINK_URL=... make up` to change it.
- **Zoom**: Keen-Kestrel's Hexa camera has a `CameraZoomPlugin` (max 9×) on gz topic
  `/model/zenith_hexa/sensor/camera/zoom/cmd_zoom`; `zoom_bridge` reuses the `keen-kestrel` image and its
  `ardu_ws` volume (ros_gz_bridge) to forward `/camera/zoom` to it.
  The plugin ignores the camera's 61.3°: after its first command, HFOV = 2.0 rad / command (114.6° at 1).
  Teleop compensates (`gazebo_zoom_fix`, default on): Z/X change the D-80's optical zoom (focal length × z,
  61.3° at 1×) and teleop sends the command giving that field of view (1.87 for 1×). The plugin's clamp at 9
  limits the sim to ~5.3× optical. Teleop sends the zoom once when it connects, so the camera is right from the start.
- **Gimbal angles**: the sim's servo mount reports in `GIMBAL_DEVICE_ATTITUDE_STATUS` its angles relative to
  the drone body (despite the "locked to horizon" flags); teleop composes them with the drone attitude
  (`gimbal_report:=servo`). Using them as horizon-relative gave 1.3-2 m errors with the drone tilted 1.4°.
- **Model**: `../deer_dataset_generation/runs/<RUN>/weights/best.pt`, mounted read-only. The Gazebo camera has
  the D-80's 1× field of view (61.3°) at 1280×720, so at `imgsz=1280` deer have the same pixel size as in
  training.

Note: the default model (v5) was trained on Isaac Sim images plus ~17 % Gazebo frames from other scenes
(`epars_t1`, `ambigu_t1`); see `../deer_dataset_generation/AGENT.md` ("v5 results") for its scores in this sim.
The sim is still not reality: real decoy images are the deciding test.

