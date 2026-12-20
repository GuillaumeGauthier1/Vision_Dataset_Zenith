# AGENT.md: notes for coding agents working in this repo

Active work is in `deer_dataset_generation/` (synthetic AEAC deer-decoy dataset → YOLO → Jetson AGX Orin).
Details in `deer_dataset_generation/AGENT.md`. Its scripts: what you run in `scripts/`, one-time asset prep in
`scripts/setup/`, Isaac session helpers in `scripts/tools/`.
Folders `01`–`03` are the original reference lab (scripts from another machine; not runnable as-is).

`deer_detection_ros2/`: ROS 2 nodes (Docker) running the trained model on the Keen-Kestrel Gazebo sim
(Keen-Kestrel repo, path in `$KEEN_KESTREL`; a team repo: don't modify it). See its README.

## Two Python environments

| What | Python | How |
|---|---|---|
| Anything importing `isaacsim`, `omni.*`, `pxr` | Isaac Sim's bundled Python | `$ISAAC_PY script.py` (`ISAAC_PY` = the install's `python.sh`) |
| Training, downloads, texture baking (ultralytics, numpy, PIL) | uv project in `deer_dataset_generation/` | `uv run scripts/train.py` |

Never pip-install into Isaac Sim's Python unless the user asks (it broke startup once: see below).

## Fast iteration: reuse one Isaac Sim session (do this for every test)

Starting Isaac Sim costs 30–60 s per launch. Keep one headless session alive and send scripts to it:

```bash
cd deer_dataset_generation
# once, in the background; wait until .isaac_session.log prints "SESSION READY"
$ISAAC_PY scripts/tools/isaac_session.py > .isaac_session.log 2>&1 &
# each test: same arguments as a normal run, output printed here, exit code 1 on exception
python3 scripts/tools/isaac_run.py scripts/generate_dataset.py --frames 3 --previews 3 --output /tmp/<scratch>/test
```

- Scripts must support sessions: `if "app" not in globals(): app = SimulationApp(...)`, and at the end
  don't `app.close()` when in a session; detach annotators / destroy render products instead.
- Experiments: copy the script to the scratchpad, change it, run the copy through the session.
  Rewrite `HERE = ...` in the copy so relative asset paths still resolve.
- Restart the session after editing extensions/settings that are only read at startup, or if it crashes.
- Test with `--frames 3`–`12`; only run 2000-frame generations in the background when the user wants a dataset.

## Before a big run: check RAM and GPU memory

Before any generation, Gazebo capture, training or evaluation, check what this machine has free:

```bash
grep MemAvailable /proc/meminfo                                     # free RAM
nvidia-smi --query-gpu=memory.used,memory.total --format=csv       # GPU memory
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv   # who uses the GPU
```

Then add up the per-program estimates (`deer_dataset_generation/AGENT.md`, "Measured numbers"): an Isaac Sim
worker ~10 GB RAM + ~4.5 GB GPU, a gz capture server ~1.1 GB RAM, trainings 6-12 GB GPU. Keep ~3 GB of RAM and
~1-2 GB of GPU memory spare. If it does not fit, use fewer workers, wait for the running job, or ask the user;
never start "to see". Notes:
- ONE heavy GPU job at a time (generation, Gazebo capture, training): two together have crashed with
  `ERROR_OUT_OF_DEVICE_MEMORY`. A training may already be running in the background: check before starting.
- One Isaac Sim process at a time while testing. Stop `isaac_session.py` before a parallel test.
- Programs that just stopped (gz servers, Isaac) take ~1 min to give their RAM / GPU back: check again.
- `generate_parallel.py` checks free RAM and GPU itself and caps each worker at 11 GB (systemd-run cgroup).
  Wrap other heavy tests the same way: `systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 <command>`.

## Always verify output (silent failures are the main risk)

- Look at `previews/*.jpg` (boxes drawn) for every change that touches the scene, lighting or labels.
- Check counts: `empty_frames` and boxes per class in the run's `Counts:` line or `dataset_info.json`.
- Camera metadata: reproject `meta/*.json` deer positions through `K`, `R_world_to_cam`, `t_world_to_cam`;
  they must fall inside their boxes (except deer cut by the image edge).
- Isaac Sim can exit with code 0 after a Python exception: grep the log for `Traceback`.

## Gotchas already hit (don't rediscover them)

- **Huge single polygons**: one 20 km ground quad → float precision loss, texture turns into a diamond
  mosaic. The ground is a grid of 200 m quads with per-quad UVs.
- **Hexa / props**: `convert_props.py` rebuilds Keen-Kestrel `model.sdf` visuals in USD (OBJ/STL read in
  Python, GLB via the asset converter, colours as UsdPreviewSurface). Camera near clip is 5 cm so the
  landing gear (~0.5 m from the lens) renders. Accessories are children of the deer prims (in the label
  pass, part of the box); ground props and the Hexa are hidden in the label pass.
- **Units**: stages are meters, Z-up. Replicator's default camera near clip is 1.0 unit = 1 m → set
  `clippingRange` explicitly or close objects vanish.
- **glTF → USD**: the converter tags files Y-up; Keen-Kestrel models are already Z-up in the vertices.
  Fix the tag (`UsdGeom.SetStageUpAxis`), don't rotate.
- **Async loading**: materials/HDRIs load in the background the first time → warm up (render each once)
  before capturing, or frames come out half-loaded.
- **HDRI skies contain the sun**: adding a separate DistantLight gives two shadows. Use the HDRI's sun only
  (rotate the dome to change sun direction). Dome `shadow:enable=false` is ignored by RTX.
- **Instancing breaks labels (Isaac Sim 6.0.1)**: PointInstancer or instanceable prims corrupt the
  per-object ID buffer, so `bounding_box_2d_*`, `semantic_segmentation` and `instance_id_segmentation`
  lose the deer, even after the clutter is hidden or deactivated. Depth is NOT affected. The generator
  therefore labels from depth in a 2nd render pass where only the deer are visible (`label_deer` in
  `generate_dataset.py`). Don't switch back to the ID-based annotators while instanced clutter exists.
- **`prim.SetActive(False/True)` recreates children**: Python prim handles taken before become invalid
  ("Accessed schema on invalid prim"). Store `Sdf.Path`s and call `stage.GetPrimAtPath` when needed.
- **USD stages opened in Python must stay referenced** (`model_stage = Usd.Stage.Open(...)`); otherwise
  their prims expire ("Accessed invalid expired prim").
- **Poly Haven models** hold several variants side by side in one file: use each child Xform as its own
  prototype and re-center it.
- **Isaac Sim crash at startup** (`ncclDevCommCreate` undefined symbol → `exit_app()`): the torch in Kit's
  Python and the `omni.isaac.ml_archive` torch need matching NCCL. Fixed by
  `python.sh -m pip install nvidia-nccl-cu12==2.28.9`. Don't change Kit's torch/NCCL casually.
- A `pyvenv.cfg` in `$HOME` once hijacked Kit's Python (missing `coverage` → crash cascade). If Isaac Sim
  fails with odd import errors, check for stray venvs on `PATH`.

## Conventions

- World: meters, x East, y North, z up, ground z = 0. Headings from East, counter-clockwise (= Keen-Kestrel).
- Gimbal pitch negative = looking down. Extrinsics in OpenCV convention in `meta/*.json`.
- D-80 AI zoom camera: 1920×1080, 2.9 µm pixels (sensor 5.568 × 3.132 mm), focal 4.7–47 mm.
- Generated data is git-ignored (`assets/`, `dataset/`, `runs/`, weights). Commit only when the user asks.
- Code is reviewed by the user to learn: keep it simple, comment the *why*, prefer plain Python loops over
  clever abstractions.

## Keen-Kestrel / ROS 2 nodes (deer_detection_ros2)

- DDS must match Keen-Kestrel's `.env`: domain 3, CycloneDDS, `ROS_LOCALHOST_ONLY=0`, host network.
- Test headless: `make t1 GUI=0` in Keen-Kestrel (no windows on the user's screen), `make down` after.
  Run nodes with `-p show:=false` / `-e DISPLAY=` for tests; windows need `xhost +SI:localuser:root`.
- Drone control: MAVLink TCP 5763 (scripts port). Deer of `nominal_t1` are ~850 m from home
  (north 760–836, east −420 to −357).
- Keen-Kestrel installs some ROS deps (actuator_msgs, gps_msgs, vision_msgs) inside its running container
  via rosdep, not in its image: a fresh container from `keen-kestrel` can't start `parameter_bridge`
  (hence `docker/Dockerfile.zoom_bridge`).
- Hexa D-80 zoom: gz topic `/model/zenith_hexa/sensor/camera/zoom/cmd_zoom` (gz.msgs.Double, 1–9).
- At 1× zoom from ~40 m above home the deer are ~10–15 px in Gazebo (terrain is lower than home): below the
  training range (15–500 px) → missed. Zoom 3–4× gave confident detections, but that was measured with the zoom
  bug below (3–4× then = 38°–29° HFOV ≈ real D-80 1.7–2.2×); not re-measured since the fix.
- **Gazebo zoom bug** (ardupilot_gazebo `CameraZoomPlugin`): it never reads the camera's HFOV, keeps its default
  `refHfov` 2.0 rad, and after the first command sets HFOV = 2.0 rad / command (114.6° at "1×"); camera_info
  still says 61.3°. drone_teleop compensates (`gazebo_zoom_fix`): it sends 2.0 / HFOV_D80(z) (1.87 for 1×),
  so the sim tops out at ~5.3× optical. Anything else publishing `/camera/zoom` must do the same.
- **Sim gimbal attitude**: the servo mount (MNT1_TYPE 1) puts body-relative servo angles in
  `GIMBAL_DEVICE_ATTITUDE_STATUS` while its flags (44) claim horizon-locked roll/pitch. Compose with ATTITUDE
  (drone_teleop `gimbal_report:=servo`). Real gimbals: check what they report before trusting the flags.
  Compose in the gimbal's axis order, yaw -> roll -> pitch (`gimbal_matrix`), not the aircraft yaw -> pitch ->
  roll: the wrong order gave up to 18 deg heading error when the drone rolled (markers sliding off the deer while
  flying). Verified against Gazebo's true camera pose (`/world/<w>/dynamic_pose/info`, `pitch_link`): max 0.13 deg.
- Survey (`nodes/deer_survey.py`, geometry in `nodes/geolocate.py`): headless tests need Xvfb (not in the
  image); the windows overlap at (0,0) without a window manager unless moved (the node moves the map).

