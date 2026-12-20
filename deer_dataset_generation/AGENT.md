# AGENT.md: deer_dataset_generation details

How to run: [`README.md`](README.md). Repo-wide rules (two Python environments, Isaac Sim session, memory
limits, gotchas): [`../AGENT.md`](../AGENT.md).

## Why the dataset looks like this

- **One class `deer`** (since v3). CONOPS 2027 v1.1 Task 1 (§5.2.3) scores the deer count and the 10 m
  clusters, "with and without antlers". Tag codes and "deer wearing hat" are read by a human from close-up
  crops (no dedicated model).
- The CONOPS example decoy is the **Flambeau full-body deer decoy** (Canadian Tire 0755575P); "exact model
  may vary".
- Gazebo tests (deer_detection_ros2) showed: the Hexa's **landing gear** detected as deer, deer missed when
  small (< 15 px), blur when zooming in (D-80 digital zoom past 10x).

## Scripts

| File | Python | Role |
|---|---|---|
| `scripts/generate_parallel.py` | python3 | Launches N `generate_dataset.py` workers (cgroup memory cap, free-RAM check), streams their important lines, merges `dataset_info.json`, writes `data.yaml` last |
| `scripts/generate_dataset.py` | Isaac Sim | One worker: builds the scene once, then per frame randomizes, renders 2 passes, labels from depth, saves |
| `scripts/tools/eval_flights.py`, `record_camera.py`, `score_frames.py` | container python3 / ROS / uv | Live sim evaluation: scripted Hexa flights (deer passes, fast flight for the landing gear, turbines), camera recording, several models scored on the same frames (eval_live/) |
| `scripts/gazebo_capture.py` | python3 | Gazebo training frames: N gz servers per scene in `kk-gazebo` (own `GZ_PARTITION` each, open for the whole run) + `gazebo/capture_gazebo.py` -> `gazebo_raw/<scene>_w<k>/`; builds missing worlds; refuses the test scenes |
| `scripts/gazebo/capture_gazebo.py` | container python3 | Creates a fixed rig once (11 camera + boundingbox_camera pairs at optical zoom 1-10x, x1.26 apart), then per batch teleports them (`set_pose_vector`) to random views (Isaac view rules), keeps the first frames after the move; `crop` = zoom / level in the meta |
| `scripts/add_gazebo_frames.py` | uv | `gazebo_raw/` -> `<dataset>/images|labels/<split>/gz_*` : digital-zoom crop (boxes too), `sensor_effects.py`, deer labels 10/11 -> class 0, previews in `previews_gazebo/` |
| `scripts/sensor_effects.py` | both | D-80 sensor model (blur, noise, exposure, white balance, JPEG) shared by Isaac and Gazebo frames |
| `scripts/train_rfdetr.py` | uv, `--project rfdetr` | RF-DETR (Nano/Small/Medium/Large) on the same YOLO-layout dataset, 1280 px square, batch 2 x 4 accumulation, early stopping -> runs/<name>/. Own environment (`rfdetr/pyproject.toml`): rfdetr's opencv-python-headless clashes with Ultralytics' opencv-python |
| `scripts/train.py` | uv | YOLO26s 1280 px training + final val (into `runs/<name>_val`) |
| `scripts/evaluate_gazebo.py` | uv | Scores models (run names) on the Gazebo test set `eval_gazebo/` (IoU 0.5, conf 0.25) |
| `scripts/setup/download_assets.py` | uv | Poly Haven CC0 textures/models -> `assets/polyhaven/` |
| `scripts/setup/bake_ground.py` | uv | 5 baked 100 m ground textures -> `assets/ground/` |
| `scripts/setup/bake_site_ground.py` | uv | 6 textures of the real field: orthophoto (colour, > 1 m) × Poly Haven grass brightness (< 1 m); 15 m edge cross-fade so tiles repeat seamlessly; adds `site: true` variants to `grounds.json` |
| `scripts/setup/prepare_extra_deer.py` | uv | `assets/extra_deer/raw/*.glb` -> `clean/*.glb`: Y-up, body on +X (head forward), feet y=0, 1.52 m long without antlers; `_no_antlers` variants ("components" or height "cut" per model) |
| `scripts/setup/convert_assets.py` | Isaac Sim | Keen-Kestrel AEAC decoy GLBs -> `assets/aeac_cerf_{bois,sans_bois}.usd` (fix up-axis tag) |
| `scripts/setup/convert_props.py` | Isaac Sim | Keen-Kestrel `model.sdf` visuals -> `assets/props/*.usd` (props, 8 ear tags, Hexa + camera offset, Quaternius deer) and `extra_deer/clean/*.glb` -> `props/deer_<name>.usd`; `props.json` |
| `scripts/tools/record_gazebo_bbox.py` | ROS 2 (deer-ros image) | Records Gazebo bbox-camera frames + true boxes (test set) |
| `scripts/tools/clean_gazebo_boxes.py` | uv | Erases the green boxes Gazebo draws on the recorded test images (run once after recording) |
| `scripts/tools/isaac_session.py`, `isaac_run.py` | Isaac Sim / python3 | Keep one Isaac Sim alive and send scripts to it (fast tests) |

## Assets

- `assets/aeac_cerf_*.usd`: Keen-Kestrel AEAC decoy (with / without antlers); accessory anchors in
  Keen-Kestrel `worlds/aeac-2027/models/ancrages_cerf.json`.
- `assets/props/`: converted Keen-Kestrel props + Hexa + Quaternius deer (CC0).
- `assets/extra_deer/raw/`: downloaded / generated deer GLBs, credits in `extra_deer/CREDITS.txt` (CC-BY:
  credit authors; Meshy model from a Canadian Tire Flambeau photo: training use only). The 6 Objaverse
  models other than `2205809f…` were judged low quality and are unused.
- `assets/extra_deer/clean/`: output of `prepare_extra_deer.py` (8 models + 7 no-antler variants,
  `clean.json`, `previews/`), converted to `assets/props/deer_*.usd`. `deer_neighbor` is excluded from the
  mix: it comes out ~1.5x too big after conversion (old `KHR_materials_pbrSpecularGlossiness` model).
- `assets/ground/site_*`: real-field textures (Esri World Imagery orthophoto 2024-05-15 via Keen-Kestrel;
  Esri terms: training use, do not redistribute).
- Converted deer materials are `gltf/pbr.mdl` (`gltf_material`): colour tint = `base_color_factor`
  (the texture node's `scale` scales UVs, not colour).

## Output format

| Path | Content |
|---|---|
| `images/{train,val}/000000.jpg` | RGB 1920×1080 (JPEG quality 55–95, part of the sensor model) |
| `labels/{train,val}/000000.txt` | YOLO `class cx cy w h` normalized, class 0 = deer |
| `masks/{train,val}/000000.png` | 0 background, 1 deer (incl. what it wears) |
| `meta/{train,val}/000000.json` | everything about the frame |
| `previews/000000.jpg` | first frames with boxes |
| `dataset_info.json` | settings, D-80 specs, ranges, counts (merged over workers) |

`meta/*.json`: **camera** (zoom_ratio total, optical_zoom, digital_zoom, focal, HFOV/VFOV, `K`, position,
altitude AGL, gimbal pitch, heading, OpenCV `R_world_to_cam`/`t_world_to_cam`, aim point, slant range, GSD,
drone_view), **drone** (gimbal yaw, body yaw, tilt, tilt direction, body position, `visible_px`),
**sensor** (blur/noise/JPEG applied), **lighting**, **ground**, **scatter**, **props** (count per prop),
**deer** (model, wearing, position, yaw, in_image, bbox, visible_px, occlusion_ratio, distance).

Conventions: meters; x East, y North, z up, ground z=0; headings from East, counter-clockwise (Keen-Kestrel
`yaw_deg`); gimbal pitch negative = down; `x_cam = R_world_to_cam @ x_world + t_world_to_cam`, `pixel ~ K @ x_cam`.

## How a frame is generated

Two sources go into one dataset (same labels, same camera model, same sensor effects):

**Isaac Sim (`generate_dataset.py`, ~83 % of v5).** Each worker builds the scene ONCE (ground grid, pools of
deer / clutter / trees / people / props / turbines / poles / fences, the Hexa, the D-80 camera), renders every
material and sky once (warm-up), then for each frame:
1. **Randomize the world** (table below): weather + sky, ground texture and tint, a deer cluster (models, poses,
   tint, what they wear), ground props, people, poles, fences.
2. **Pick the view**: zoom, altitude, gimbal pitch and heading are drawn until a deer is 15-500 px long
   (`px = 1.52 m × focal / (distance × 2.9 µm)`); the camera aims near a random deer (or a prop in deer-free
   frames) with a random offset, so deer land anywhere in the image. Then the drone body around the camera
   (gimbal yaw, tilt), and the things that depend on the view: clutter over the visible ground, trees,
   turbines.
3. **Pass 1** (everything visible) = the saved image, plus its depth.
4. **Pass 2** (only the deer and what they wear visible) = depth again. A pixel is labelled "deer" if it has a
   depth in pass 2 and the same depth in pass 1 (not hidden by grass, a bush, a person...). Pixels are
   assigned to deer by back-projecting them to the ground footprint of each deer. Box = the visible pixels;
   deer with < 8 visible pixels get no box. (Depth, not Replicator's ID annotators: see `../AGENT.md`,
   "Instancing breaks labels".)
5. **Sensor model** (`sensor_effects.py`): digital-zoom resample, blur, noise, exposure, white balance,
   gamma, JPEG. Labels are unchanged (nothing moves).
6. **Save** image, YOLO label, mask, `meta/*.json` (everything drawn for that frame); 10 % of frames go to `val`.

Each worker has its own seed (`--seed` + worker index) and frame numbers, so workers never produce the same
frames.

**Gazebo (`gazebo_capture.py` → `gazebo/capture_gazebo.py` → `add_gazebo_frames.py`, ~17 % of v5).** The
Keen-Kestrel worlds `epars_t1` and `ambigu_t1` (never the test scenes `nominal_t1` / `dense_t1`), no
ArduPilot: a rig of 11 cameras (optical zoom 1-10×, ×1.26 apart) + bounding-box cameras is created once per
gz server and teleported to random views drawn with the same rules as Isaac (zoom, altitude, pitch, 15-500 px
deer, 10 % aimed away from the deer, 12 % horizon views). Each camera carries a visual-only copy of the Hexa
(legs and propellers in view). `add_gazebo_frames.py` crops the centre to the exact zoom (and the D-80
digital zoom above 10×), applies the same sensor model, converts Gazebo's deer labels 10 / 11 to class 0,
writes `gz_*` files, 10 % to `val`.

## What gets randomized

Probabilities are per frame unless stated. Constants are at the top of `generate_dataset.py` and in
`sensor_effects.py` (`SENSOR`). Nothing except the deer is labelled: everything else is there to be ignored.

| What | Range |
|---|---|
| **View type** | 15 % "drone view" (zoom 1-2.5×, pitch 3-50° down, drone tilted 12-30° forward: the landing gear shows); 12 % "horizon view" (15-35 m, 2-15° down, zoom 1-3×: sky, far trees, turbines); 73 % normal |
| Camera (normal views) | zoom 1-30× log-uniform (≤ 10× optical, then ≤ 3× digital); altitude 15-120 m; pitch 30-90° down (30 % of them 2-30°); heading 0-360° |
| Drone (Hexa body around the camera) | half hovering (tilt 0-5°), half flying (5-30°, 70 % towards the nose); gimbal yaw straight ahead 50 %, else any |
| Deer | 0-6 per cluster (radius ≤ 10 m, ≥ 2.5 m apart); 10 % of frames have none (then aimed at a prop); every model rescaled to 1.52 m nose-tail |
| Deer model | AEAC decoy ± antlers 35 %, Meshy Flambeau decoy ± antlers 35 %, 11 other realistic deer variants 25 %, Quaternius low-poly 5 %; mirrored 50 % |
| Deer colour | brightness 0.45-1.15; AEAC decoy tinted towards the Flambeau tan 70 %; 20 % "dull" grey-brown (Gazebo look) |
| Worn by the AEAC decoys (inside the box) | hat or cap 25 %, sunglasses 10 %, bandana 10 %, ear tag 25 % per ear (8 codes), leg bands 10 %, velcro 10 % |
| Ground | 40 % real competition field (6 orthophoto tiles), else 5 baked prairie textures; random offset; brightness 0.85-1.15, greener / drier tint |
| Clutter (Poly Haven) | grass 0-1 /m², bushes 0-0.03, branches 0-0.01, rocks 0-0.05 (density drawn per frame, some frames bare), over the visible ground up to 200 × 200 m, never under a deer |
| Weather / light | 50 % clear (8 HDRI skies), 25 % partly cloudy (4), 25 % overcast (grey dome); sky intensity 800-2000; HDRI rotation = sun direction (one sun, one shadow) |
| Ground props | cooler (half the time against a deer), mat, box, dung, eggs, droppings, hat / cap lying around: each 35 %, within 20 m of the cluster |
| Trees | 40 %: 0-2 shelterbelt rows + 0-12 single trees (7-12 m trees, 1-7 m shrubs) within 400 m of the aim point, ≥ 12 m from the drone |
| Wind turbines | tried in 80 % of horizon views and 50 % of others (~10 % of frames get one): 1-3, hub 65-95 m, rotor 80-115 m, up to 3 km away, never within rotor radius + 15 m of the drone |
| People | 25 %: 0-3 Isaac Sim characters (arms down), 4-40 m from the cluster |
| Poles / fences | 20 %: a line of 10-12 m wooden utility poles 40-60 m apart; 25 %: a fence (1.2 m posts every 3-5 m, 3 wires) |
| Sensor (`sensor_effects.py`) | digital-zoom resample; 20 % of non-zoomed frames a video-stream softness (÷1.3-2.2 then upscaled); focus blur 40 % (σ 0.3-1.5 px); motion blur 20 % (2-8 px); noise 50 % (σ 1-5); exposure 0.75-1.25; white balance warm/cool ±6 %, tint ±2 %; gamma 0.9-1.1; JPEG 55-95 |

History: v3 = one class `deer`; v4 = deer mix (Meshy Flambeau + 11 extra models); v5 = deer size fix, props from
their real footprints, Quaternius colour fix, darker / dull deer, trees, turbines, people, poles, fences, horizon
views, video softness, Gazebo frames with the Hexa legs. Measured in a 40-frame v5 test: trees 48 %, poles 28 %,
people 23 %, fences 20 % of frames, turbines ~10 %, sky ~12 %.

People, sky HDRIs and the turbine paint come from the NVIDIA asset server (internet needed at generation time).

## D-80 AI zoom camera (`../D80-AI-specs.pdf`)

1920×1080, 2.9 µm pixels (sensor 5.568 × 3.132 mm), focal 4.7–47 mm (HFOV 61.3° → 6.8°), 10× optical +
"equivalent digital zoom 3×" (crop + upscale). Tag reading needs ~15 px per character → ~20 m slant range at 10×.

## Measured numbers

Resource use per program (measured; plan runs with these, see "Before a big run" in `../AGENT.md`):

| Program | RAM | GPU memory |
|---|---|---|
| One Isaac Sim generator worker (or session / GUI) | ~9.8 GB peak (9.4 GB in v3) | ~4.5 GB |
| Gazebo capture servers (`gazebo_capture.py`, 11-camera rig each) | 8 servers (default) ~10 GB total; 2 servers ~2.4 GB each | 8 servers ~10 GB total; 2 servers ~2.3 GB each (never next to Isaac workers) |
| Keen-Kestrel sim (`make t1`, GUI) + ROS detector nodes | not measured | ~4 GB |
| YOLO26s / YOLOv8s training, 1280 px, batch 8 | - | ~6.5 GB |
| RT-DETR-L training, 1280 px, batch 4 | - | ~11.7 GB peak |
| RF-DETR Medium training, 1280² px, batch 2 × 4 accumulation | - | ~5.6-8.5 GB |

- Generation speed: ~1.7 frames/s per Isaac worker, ~3.2 with 2 workers.
- Training time: YOLO26s / YOLOv8s ~2-2.7 min per epoch on 12 000 images (80 epochs ≈ 2.7-3.7 h);
  RF-DETR Medium ~11.5 min per epoch; RT-DETR-L ~9.5 min per epoch.
- v2 (2000 frames, 2 classes): val mAP50 0.98, mAP50-95 0.88, no overfitting (train/val box loss 0.51/0.49).
  In Gazebo: deer found at 3–4× zoom, missed at 1× from 40 m, antler class often wrong, landing gear as deer.
- Gazebo test set (2026-11-29, 895 frames, 2182 deer; nominal_t1 nadir + dense_t1 oblique, 30 m AGL, 1×):
  Those first scores were on images WITH the green boxes Gazebo draws (see below): v2 R 0.57, v3 R 0.84.
  On cleaned images (`clean_gazebo_boxes.py`): **v3 P 0.99 / R 0.52 / AP50 0.58**, **v4 P 0.97 / R 0.16 /
  AP50 0.21**. Yet v3 and v4 score the same on BOTH synthetic val sets (mAP50 0.98-0.99 each way), and v4 is
  worse at every deer brightness / contrast in Gazebo. Likely cause: the Gazebo deer is the AEAC mesh only,
  which is 84 % of v3's deer but 35 % of v4's. Gazebo = one mesh in a 3rd renderer, not reality: it does not
  say which model is better on the real decoy. Landing gear not tested (slow passes, little tilt).

## v5 results (2026-12-01)

- Training: 80 epochs, best epoch 66; synthetic val (Isaac + Gazebo) mAP50 0.971, mAP50-95 0.796; train / val box
  loss 0.74 / 0.76 (no overfitting).
- Gazebo test set (eval_gazebo/, nominal_t1 + dense_t1): **v5 P 0.994 / R 0.956 / AP50 0.966** (v3 R 0.52, v4 R 0.16).
  Misses: almost only deer < 15 px (8/85 found); 15-60 px: 2076/2096. Caveat: the Gazebo training frames share
  the test's terrain, orthophoto and decoy mesh (other scenes), so this score flatters v5.
- Live sim (Keen-Kestrel `make t1 GUI=0`, D-80 gimbal camera 1280x720, scripts/tools/eval_flights.py, frames scored
  with score_frames.py, results in eval_live/v5_vs_v3_2026-12-01/), frames with >= 1 detection:
  deer passes 35 m, 45 deg 1x: v5 89/121 (~4 deer/frame) vs v3 13/121; nadir 1x: v5 64/97 vs v3 1/97 (v5 finds
  ~5 of ~7 deer in view). Fast flight 12 m/s away from the deer, gimbal -30/-45 deg, landing gear + propellers
  filling the top of the image: **v5 0/172 false positives** (live node 5/2246 images), v3 34/172. Facing the 2
  wind turbines (0 / -8 deg, 1x / 3x): v5 2/125 frames (tiny low-confidence boxes on the horizon, not on the
  turbine or the drone), v3 3/125. The live ROS node gives the same rates as offline scoring.
- Not measured: real images. The 3x pass of eval_flights.py was badly aimed (deer at the image edge).

## Lessons learned
- Other models (2026-12-01): `train.py --model yolov8s.pt` / `--model rtdetr-l.pt` (Ultralytics). RT-DETR checkpoints
  need Ultralytics' `RTDETR` class, not `YOLO` (different post-processing): train.py, evaluate_gazebo.py,
  score_frames.py and the ROS node pick it when the path / run name contains "rtdetr", so keep "rtdetr" in run names.

- (2026-11-30) **Moving the repo broke 15 of 17 deer models + the ear tags silently**: `convert_props.py` wrote
  ABSOLUTE references (`assets/props/*.usd` -> `glb/*.usd`); after the move they loaded empty, the size fix
  divided by an empty bbox (scale -0.0) and those deer never appeared. Fixed in place (relative `./glb/...`)
  and in `convert_props.py`. Check the startup line `Deer model scale ...`: every value must be ~0.7-1.0.
- (2026-11-30) **Poly Haven clutter had no materials since v3** (blue-grey rocks, untextured grass): referencing
  a variant prim drops its material binding (`<root>/_materials` is outside the referenced prim). `make_pool`
  now references the whole file in a per-variant in-memory layer (other variants deactivated) and uses the
  UsdPreviewSurface output (RTX's MaterialX version of these materials renders the rocks black).
- (2026-11-30) Tree models cost RAM: tree_small_02 (4.6 M polygons) + fir_sapling_medium pushed one worker past
  16 GB; island_tree_02 + searsia_lucida keep it at 9.4-9.7 GB (= v4).
- Gazebo: creating + removing camera models every batch crashes the server after ~15-30 batches (Ogre2
  "node definition 'AutoGen [Hash ...]' already exists") and deer can vanish from frames before that: create the
  cameras ONCE and move them (`/world/<w>/set_pose_vector`, works on static models). `create` reads its
  `sdf_filename` asynchronously: one file per model, and wait until `gz model --list` shows them.
- Gazebo: a camera's `horizontal_fov` must be >= 0.1 rad (30x zoom would be 0.04): render the optical FOV and
  crop for the digital zoom (that is also what the D-80 does). One medicine_hat gz server ~1.1 GB RAM.
- (2026-12-01) **Never run the Gazebo capture next to the Isaac workers: the GPU memory runs out.** 2 Isaac
  workers (~4.5 GB GPU each) + 4 gz capture servers (22 cameras at 1080p each) -> `ERROR_OUT_OF_DEVICE_MEMORY` in
  RTX, both Isaac workers crashed at ~900 frames. RAM was fine (13 GB free): check `nvidia-smi` too, not only
  `MemAvailable`. Run them one after the other (README "Generate and train back to back"). (`generate_parallel.py` also read
  the workers' output as strict UTF-8 and its log threads died on the crash reports: now `errors="replace"`.)
- (2026-12-01) Right after the Gazebo capture, the 8 gz servers take ~1 min to give their RAM back:
  `generate_parallel.py` refused 2 Isaac workers at 22.9 GB free (needs 2 x 10 + 3 GB). Fixed in
  `generate_parallel.py`: it now waits up to 3 min for the RAM and for a nearly empty GPU (< 2 GB used) before
  checking. After such a stop, `gazebo_raw/` is still good: delete only the partial dataset folder and rerun from
  `generate_parallel.py` (README chain without its first line).
- Shell: in `A && B && cmd &`, the `&` backgrounds the whole && chain (exports included). Use `A && B; cmd &`.
- Isaac people: the `Isaac/People/Animations/*.skelanim.usd` clips use another rig (81 joints, other names) than
  the characters (Reallusion, 101 joints, `RL_BoneRoot/...`): Isaac retargets them at runtime, a plain UsdSkel
  binding does nothing -> T-pose. `arms_down_pose` builds a one-frame pose from the character's own rest pose.
  Also: a skeleton binding changed between frames only shows one render later: bind once, at build time.

- Meters everywhere; set the camera near clip (5 cm here: landing gear 0.5 m from the lens).
- Keen-Kestrel GLBs are already Z-up (fix the tag only); downloaded glTF are really Y-up (rotate).
- Warm up materials/skies before capturing (async loading → half-loaded frames).
- HDRI contains the sun: no extra sun light (double shadows).
- Instanced clutter breaks Replicator label annotators (6.0.1) → labels from depth in a 2nd pass with only the
  deer (and what they wear) visible.
- One 20 km ground quad → float precision → diamond texture mosaic. Use a grid of quads.
- Debug prints in parallel workers: use `flush=True` / `PYTHONUNBUFFERED` or nothing shows until the end.
- Untextured glTF materials (Quaternius) keep their colour in `base_color_factor`: tint by MULTIPLYING it,
  never by setting it (first v4 run: white Quaternius deer).
- Deer size: the generator rescales every model to 1.52 m nose to tail at load (CONOPS Flambeau decoy:
  152 cm long, 104 cm at the withers, 147 cm at the antler tips). `prepare_extra_deer.py` measures the body
  below the neck only, so the extra models came out ~20 % too long before that fix.
- Props are placed from each model's real footprint (bounding box), not Keen-Kestrel's ground anchors: those
  fit the AEAC decoy only, and the cooler's origin is on its edge, not its centre.

## Known limitations

- 2 m ground texture repeat faintly visible; grass models are green only.
- Clutter only 200 m × 200 m around the aim point: far ground near the horizon is bare texture.
- Deer-free frames are often plain ground at high zoom (low value): aim them at a prop instead (v4).
- Synthetic val can't measure the sim-to-real gap: needs a Gazebo test set and real decoy photos.
- Turbines: 37 % are within 150 m of the drone (median 214 m); on the real field they are ~1 km away.

## Gazebo test set (eval_gazebo/, git-ignored)

Recorded without Keen-Kestrel's `make dataset` (it needs the `aeac/mavros` image, built by another repo):
1. `make gazebo GUI=0 DRONE=hexa CAMERA=bbox REPERES=0 SCENE=aeac-2027/scenes/<scene>.json` in Keen-Kestrel;
   wait for "EKF3 IMU0 is using GPS" in its log.
2. Recorder: `docker run -d --rm --name kk-eval-rec --network host -e ROS_DOMAIN_ID=3 -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
   -e ROS_LOCALHOST_ONLY=0 -e HOME=/tmp -u $(id -u):$(id -g) -v $PWD:/w --entrypoint bash deer-ros:latest -c
   'source /opt/ros/humble/setup.bash; python3 /w/scripts/tools/record_gazebo_bbox.py /w/eval_gazebo/<name>'`.
3. Flight: `docker exec kk-gazebo bash -lc "source /opt/ros/humble/setup.bash && cd /ardu_ws/worlds &&
   python3 -u vol_dataset.py medicine_hat aeac-2027/scenes/<scene>.json --tangage=-90"` (prints ENREGISTREMENT_FIN).
4. Stop: `docker kill -s INT kk-eval-rec`, then in kk-gazebo `pkill -INT -f "ros2 launch"` and kill gz/arducopter.
5. `uv run scripts/tools/clean_gazebo_boxes.py`: in CAMERA=bbox mode /rgb is the bounding-box camera's
   `bbox_image`, with every deer box DRAWN in green. Scoring on it is biased (v3 0.84 recall vs 0.52 clean).
   The tool inpaints the green lines; originals go to `eval_gazebo/_raw/`.
Don't run anything heavy alongside (Gazebo slows down; the recorder uses sim time, so data stays valid).

## Next steps (v5 plan, 2026-11-29)

Status (2026-12-01): v5 generated + trained (`runs/yolo26s_1280_v5`), see "v5 results" above; points 1-4 below
done (2: turbines, trees, people, poles, fences; no vehicles: no model available); landing-gear test in Gazebo
done (no false positive). v5 is the default model of deer_detection_ros2 (2026-12-01). Still to do: real decoy images.
Before: v3 = default model in `deer_detection_ros2`. v4 trained (`runs/yolo26s_1280_v4`) but worse in
Gazebo (clean test set: v3 R 0.52, v4 R 0.16; both mAP50 ~0.98 on either synthetic val set). Hand-flying in
Gazebo with v3: a wind turbine detected as deer, deer only found once zoomed in (~40 px or more).

Diagnosis (measured):
- Not deer SIZE: Gazebo deer are 23-47 px (median 33) at the model input; 52 % of v4 training deer are
  15-60 px. Inference at 1920 instead of 1280 does not help (`IMGSZ=1920`: v3 0.50 vs 0.52 recall).
- It is APPEARANCE: the model learned how small deer look in Isaac; Gazebo renders them darker, less
  detailed, on a blurrier ground. Zooming in gives enough detail to bridge that gap.
- Turbine: the real Medicine Hat site has 2 (Gamesa G90: 78 m tower, 90 m rotor; Keen-Kestrel
  `worlds/medicine_hat/site.json`). Nothing tall or pole-like in our dataset -> never learned to ignore them.

Plan, by expected impact:
1. **Gazebo images in training, from scenes NOT used for testing** (`test_03_epars_t1`, `test_04_ambigu_t1`,
   `t1_cimetiere_sud`; keep `nominal_t1` + `dense_t1` = `eval_gazebo/` as the test set). A 2nd renderer makes
   the model learn the deer's shape, not Isaac's look. Record with the procedure above (recorder +
   `vol_dataset.py`, vary `--tangage`, altitude), then `clean_gazebo_boxes.py`, convert to YOLO labels
   (labels 10/11 -> class 0) and merge ~10-20 % into the Isaac dataset.
2. **Turbines and tall structures as hard negatives in Isaac**: turbine at real size (tower, nacelle,
   3-blade rotor, white, long shadow) placed at random, often far / near the image edge; also poles, fences,
   vehicles, people if assets are available.
3. **More varied small-deer appearance in Isaac**: darker / less textured deer (stronger brightness range,
   occasional flat colour), and sometimes render at lower resolution then upscale (soft Gazebo / video look).
4. Already in the generator: deer size fix (all models 1.52 m nose-tail), props from real footprints,
   Quaternius colour fix.

Caveat: 1 and 3 raise the Gazebo score partly by getting closer to Gazebo; that does not prove real-world
gains. **Real images of a real decoy stay the deciding test** (buy a Flambeau decoy, film it from a drone, or
from a height with a phone, at several distances; ~50 labelled images = a real test set).

v6 ideas (2026-12-01, discussed, not done):
- Trees: 40 % of the frames and up to the deer is more than the real field (open prairie, trees at most in rows
  at the edges). Lower to ~20 % and keep them >= 50 m from the deer (background / horizon); keep ground clutter.
- Check what is really on the field (images of the site, even without decoys) before more scene changes.

Other:
- Decide the AEAC-mesh share of the deer mix only after real images (Gazebo favours it: it is its only deer).
- Landing-gear test in Gazebo: fast forward flight (teleop) with the gimbal at -30..-45°, 1× zoom.
- Scan the real Flambeau decoy instead of the Meshy model.
- Move 04 + 05 into their own (private) repo once nothing is running: CONOPS / D-80 PDFs and
  training-only assets (Esri ortho, Meshy model) should not land in the public lab repo.

## Option discussed: human-in-the-loop instead of (or with) YOLO (2026-11-29)

CONOPS Task 1 facts: manual / semi-autonomous operation is allowed (5.1 h); nothing scores autonomous
detection. Detection is scored on total count (5), deer per 10 m cluster (10), tag IDs (20) and the
anomaly description (5), times x1.0-x1.5 for submitting the report early. Positions are not reported, only
needed to form clusters (~2-3 m accuracy is enough).
Recommended path: build the **click-to-geolocate UI** first (operator clicks a deer on the video ->
camera ray from drone GPS + attitude + gimbal angles + zoom, intersected with the ground -> deer position;
clicks within ~2-3 m merged across frames; automatic 10 m clustering and count; tag code typed next to the
deer; one-button .txt report). It is needed with YOLO too (geolocation, dedup, clustering, report), works
even if the model fails on real images, and tag reading (20 pts) needs a human anyway. YOLO then becomes an
optional overlay that suggests candidates for the operator to confirm (fewer misses, no false positives
in the report).
