# AEAC deer dataset (Gazebo + Isaac Sim 6) → YOLO

Synthetic images of AEAC 2027 deer decoys seen by the drone's D-80 zoom camera, labelled for YOLO (one
class: `deer`), and the training script. Details (what is randomized, file formats, lessons learned):
[`AGENT.md`](AGENT.md).

## Requirements

- Memory: RAM and GPU needs are given per step below; check what is free before big runs (`../AGENT.md`)
- [Isaac Sim 6](https://github.com/isaac-sim/IsaacSim) (its `python.sh` runs the generator)
- [uv](https://docs.astral.sh/uv/) (training and asset preparation)
- The Keen-Kestrel repository (Gazebo sim with the AEAC models: decoys, props, Hexa drone)

```bash
cd deer_dataset_generation
export ISAAC_PY=/path/to/isaac-sim/python.sh      # Isaac Sim's Python (runs the generator)
export KEEN_KESTREL=/path/to/Keen-Kestrel          # the Keen-Kestrel repository
```

## 1. Prepare the assets (once, `scripts/setup/`)

Extra deer models are not in the repository (licences, size): download the ones listed in
`assets/extra_deer/CREDITS.txt` into `assets/extra_deer/raw/` (file names as in `MODELS` of
`scripts/setup/prepare_extra_deer.py`).

```bash
uv run scripts/setup/download_assets.py      # Poly Haven CC0 ground textures, grass, bushes, rocks
uv run scripts/setup/bake_ground.py          # 5 prairie ground textures (100 m x 100 m)
uv run scripts/setup/bake_site_ground.py     # 6 textures of the real competition field (Keen-Kestrel orthophoto)
uv run scripts/setup/prepare_extra_deer.py   # extra deer GLBs (assets/extra_deer/raw): scale/orient, no-antler variants
$ISAAC_PY scripts/setup/convert_assets.py    # Keen-Kestrel AEAC decoys -> assets/*.usd
$ISAAC_PY scripts/setup/convert_props.py     # Keen-Kestrel props, ear tags, Hexa drone -> assets/props/
```

## 2. Capture the Gazebo frames (`scripts/gazebo_capture.py`)

A virtual D-80 camera is spawned at random poses around the deer in the Keen-Kestrel Gazebo world, with a
static copy of the Hexa around it, so its landing gear and propellers show up in some frames (~15 % of views are
picked for that). No flying drone, no ArduPilot: the camera is teleported. Parallel gz servers in the `kk-gazebo` container (started with `make up` in Keen-Kestrel if
needed). Scenes `epars_t1` + `ambigu_t1` only: `nominal_t1` / `dense_t1` are the Gazebo test set (step 6).

```bash
python3 scripts/gazebo_capture.py --frames 1000 --workers 4 --output gazebo_raw   # 1000 PER SCENE: 2000 frames
```

`--workers` = gz servers per scene, all running at once (2 scenes x 4 = 8 servers). Measured: 8 servers use
~10 GB of RAM and ~10 GB of GPU memory in total (~1.2 GB each; with only 2 servers, ~2.4 GB each), ~5
frames/s together: ~7 min for 2000 frames. The script refuses to start without enough free RAM.

## 3. Generate the Isaac Sim dataset (`scripts/generate_parallel.py`)

```bash
python3 scripts/generate_parallel.py --workers 2 --frames 10000 --seed 42 --output dataset
```

Runs several Isaac Sim workers (`scripts/generate_dataset.py`), shows their progress, merges the result.
Each worker needs ~10 GB of RAM and ~4.5 GB of GPU memory: 2 workers need ~23 GB of free RAM. The script
refuses more workers than the free memory allows and caps each worker's memory. ~1.7 frames/s per worker.
How a frame is made and everything that is randomized: [`AGENT.md`](AGENT.md), "How a frame is generated".

**After step 2, never at the same time**: gz servers and Isaac workers together run out of GPU memory.
`generate_parallel.py` waits up to 3 min for the RAM and GPU the gz servers are still giving back.

Quick test with one process: `$ISAAC_PY scripts/generate_dataset.py --frames 10 --output /tmp/test`
(`--gui` keeps the last scene open in Isaac Sim). Check `<output>/previews/` (boxes drawn).

## 4. Add the Gazebo frames to the dataset (`scripts/add_gazebo_frames.py`)

```bash
uv run scripts/add_gazebo_frames.py --dataset dataset --raw gazebo_raw
```

Digital zoom, the same sensor effects as the Isaac frames, YOLO labels; 10 % to val. Boxes drawn on a few
frames in `<dataset>/previews_gazebo/`.

## 5. Train (`scripts/train.py`)

```bash
uv run scripts/train.py --data dataset/data.yaml --name yolo26s_1280
```

YOLO26s at 1280 px (~6.5 GB of GPU memory); result in `runs/<name>/weights/best.pt` (used by
`../deer_detection_ros2`, `make up RUN=<name>`). `--epochs 5` for a smoke test. Other models (YOLOv8s,
RT-DETR, RF-DETR): see `AGENT.md`.

## 6. Score on the Gazebo test set (`scripts/evaluate_gazebo.py`)

```bash
uv run scripts/evaluate_gazebo.py yolo26s_1280
```

Several run names compare models side by side. Precision / recall / AP50 on frames recorded in the
Keen-Kestrel Gazebo sim with true deer boxes (`eval_gazebo/`, not in the repository: see `AGENT.md` to record
it). Worst frames in `eval_gazebo/results/`.

## Everything back to back

The whole chain (how the current default model was made), each step only if the previous one succeeded
(`&&`); `tee` keeps a log:

```bash
mkdir -p logs && {
python3 scripts/gazebo_capture.py --frames 1000 --workers 4 --seed 50 --output gazebo_raw &&
python3 scripts/generate_parallel.py --workers 2 --frames 10000 --seed 50 --output dataset &&
uv run scripts/add_gazebo_frames.py --dataset dataset --raw gazebo_raw &&
uv run scripts/train.py --data dataset/data.yaml --name yolo26s_1280 &&
uv run scripts/evaluate_gazebo.py yolo26s_1280
} 2>&1 | tee logs/dataset_$(date +%Y%m%d_%H%M).log
```

The output folders must not exist yet (the workers add to a folder, they never empty it). About 7 min of
Gazebo, 1 h of Isaac, 3-4 h of training.

## Output

`<dataset>/images|labels|masks|meta/{train,val}/`, `previews/`, `data.yaml`, `dataset_info.json`,
`logs/worker_k.log`. Generated data, assets and runs are git-ignored.
