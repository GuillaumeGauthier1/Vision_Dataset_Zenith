#!/usr/bin/env python3
"""Capture Gazebo training frames (D-80 camera teleported around the deer) with parallel workers.

    python3 scripts/gazebo_capture.py --frames 1000                          # epars_t1 + ambigu_t1, 4 workers each
    python3 scripts/gazebo_capture.py --scenes ambigu_t1 --workers 2 --frames 200 --output gazebo_raw

Plain python3 on the host (no uv needed). Uses the Keen-Kestrel container (`make up`, image keen-kestrel):
  - builds the scene's world if missing (`make world`, writes only into Keen-Kestrel's build/ folder);
  - per worker: one headless `gz sim` server on that world, in its own GZ_PARTITION (workers do not see
    each other's topics), kept open for the whole run, + scripts/gazebo/capture_gazebo.py next to it;
  - workers share the frames of their scene; each writes <output>/<scene>_w<k>/ (jpg + json).
Then: uv run scripts/add_gazebo_frames.py --dataset <dataset> (digital zoom, sensor effects, YOLO labels).

Scenes nominal_t1 and dense_t1 are the Gazebo TEST set (eval_gazebo/): refused here, so the test stays fair.
Stop Isaac Sim first: a gz server takes ~GZ_WORKER_RAM_GB of RAM.
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
KK = os.path.expanduser(os.environ.get("KEEN_KESTREL", "~/Documents/zenith/Keen-Kestrel"))
CONTAINER = "kk-gazebo"
SITE = "medicine_hat"
TEST_SCENES = {"nominal_t1", "dense_t1"}
GZ_WORKER_RAM_GB = 1.5  # measured 2026-11-30: 4 medicine_hat gz servers rendering 12 1080p sensors each = 4.5 GB

parser = argparse.ArgumentParser()
parser.add_argument("--scenes", nargs="+", default=["epars_t1", "ambigu_t1"])
parser.add_argument("--frames", type=int, default=1000, help="frames per scene")
parser.add_argument("--workers", type=int, default=4, help="parallel gz servers per scene (~1.5 GB RAM each)")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--output", default=os.path.join(ROOT, "gazebo_raw"))
args = parser.parse_args()
args.output = os.path.abspath(args.output)

if TEST_SCENES & set(args.scenes):
    sys.exit(f"{sorted(TEST_SCENES & set(args.scenes))}: Gazebo test-set scenes (eval_gazebo/), not for training")
n_workers = args.workers * len(args.scenes)
with open("/proc/meminfo") as f:
    free_gb = int(next(l for l in f if l.startswith("MemAvailable")).split()[1]) / 1024 ** 2
if n_workers * GZ_WORKER_RAM_GB + 2 > free_gb:
    sys.exit(f"{n_workers} workers need ~{n_workers * GZ_WORKER_RAM_GB + 2:.0f} GB free, only {free_gb:.1f} GB: "
             "stop Isaac Sim / close apps, or use fewer --workers")


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)


# 1. Container up, worlds built.
run(["make", "-C", KK, "--no-print-directory", "up"], stdout=subprocess.DEVNULL)
scene_files = {}
for scene in args.scenes:
    found = glob.glob(os.path.join(KK, "worlds", "aeac-2027", "scenes", f"test_*_{scene}.json")) or \
        glob.glob(os.path.join(KK, "worlds", "aeac-2027", "scenes", f"{scene}.json"))
    if not found:
        sys.exit(f"scene {scene} not found in Keen-Kestrel worlds/aeac-2027/scenes/")
    stem = os.path.basename(found[0])[:-5]
    scene_files[scene] = stem
    if not os.path.exists(os.path.join(KK, "worlds", SITE, "build", f"world_{stem}_clean.sdf")):
        print(f"building the world of {scene} (make world, a few minutes)...", flush=True)
        run(["make", "-C", KK, "--no-print-directory", "world", f"SCENE={scene}", "REPERES=0"])

run(["docker", "exec", CONTAINER, "mkdir", "-p", "/tmp/deer_capture"])
run(["docker", "cp", os.path.join(HERE, "gazebo", "capture_gazebo.py"), f"{CONTAINER}:/tmp/deer_capture/"])

# Same environment as Keen-Kestrel's `make photos` (ROS, ardupilot_gazebo and the site's models).
ENV = ("source /opt/ros/humble/setup.bash && if [ -f /ardu_ws/install/setup.bash ]; then "
       "source /ardu_ws/install/setup.bash; export SDF_PATH=${SDF_PATH:+$SDF_PATH:}/ardu_ws/install/ardupilot_gazebo/share "
       "GZ_SIM_RESOURCE_PATH=${GZ_SIM_RESOURCE_PATH:+$GZ_SIM_RESOURCE_PATH:}/ardu_ws/install/ardupilot_gazebo/share; fi && "
       f"export GZ_SIM_RESOURCE_PATH=$GZ_SIM_RESOURCE_PATH:/ardu_ws/worlds/{SITE}/build/models"
       f"$(cat /ardu_ws/worlds/{SITE}/build/resource_paths 2>/dev/null)")


def worker(scene, k, frames, seed, failures):
    tag = f"{scene}_w{k}"
    world = f"/ardu_ws/worlds/{SITE}/build/world_{scene_files[scene]}_clean.sdf"
    out = f"/tmp/deer_capture/{tag}"
    # The gz server lives as long as this shell: started in the background, killed by the trap at the end.
    # `;` (not `&&`) before `setsid ... &`: otherwise the trailing `&` would put the whole && chain, exports
    # included, in the background, and the rest would run without the environment / partition.
    script = (f"{ENV} && export GZ_PARTITION=deer_{tag} && rm -rf {out} || exit 1; "
              f"setsid gz sim -s -r {world} > /tmp/deer_capture/gz_{tag}.log 2>&1 & GZ=$!; "
              f"trap 'kill -- -$GZ 2>/dev/null' EXIT; "
              f"for i in $(seq 180); do gz topic -l 2>/dev/null | grep -q /world/{SITE}/stats && break; sleep 1; done; "
              f"[ $i -lt 180 ] || {{ echo 'gz server did not start'; exit 1; }}; "
              f"python3 -u /tmp/deer_capture/capture_gazebo.py {SITE} /ardu_ws/worlds/aeac-2027/scenes/{scene_files[scene]}.json "
              f"{out} --frames {frames} --seed {seed} --prefix {tag}_")
    # A server sometimes never renders (seen once with 8 servers starting together): restart it once.
    for attempt in (1, 2):
        process = subprocess.Popen(["docker", "exec", CONTAINER, "bash", "-lc", script],
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        last_lines = []
        for line in process.stdout:
            last_lines = (last_lines + [line.rstrip()])[-30:]
            if line.startswith(("[", "done", "batch", "Traceback", "set_pose", "could not", "3 timeouts")) \
                    or "deer," in line or "Error" in line:
                print(f"{tag}: {line.rstrip()}", flush=True)
        if process.wait() == 0:
            break
        print(f"{tag} FAILED (attempt {attempt}/2), last lines:\n  " + "\n  ".join(last_lines[-8:]), flush=True)
    else:
        failures.append(tag)
        return
    os.makedirs(args.output, exist_ok=True)
    shutil.rmtree(os.path.join(args.output, tag), ignore_errors=True)  # else docker cp nests the new folder in it
    run(["docker", "cp", f"{CONTAINER}:{out}", os.path.join(args.output, tag)])


start = time.time()
threads, failures = [], []
for s, scene in enumerate(args.scenes):
    for k in range(args.workers):
        frames = args.frames // args.workers + (k < args.frames % args.workers)
        seed = args.seed * 1000 + s * 100 + k  # different views per worker, reproducible
        threads.append(threading.Thread(target=worker, args=(scene, k, frames, seed, failures)))
        threads[-1].start()
        time.sleep(5)  # stagger the server starts (loading the terrain is the slow part)
for t in threads:
    t.join()
if len(failures) * 2 > len(threads):  # most workers failed: something is really wrong
    sys.exit(f"workers failed: {failures} (logs: docker exec {CONTAINER} cat /tmp/deer_capture/gz_<worker>.log)")
if failures:  # a few lost workers only mean fewer Gazebo frames
    print(f"WARNING: workers failed, their frames are missing: {failures}", flush=True)
total = len(glob.glob(os.path.join(args.output, "*", "*.jpg")))
print(f"Done in {(time.time() - start) / 60:.1f} min: {total} frames in {args.output}", flush=True)
