"""Generate a dataset with several Isaac Sim processes at once (plain Python, no Isaac Sim import).

    python3 scripts/generate_parallel.py --workers 3 --frames 6000 --seed 42 --output dataset_v3

Why: one generator process is limited by a single CPU core (Python + USD edits + image encoding), while
the GPU waits about half the time. Several processes keep the GPU busy. Each worker:
  - runs generate_dataset.py on its own slice of frame numbers (worker k: frames k*N ... k*N + N-1),
  - uses its own seed (seed + k), so the workers produce different scenes,
  - writes into the same output folder (file names never collide).
Logs: every worker's progress lines and errors are printed here, prefixed with [w0], [w1]...
(--verbose prints everything, including Isaac Sim's own warnings). The full log of each worker is
also kept in <output>/logs/worker_k.log.
At the end, the workers' summaries are merged into dataset_info.json and data.yaml is written (last).

Memory (measured): one worker peaks at ~9.8 GB of RAM and ~4.5 GB of GPU memory. RAM is usually the limit
(~23 GB free for 2 workers). So:
  - before starting, we check that workers x WORKER_RAM_GB fits in the memory available right now;
  - each worker runs in its own memory-capped cgroup (systemd-run): if one goes over WORKER_RAM_CAP_GB it
    is killed alone (that part of the dataset is then missing) instead of freezing the whole PC.
Close Gazebo / the Isaac Sim GUI / other Isaac sessions first.
"""

import argparse
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# Isaac Sim's Python (the workers need it). Set ISAAC_PY if Isaac Sim is installed elsewhere.
ISAAC_PY = os.path.expanduser(os.environ.get("ISAAC_PY", "~/workspace/IsaacSim/_build/linux-x86_64/release/python.sh"))

parser = argparse.ArgumentParser()
parser.add_argument("--workers", type=int, default=3)
parser.add_argument("--frames", type=int, default=2000, help="total frames, split between workers")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--output", default=os.path.join(HERE, "..", "dataset"))
parser.add_argument("--previews", type=int, default=40, help="total previews, split between workers")
parser.add_argument("--verbose", action="store_true", help="print every log line, not only progress/errors")
args = parser.parse_args()
output = os.path.abspath(args.output)
if not os.path.exists(ISAAC_PY):
    sys.exit(f"Isaac Sim Python not found: {ISAAC_PY}\nexport ISAAC_PY=/path/to/isaac-sim/python.sh")

# Memory safety (see the docstring).
WORKER_RAM_GB = 10      # what to reserve per worker (measured peak 9.4 GB)
WORKER_RAM_CAP_GB = 11  # hard cap per worker: above this, the kernel kills that worker only
KEEP_FREE_GB = 3        # left for the desktop
GPU_BUSY_MB = 2000      # other programs on the GPU above this: wait (each worker needs ~4.5 GB of GPU memory)
WAIT_S = 180            # how long to wait for the RAM / GPU to be freed before giving up


def free_ram_gb():
    with open("/proc/meminfo") as f:
        return int(re.search(r"MemAvailable:\s+(\d+)", f.read()).group(1)) / 1e6


def gpu_used_mb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.split()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return 0  # no nvidia-smi: cannot check, do not block


# Started right after a Gazebo capture, the gz servers need ~1 min to give their RAM back (2 workers were once
# refused at 22.9 GB free for 23 needed), and Isaac must not share the GPU with them (both workers once crashed
# out of GPU memory). So wait up to WAIT_S for enough RAM and a nearly empty GPU before deciding.
needed_gb = args.workers * WORKER_RAM_GB + KEEP_FREE_GB
start_wait = time.time()
while (free_ram_gb() < needed_gb or gpu_used_mb() > GPU_BUSY_MB) and time.time() - start_wait < WAIT_S:
    if time.time() - start_wait < 1:
        print(f"waiting for free memory: {free_ram_gb():.0f} GB RAM free (need {needed_gb}), "
              f"GPU {gpu_used_mb()} MB used (need < {GPU_BUSY_MB})...", flush=True)
    time.sleep(5)
if gpu_used_mb() > GPU_BUSY_MB:
    sys.exit(f"The GPU is busy ({gpu_used_mb()} MB used): stop Gazebo / Isaac Sim / other GPU programs first.")
available_gb = free_ram_gb()
max_workers = int((available_gb - KEEP_FREE_GB) // WORKER_RAM_GB)
if args.workers > max_workers:
    sys.exit(f"Not enough free memory for {args.workers} workers: {available_gb:.0f} GB available, each worker "
             f"needs ~{WORKER_RAM_GB} GB (+{KEEP_FREE_GB} GB for the desktop) -> at most {max(max_workers, 0)}.\n"
             "Close Gazebo / Isaac Sim / Docker containers, or use fewer --workers.")
use_cgroup = shutil.which("systemd-run") is not None
print(f"{available_gb:.0f} GB RAM available, {args.workers} worker(s), "
      f"{'capped at ' + str(WORKER_RAM_CAP_GB) + ' GB each' if use_cgroup else 'NO memory cap (systemd-run missing)'}")
os.makedirs(os.path.join(output, "logs"), exist_ok=True)

# Lines worth showing in the terminal (the rest is Isaac Sim / Kit chatter, kept in the log files).
IMPORTANT = re.compile(r"^\[\d+/\d+\]|Warm-up|Counts:|Traceback|Error|error:|Exception|^\s+File |Killed")
print_lock = threading.Lock()


def follow(k, process, log):
    """Copy a worker's output to its log file, and the important lines to the terminal."""
    for line in process.stdout:
        log.write(line)
        log.flush()
        if args.verbose or IMPORTANT.search(line):
            with print_lock:
                print(f"[w{k}] {line.rstrip()}", flush=True)


# 1. Start the workers.
per_worker = math.ceil(args.frames / args.workers)
workers = []
for k in range(args.workers):
    start = k * per_worker
    count = min(per_worker, args.frames - start)
    if count <= 0:
        break
    log = open(os.path.join(output, "logs", f"worker_{k}.log"), "w")
    command = [ISAAC_PY, os.path.join(HERE, "generate_dataset.py"), "--part",
               "--frames", str(count), "--start-index", str(start), "--seed", str(args.seed + k),
               "--output", output, "--previews", str(math.ceil(args.previews / args.workers))]
    if use_cgroup:  # run inside a memory-capped scope; no swap either, so it fails fast instead of crawling
        command = ["systemd-run", "--user", "--scope", "--quiet", f"--unit=deer-worker-{k}-{os.getpid()}",
                   "-p", f"MemoryMax={WORKER_RAM_CAP_GB}G", "-p", "MemorySwapMax=0"] + command
    # errors="replace": crash reports print binary bytes; without it the log thread died on them.
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1,
                               env={**os.environ, "PYTHONUNBUFFERED": "1"})  # lines arrive as they're printed
    thread = threading.Thread(target=follow, args=(k, process, log), daemon=True)
    thread.start()
    workers.append((k, process, thread))
    print(f"worker {k}: frames {start}-{start + count - 1}, seed {args.seed + k}, "
          f"log {os.path.join(output, 'logs', f'worker_{k}.log')}", flush=True)

# 2. Overall progress every minute (count images on disk) until every worker has exited.
start_time = time.time()
last_report = start_time
while any(process.poll() is None for _, process, _ in workers):
    time.sleep(2)
    if time.time() - last_report >= 60:
        last_report = time.time()
        done = len(glob.glob(os.path.join(output, "images", "*", "*.jpg")))
        elapsed = time.time() - start_time
        rate = done / elapsed if done else 0
        eta = (args.frames - done) / rate if rate else float("nan")
        with print_lock:
            print(f"==== {done}/{args.frames} frames, {rate:.2f} frames/s, about {eta / 60:.0f} min left ====",
                  flush=True)
for _, _, thread in workers:
    thread.join()

# 3. Check the workers. Isaac Sim can exit with code 0 after a Python error, so look for each summary file.
parts = sorted(glob.glob(os.path.join(output, "parts", "info_*.json")))
if len(parts) != len(workers):
    for k, process, _ in workers:
        print(f"worker {k}: exit code {process.returncode}, see {os.path.join(output, 'logs', f'worker_{k}.log')}")
    sys.exit(f"Only {len(parts)}/{len(workers)} workers finished: dataset incomplete, data.yaml NOT written.")

# 4. Merge the summaries (all workers share the same settings, only frames/seeds/counts differ).
infos = [json.load(open(p)) for p in parts]
info = infos[0]
info["frames"] = sum(i["frames"] for i in infos)
info["seed"] = [i["seed"] for i in infos]
counts = info["counts"]
for other in infos[1:]:
    for key, value in other["counts"].items():
        if isinstance(value, dict):  # e.g. boxes per class, deer per model
            for name, n in value.items():
                counts[key][name] += n
        else:
            counts[key] += value
with open(os.path.join(output, "dataset_info.json"), "w") as f:
    json.dump(info, f, indent=2)

# 5. data.yaml last: train.py waits for it, so it only appears when the whole dataset is complete.
with open(os.path.join(output, "data.yaml"), "w") as f:
    # No "path:" line: Ultralytics then uses the folder holding data.yaml, so the dataset works wherever it is
    # copied (an absolute path breaks on another machine; a relative one is read from the current directory).
    f.write("train: images/train\nval: images/val\nnames:\n")
    for class_id, name in info["classes"].items():
        f.write(f"  {class_id}: {name}\n")
print(f"Done in {(time.time() - start_time) / 60:.1f} min. Counts: {json.dumps(counts)}")
