"""Run a script inside the running Isaac Sim session (see isaac_session.py) and print its output.

    python3 scripts/tools/isaac_run.py scripts/generate_dataset.py --frames 3 --output /tmp/test

Plain Python (no Isaac Sim needed). Exits with code 1 if the script raised an exception.
"""

import json
import os
import sys
import time

SESSION_DIR = os.environ.get(
    "ISAAC_SESSION_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".isaac_session"))
if len(sys.argv) < 2:
    raise SystemExit(__doc__)
if not os.path.isdir(SESSION_DIR):
    raise SystemExit(f"No session in {SESSION_DIR}: start scripts/tools/isaac_session.py first.")

job_id = f"{time.time_ns()}"
job_file = os.path.join(SESSION_DIR, job_id + ".job")
with open(job_file + ".tmp", "w") as f:
    json.dump({"script": os.path.abspath(sys.argv[1]), "args": sys.argv[2:]}, f)
os.rename(job_file + ".tmp", job_file)  # appears complete, never half-written

out_file = os.path.join(SESSION_DIR, job_id + ".out")
while not os.path.exists(out_file):
    time.sleep(0.2)
with open(out_file) as f:
    output = f.read()
os.remove(out_file)
print(output, end="")
sys.exit(1 if "Traceback (most recent call last)" in output else 0)
