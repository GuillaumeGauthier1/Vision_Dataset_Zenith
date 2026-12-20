"""Keep ONE headless Isaac Sim running and execute scripts sent to it (fast iteration while developing).

Starting Isaac Sim takes 30-60 s. With a session, each test skips that, and textures/shaders stay cached.

    # terminal 1 (or in the background): start the session, wait for "SESSION READY"
    $ISAAC_PY scripts/tools/isaac_session.py

    # terminal 2: run a script inside it (same arguments as usual), output is printed here
    python3 scripts/tools/isaac_run.py scripts/generate_dataset.py --frames 3 --output /tmp/test

How it works: isaac_run.py drops a small .job file (script + arguments) into SESSION_DIR. This loop
picks it up, runs the script with `app` already defined, and writes everything it printed to a .out file.
Scripts that support sessions check `if "app" not in globals()` before creating their own SimulationApp.
"""

import contextlib
import glob
import json
import os
import sys
import time
import traceback

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

SESSION_DIR = os.environ.get(
    "ISAAC_SESSION_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".isaac_session"))
os.makedirs(SESSION_DIR, exist_ok=True)
print("SESSION READY, watching", os.path.abspath(SESSION_DIR), flush=True)

while app.is_running():
    app.update()  # keep Isaac Sim alive between jobs
    for job_file in sorted(glob.glob(os.path.join(SESSION_DIR, "*.job"))):
        with open(job_file) as f:
            job = json.load(f)
        os.remove(job_file)
        out_file = job_file[:-len(".job")] + ".out"
        print("running", job["script"], " ".join(job["args"]), flush=True)
        start = time.time()

        with open(out_file + ".tmp", "w") as out, contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            sys.argv = [job["script"]] + job["args"]
            script_globals = {"__name__": "__main__", "__file__": job["script"], "app": app}
            try:
                with open(job["script"]) as f:
                    exec(compile(f.read(), job["script"], "exec"), script_globals)
            except SystemExit:
                pass
            except Exception:
                traceback.print_exc()
            print(f"[session] finished in {time.time() - start:.1f} s")
        os.rename(out_file + ".tmp", out_file)  # rename = signal "done" to isaac_run.py
        print("done", f"{time.time() - start:.1f} s", flush=True)
    time.sleep(0.05)
