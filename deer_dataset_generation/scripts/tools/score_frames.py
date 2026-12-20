"""Run several models on the same recorded sim frames (record_camera.py) and count detections per segment
(START/END lines printed by eval_flights.py, in sim time).

    uv run scripts/tools/score_frames.py FRAMES_DIR SEGMENTS_LOG OUT_DIR yolo26s_1280_v3 yolo26s_1280_v5
    uv run --project rfdetr scripts/tools/score_frames.py ... rfdetr_medium_1280_v5   (RF-DETR: own environment)

Prints, per segment and model: frames, frames with >= 1 detection, detections per frame (mean / max).
Saves, per segment, a few frames annotated side by side (one panel per model) in OUT_DIR.
"""
import glob, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(HERE, ".."))
import cv2, numpy as np
from detectors import load_detector  # YOLO, RT-DETR or RF-DETR from the run name


frames_dir, segments_log, out_dir, *runs = sys.argv[1:]
os.makedirs(out_dir, exist_ok=True)
CONF, IMGSZ, EXAMPLES = 0.25, 1280, 4

starts, segments = {}, []
for line in open(segments_log):
    m = re.match(r"(START|END) (\S+) ([\d.]+)", line)
    if m:
        kind, name, t = m.group(1), m.group(2), float(m.group(3))
        if kind == "START":
            starts[name] = t
        elif name in starts:
            segments.append((name, starts[name], t))
frames = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
stamp = {f: int(os.path.basename(f)[:-4]) * 1e-9 for f in frames}

models = {run: load_detector(run) for run in runs}
report = {}
for name, t0, t1 in segments:
    seg_frames = [f for f in frames if t0 <= stamp[f] <= t1]
    report[name] = {"frames": len(seg_frames)}
    results = {}
    for run, model in models.items():
        boxes = [model(f, conf=CONF) for f in seg_frames]  # [(x0, y0, x1, y1, score), ...] per frame
        counts = [len(b) for b in boxes]
        results[run] = boxes
        report[name][run] = {"frames_with_detection": sum(c > 0 for c in counts),
                             "mean_per_frame": round(float(np.mean(counts)), 2) if counts else 0,
                             "max_per_frame": max(counts) if counts else 0}
    # Examples: the frames where the models disagree most, else evenly spaced.
    if seg_frames:
        order = sorted(range(len(seg_frames)), key=lambda i: -np.std([len(results[r][i]) for r in runs]))
        picks = sorted(order[:EXAMPLES]) if len(runs) > 1 else list(range(0, len(seg_frames), max(1, len(seg_frames) // EXAMPLES)))[:EXAMPLES]
        for i in picks:
            panels = []
            for run in runs:
                img = cv2.imread(seg_frames[i])
                for x0, y0, x1, y1, c in results[run][i]:
                    cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (0, 0, 255), 2)
                    cv2.putText(img, f"{c:.2f}", (int(x0), int(y0) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                cv2.putText(img, f"{run}: {len(results[run][i])}", (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
                panels.append(img)
            cv2.imwrite(os.path.join(out_dir, f"{name}_{i:03d}.jpg"), np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(name, json.dumps(report[name]), flush=True)
json.dump(report, open(os.path.join(out_dir, "report.json"), "w"), indent=2)
