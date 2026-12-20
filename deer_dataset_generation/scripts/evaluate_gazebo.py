"""Score trained models on the Gazebo test set (a different renderer than Isaac Sim: closer to "unseen data").

    uv run scripts/evaluate_gazebo.py yolo26s_1280_v3 yolo26s_1280_v4          # YOLO / RT-DETR runs
    uv run --project rfdetr scripts/evaluate_gazebo.py rfdetr_medium_1280_v5   # RF-DETR runs (own environment)

Test set: eval_gazebo/<flight>/*.jpg + .json, recorded in the Keen-Kestrel sim with its bounding-box camera
(scripts/tools/record_gazebo_bbox.py during Keen-Kestrel's vol_dataset.py passes; see AGENT.md). Ground truth
= the deer boxes Gazebo gives (labels 10 / 11). A detection is correct if it overlaps a true deer box with
IoU >= 0.5 at confidence >= 0.25. Prints precision, recall, AP50, recall by deer size and per flight; writes
eval_gazebo/results/report.json (results ADDED to the existing ones: RF-DETR is scored in another environment)
and the worst frames (green = truth, red = detections) for each model. Also the mean inference time per frame
on this GPU (first 20 frames excluded: warm-up).
"""
import glob, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
import numpy as np, cv2
from detectors import load_detector  # YOLO, RT-DETR or RF-DETR from the run name

if len(sys.argv) < 2:
    raise SystemExit(__doc__)
models = sys.argv[1:]
out_dir = os.path.join(ROOT, "eval_gazebo", "results")  # not a flight: holds the report and worst frames
run_dirs = sorted(d for d in glob.glob(os.path.join(ROOT, "eval_gazebo", "*"))
                  if d != out_dir and glob.glob(os.path.join(d, "*.jpg")))
os.makedirs(out_dir, exist_ok=True)
CONF, IOU_MATCH = 0.25, 0.5
SIZES = [(0, 15), (15, 30), (30, 60), (60, 10000)]  # longest box side, px (training range: 15-500 px)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


frames = []
for d in run_dirs:
    for j in sorted(glob.glob(os.path.join(d, "*.json"))):
        meta = json.load(open(j))
        gt = [b[:4] for b in meta["deer"] if str(b[4]) in ("10", "11")]
        frames.append((os.path.basename(d), j[:-5] + ".jpg", gt))
print(f"{len(frames)} frames, {sum(len(g) for _, _, g in frames)} ground-truth deer boxes")

report_path = os.path.join(out_dir, "report.json")
report = json.load(open(report_path)) if os.path.exists(report_path) else {}
for name in models:
    detect = load_detector(name)
    times = []
    stats = {"tp": 0, "fp": 0, "fn": 0, "by_size": {f"{a}-{b}": [0, 0] for a, b in SIZES},  # [found, total]
             "fp_frames_without_deer": 0, "frames_without_deer": 0, "all_scores": []}
    per_run = {}
    examples = []
    for run, path, gt in frames:
        t0 = time.perf_counter()
        pred = [(list(d[:4]), d[4]) for d in detect(path, conf=0.05)]
        times.append(time.perf_counter() - t0)
        pr = per_run.setdefault(run, {"tp": 0, "fp": 0, "fn": 0})
        # Greedy matching at CONF (highest score first); also keep (score, is_tp) for AP.
        used = set()
        for box, score in sorted(pred, key=lambda p: -p[1]):
            best, best_iou = None, IOU_MATCH
            for k, g in enumerate(gt):
                if k not in used and iou(box, g) >= best_iou:
                    best, best_iou = k, iou(box, g)
            if best is not None:
                used.add(best)
            stats["all_scores"].append((score, best is not None))
            if score >= CONF:
                if best is not None:
                    stats["tp"] += 1; pr["tp"] += 1
                else:
                    stats["fp"] += 1; pr["fp"] += 1
        found_at_conf = set()
        used2 = set()
        for box, score in sorted([p for p in pred if p[1] >= CONF], key=lambda p: -p[1]):
            for k, g in enumerate(gt):
                if k not in used2 and iou(box, g) >= IOU_MATCH:
                    used2.add(k); found_at_conf.add(k); break
        for k, g in enumerate(gt):
            side = max(g[2] - g[0], g[3] - g[1])
            for a, b in SIZES:
                if a <= side < b:
                    stats["by_size"][f"{a}-{b}"][1] += 1
                    stats["by_size"][f"{a}-{b}"][0] += k in found_at_conf
        misses = len(gt) - len(found_at_conf)
        stats["fn"] += misses; pr["fn"] += misses
        n_fp = sum(1 for box, s in pred if s >= CONF and not any(iou(box, g) >= IOU_MATCH for g in gt))
        if not gt:
            stats["frames_without_deer"] += 1
            stats["fp_frames_without_deer"] += n_fp > 0
        if n_fp or misses:
            examples.append((n_fp + misses, run, path, gt, [p for p in pred if p[1] >= CONF]))
    # AP50 (all frames): precision-recall over score thresholds
    scores = sorted(stats.pop("all_scores"), key=lambda x: -x[0])
    n_gt = sum(len(g) for _, _, g in frames)
    tp = np.cumsum([t for _, t in scores]); fp = np.cumsum([not t for _, t in scores])
    recall = tp / max(n_gt, 1); precision = tp / np.maximum(tp + fp, 1)
    ap = float(np.trapezoid(np.maximum.accumulate(precision[::-1])[::-1], recall)) if len(scores) else 0.0
    p = stats["tp"] / max(stats["tp"] + stats["fp"], 1); r = stats["tp"] / max(stats["tp"] + stats["fn"], 1)
    ms = 1000 * float(np.mean(times[20:] or times))
    report[name] = {"precision@0.25": round(p, 3), "recall@0.25": round(r, 3), "AP50": round(ap, 3),
                    "ms_per_frame": round(ms, 1), **stats, "per_run": per_run}
    print(f"\n== {name}: precision {p:.3f}  recall {r:.3f}  AP50 {ap:.3f}  (TP {stats['tp']}, FP {stats['fp']}, FN {stats['fn']})"
          f"  {ms:.1f} ms/frame (this GPU, image loading included)")
    print("   recall by deer size (px):", {k: f"{v[0]}/{v[1]}" for k, v in stats["by_size"].items()})
    print(f"   frames without deer: {stats['frames_without_deer']}, with a false detection: {stats['fp_frames_without_deer']}")
    print("   per run:", per_run)
    # Save the worst frames: green = ground truth, red = detection (score).
    for i, (_, run, path, gt, pred) in enumerate(sorted(examples, key=lambda e: -e[0])[:12]):
        img = cv2.imread(path)
        for g in gt:
            cv2.rectangle(img, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])), (0, 255, 0), 2)
        for box, s in pred:
            cv2.rectangle(img, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 0, 255), 2)
            cv2.putText(img, f"{s:.2f}", (int(box[0]), int(box[1]) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        cv2.imwrite(os.path.join(out_dir, f"{name}_worst_{i:02d}_{run}.jpg"), img)
json.dump(report, open(report_path, "w"), indent=2)
