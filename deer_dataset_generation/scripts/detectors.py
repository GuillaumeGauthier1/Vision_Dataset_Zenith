"""One way to load any trained deer model by its run name and get its boxes, for the evaluation tools
(evaluate_gazebo.py, tools/score_frames.py), whatever the model family:

  - YOLO (Ultralytics)     runs/<name>/weights/best.pt
  - RT-DETR (Ultralytics)  runs/<name>/weights/best.pt, "rtdetr" in the name (needs the RTDETR class: the YOLO
                           class would post-process its outputs the YOLO way)
  - RF-DETR (rfdetr)       runs/<name>/checkpoint_best_total.pth; size (nano/small/medium/large) and resolution
                           from the run name, e.g. rfdetr_medium_1280_v5

Imports happen only for the family used: Ultralytics models run in the main uv environment, RF-DETR ones in
`uv run --project rfdetr` (the two cannot share one environment: OpenCV conflict).

    detect = load_detector("yolo26s_1280_v5")
    boxes = detect("image.jpg", conf=0.25)   # [(x0, y0, x1, y1, score), ...] in image pixels
"""
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
IMGSZ = 1280  # Ultralytics inference size (as in training)


def run_dir(name):
    return os.path.join(ROOT, "runs", name)


def load_detector(name):
    """Returns detect(image_path, conf) -> [(x0, y0, x1, y1, score), ...]."""
    # checkpoint_best_total.pth is written when training ends; checkpoint_best_ema.pth exists during training.
    rf_candidates = [os.path.join(run_dir(name), f) for f in ("checkpoint_best_total.pth", "checkpoint_best_ema.pth")]
    rf_weights = next((p for p in rf_candidates if os.path.exists(p)), rf_candidates[0])
    if os.path.exists(rf_weights):
        import rfdetr
        from PIL import Image
        size = next((s for s in ("nano", "small", "medium", "large") if s in name.lower()), "medium")
        found = re.search(r"_(\d{3,4})(?:_|$)", name)
        resolution = int(found.group(1)) if found else 1280
        cls = {"nano": rfdetr.RFDETRNano, "small": rfdetr.RFDETRSmall, "medium": rfdetr.RFDETRMedium,
               "large": rfdetr.RFDETRLarge}[size]
        model = cls(pretrain_weights=rf_weights, resolution=resolution)

        def detect(path, conf=0.25):
            det = model.predict(Image.open(path).convert("RGB"), threshold=conf)
            return [(*map(float, box), float(score)) for box, score in zip(det.xyxy, det.confidence)]
        return detect

    weights = os.path.join(run_dir(name), "weights", "best.pt")
    if not os.path.exists(weights):
        raise SystemExit(f"no weights for {name}: neither {weights} nor {rf_weights}")
    os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(ROOT, ".ultralytics"))
    from ultralytics import RTDETR, YOLO
    model = RTDETR(weights) if "rtdetr" in name.lower() else YOLO(weights)

    def detect(path, conf=0.25):
        boxes = model.predict(path, imgsz=IMGSZ, conf=conf, verbose=False)[0].boxes
        return [(*map(float, b), float(s)) for b, s in zip(boxes.xyxy.tolist(), boxes.conf.tolist())]
    return detect
