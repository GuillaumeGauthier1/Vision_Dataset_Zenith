"""Step 3: train YOLO on the synthetic deer dataset (uv environment, not Isaac Sim's Python).

    cd deer_dataset_generation
    uv run scripts/train.py                 # defaults below
    uv run scripts/train.py --epochs 5      # quick smoke test

Model choice: YOLO26s at 1280 px, for a Jetson AGX Orin 64 GB.
  - YOLO26: newest Ultralytics family, built for edge devices; NMS-free, so the TensorRT engine
    has no post-processing step and runs faster on Jetson; improved small-object detection.
  - "s" size: comfortable real-time speed on AGX Orin in FP16 TensorRT at 1280 px.
  - 1280 px input: deer can be only 15-30 px in a 1920 px image; at 640 px they would shrink to 5-10 px.
"""

import argparse
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(ROOT, ".ultralytics"))  # keep settings local

from ultralytics import YOLO


def load_model(path):
    """YOLO checkpoints and RT-DETR ones ("rtdetr" in the path) need different Ultralytics classes: the YOLO class
    would load an RT-DETR model but post-process its outputs the YOLO way."""
    from ultralytics import RTDETR, YOLO
    return RTDETR(path) if "rtdetr" in str(path).lower() else YOLO(path)

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="yolo26s.pt", help="pretrained COCO weights to start from")
parser.add_argument("--data", default=os.path.join(ROOT, "dataset", "data.yaml"))
parser.add_argument("--imgsz", type=int, default=1280)
parser.add_argument("--epochs", type=int, default=80)
parser.add_argument("--batch", type=int, default=8, help="images per step; 8 at 1280 px needs ~6.5 GB of GPU memory")
parser.add_argument("--name", default="yolo26s_1280")
args = parser.parse_args()

# data.yaml tells YOLO where the images are, which split is train/val and the class names.
# generate_dataset.py writes it as its LAST step, so if it's missing the dataset isn't finished.
if not os.path.exists(args.data):
    raise SystemExit(f"{args.data} not found: the dataset is not finished (or not generated yet).\n"
                     "Wait for generate_dataset.py to print 'Counts: ...' and try again.")

model = load_model(args.model)  # start from COCO-pretrained weights: much faster than from scratch
model.train(
    data=args.data,
    imgsz=args.imgsz,
    epochs=args.epochs,
    batch=args.batch,
    patience=20,          # stop early if val mAP has not improved for 20 epochs
    project=os.path.join(ROOT, "runs"),
    name=args.name,
    exist_ok=True,
    # Augmentations. The defaults (mosaic, scale, color jitter, left-right flip) are kept.
    flipud=0.5,           # seen from above, "up" in the image is arbitrary: flip vertically too
    workers=8,
    seed=0,
)

# Final evaluation on the val split (mAP, precision, recall per class).
# Saved next to the training run (without project/name, Ultralytics writes to ./runs/detect/val-N).
metrics = model.val(data=args.data, imgsz=args.imgsz, batch=args.batch,
                    project=os.path.join(ROOT, "runs"), name=args.name + "_val", exist_ok=True)
print("mAP50-95:", metrics.box.map, " mAP50:", metrics.box.map50)
