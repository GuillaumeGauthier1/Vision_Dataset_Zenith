"""Train RF-DETR (Roboflow's real-time detection transformer) on the deer dataset, to compare with YOLO.

Runs in its OWN uv environment (rfdetr/pyproject.toml): rfdetr pulls opencv-python-headless, which clashes with
Ultralytics' opencv-python in the main one.

    cd deer_dataset_generation
    uv run --project rfdetr scripts/train_rfdetr.py --data dataset_v5 --size medium --name rfdetr_medium_1280
    uv run --project rfdetr scripts/train_rfdetr.py --data dataset_v5 --epochs 1 --name rfdetr_smoke   # quick test
    uv run --project rfdetr scripts/train_rfdetr.py --data dataset_v5 --size medium --name rfdetr_medium_1280 --resume
        # continue a stopped run from runs/<name>/last.ckpt (saved at the end of every epoch, optimizer included)

Why these settings:
  - RF-DETR reads the YOLO layout directly (data.yaml + images/<split> + labels/<split>).
  - resolution 1280: deer can be only 15-30 px in a 1920 px image (same reason as YOLO's imgsz=1280). RF-DETR
    resizes to a SQUARE of this size; it must be divisible by 32 (patch 16 x 2 attention windows). Its COCO
    defaults (384-704) would shrink the small deer below what the model can see.
  - batch 2 x 4 gradient-accumulation steps = 8 images per update, like YOLO's batch 8, in ~5.6-8.5 GB of GPU memory.
  - early stopping (off by default in rfdetr) so a run stops when val mAP stalls, like YOLO's patience.
Result: runs/<name>/ (checkpoint_best_total.pth = best weights, logs, metrics).
"""
import argparse
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))

import rfdetr  # noqa: E402

SIZES = {"nano": rfdetr.RFDETRNano, "small": rfdetr.RFDETRSmall, "medium": rfdetr.RFDETRMedium,
         "large": rfdetr.RFDETRLarge}

parser = argparse.ArgumentParser()
parser.add_argument("--data", default=os.path.join(ROOT, "dataset_v5"), help="dataset folder (has data.yaml)")
parser.add_argument("--size", choices=SIZES, default="medium")
parser.add_argument("--resolution", type=int, default=1280, help="square input size, divisible by 32")
parser.add_argument("--epochs", type=int, default=50)
parser.add_argument("--batch", type=int, default=2, help="images per step (GPU memory)")
parser.add_argument("--accum", type=int, default=4, help="gradient accumulation: batch x accum images per update")
parser.add_argument("--name", default="rfdetr_medium_1280")
parser.add_argument("--resume", action="store_true", help="continue from runs/<name>/last.ckpt")
args = parser.parse_args()

if args.resolution % 32:
    raise SystemExit(f"--resolution must be divisible by 32 (got {args.resolution})")
data = os.path.abspath(args.data)
if not os.path.exists(os.path.join(data, "data.yaml")):
    raise SystemExit(f"{data}/data.yaml not found: the dataset is not finished (or not generated yet).")

output_dir = os.path.join(ROOT, "runs", args.name)
resume = os.path.join(output_dir, "last.ckpt") if args.resume else None
if resume and not os.path.exists(resume):
    raise SystemExit(f"--resume: {resume} not found")

# resolution is a MODEL setting in rfdetr (not a train() argument). Downloads the COCO weights the first time.
model = SIZES[args.size](resolution=args.resolution)
model.train(
    dataset_dir=data,
    epochs=args.epochs,
    batch_size=args.batch,
    grad_accum_steps=args.accum,
    early_stopping=True,
    early_stopping_patience=10,
    num_workers=8,
    progress_bar="tqdm",  # off by default when the output is a file: keep it, so `tail -f` on the log shows progress
    output_dir=output_dir,
    **({"resume": resume} if resume else {}),
)
