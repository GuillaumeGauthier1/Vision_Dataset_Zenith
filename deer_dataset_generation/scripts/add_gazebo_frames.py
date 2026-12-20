"""Add the Gazebo frames (scripts/gazebo_capture.py) to a generated dataset, as YOLO training data.

    uv run scripts/add_gazebo_frames.py --dataset dataset_v5            # from gazebo_raw/

Why: v3/v4 score ~0.98 mAP50 on Isaac val but find only 16-52 % of the deer in Gazebo. A second renderer
makes the model learn the deer's shape, not Isaac's look (AGENT.md, v5 plan). The frames come from scenes
that are NOT in the Gazebo test set (eval_gazebo/ = nominal_t1 + dense_t1), so that test stays fair.

For each frame (rendered sharp at 1920x1080 with the field of view of the rig's zoom level just below its zoom):
  - crop the centre by zoom / rendered zoom (rig levels 1.26x apart below 10x; the D-80 digital zoom above)
    and upscale it back to 1920x1080, like the camera's digital zoom; the boxes are cropped and scaled the same way;
  - the same D-80 sensor model as the Isaac frames (sensor_effects.py): blur, noise, exposure / white
    balance, JPEG 55-95;
  - deer = Gazebo labels 10 and 11 (with / without antlers) -> class 0; other labels (props) ignored;
  - written as <dataset>/images/<split>/gz_<frame>.jpg + labels/<split>/gz_<frame>.txt, 10 % to val.
Running it again first removes the gz_* files it wrote before. --previews draws the boxes on the first frames
(<dataset>/previews_gazebo/).
"""
import argparse, glob, json, os, random, sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sensor_effects import apply_sensor_effects  # noqa: E402

DEER = {10, 11}

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", required=True, help="dataset folder (the Isaac one: images/, labels/, data.yaml)")
parser.add_argument("--raw", default=os.path.join(HERE, "..", "gazebo_raw"))
parser.add_argument("--val-fraction", type=float, default=0.1)
parser.add_argument("--previews", type=int, default=20)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
random.seed(args.seed)
np.random.seed(args.seed)

for old in glob.glob(os.path.join(args.dataset, "*", "*", "gz_*")) + glob.glob(os.path.join(args.dataset, "previews_gazebo", "*")):
    os.remove(old)

metas = sorted(glob.glob(os.path.join(args.raw, "*", "*.json")))
if not metas:
    raise SystemExit(f"no Gazebo frames in {args.raw}: run scripts/gazebo_capture.py first")
counts = {"train": 0, "val": 0, "boxes": 0, "empty_frames": 0}
for n, meta_path in enumerate(metas):
    meta = json.load(open(meta_path))
    image = Image.open(meta_path[:-5] + ".jpg").convert("RGB")
    w, h = image.size
    # Crop = zoom / zoom the camera rendered at (<= 1.26 between the rig's optical levels, the D-80 digital
    # zoom (<= 3) past 10x): keep the centre w/crop x h/crop pixels, scale them back up (bicubic, like Isaac).
    zoom = meta["camera"].get("crop", meta["camera"]["digital_zoom"])
    cx0, cy0 = w * (1 - 1 / zoom) / 2, h * (1 - 1 / zoom) / 2
    if zoom > 1.01:
        image = image.resize((w, h), Image.BICUBIC, box=(cx0, cy0, w - cx0, h - cy0))
    image, sensor = apply_sensor_effects(image, zoom, resample=False)  # resampled just above (no extra softness)
    split = "val" if random.random() < args.val_fraction else "train"
    name = "gz_" + meta["frame"]
    boxes = []
    for b in meta["boxes"]:
        if b["label"] not in DEER:
            continue
        x0, y0, x1, y1 = ((v - c) * zoom for v, c in zip(b["bbox_xyxy_px"], (cx0, cy0, cx0, cy0)))
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)  # deer cut by the image edge
        if x1 - x0 >= 2 and y1 - y0 >= 2:
            boxes.append((x0, y0, x1, y1))
    for folder in ("images", "labels"):
        os.makedirs(os.path.join(args.dataset, folder, split), exist_ok=True)
    image.save(os.path.join(args.dataset, "images", split, name + ".jpg"), quality=sensor["jpeg_quality"])
    with open(os.path.join(args.dataset, "labels", split, name + ".txt"), "w") as f:
        for x0, y0, x1, y1 in boxes:
            f.write(f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}\n")
    if n < args.previews:
        os.makedirs(os.path.join(args.dataset, "previews_gazebo"), exist_ok=True)
        draw = ImageDraw.Draw(image)
        for box in boxes:
            draw.rectangle(box, outline=(255, 0, 0), width=3)
        image.save(os.path.join(args.dataset, "previews_gazebo", name + ".jpg"), quality=85)
    counts[split] += 1
    counts["boxes"] += len(boxes)
    counts["empty_frames"] += not boxes

with open(os.path.join(args.dataset, "gazebo_frames.json"), "w") as f:
    json.dump({"source": os.path.abspath(args.raw), "counts": counts}, f, indent=2)
print("Gazebo frames added:", counts)
