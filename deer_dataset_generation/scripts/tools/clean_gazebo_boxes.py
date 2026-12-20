"""Erase the green boxes that Gazebo draws on the test images (eval_gazebo/<flight>/*.jpg), in place.

    uv run scripts/tools/clean_gazebo_boxes.py

Keen-Kestrel's CAMERA=bbox mode publishes /rgb from the bounding-box camera's "bbox_image" topic, and that
image has every deer box drawn on it in pure green. A model scored on it sees a green rectangle around each
deer, so the score is biased. This finds those pixels (green well above red and blue: grass is olive, never
that saturated), grows them by 1 px for the JPEG fringe, and inpaints them from the surrounding pixels.
Originals are kept in eval_gazebo/_raw/<flight>/; already-cleaned flights are skipped.
"""
import glob, os, shutil
import cv2, numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
EVAL = os.path.join(ROOT, "eval_gazebo")
GREEN_MARGIN = 50  # green channel at least this far above red and blue (0-255)

for flight in sorted(glob.glob(os.path.join(EVAL, "*"))):
    images = sorted(glob.glob(os.path.join(flight, "*.jpg")))
    name = os.path.basename(flight)
    raw = os.path.join(EVAL, "_raw", name)
    if not images or name == "results":
        continue
    if os.path.isdir(raw):
        print(f"{name}: already cleaned (originals in {raw})")
        continue
    os.makedirs(raw)
    pixels = 0
    for path in images:
        shutil.copy2(path, raw)
        image = cv2.imread(path)
        b, g, r = (image[..., k].astype(int) for k in range(3))
        mask = ((g - r > GREEN_MARGIN) & (g - b > GREEN_MARGIN)).astype(np.uint8)
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
        pixels += int(mask.sum())
        cv2.imwrite(path, cv2.inpaint(image, mask, 3, cv2.INPAINT_TELEA), [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"{name}: {len(images)} images cleaned, {pixels / len(images):.0f} box pixels per image on average")
