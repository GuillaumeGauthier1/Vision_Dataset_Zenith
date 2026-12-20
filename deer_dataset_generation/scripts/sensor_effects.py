"""What the real D-80 + video link do to an image, shared by both simulators (the renders are perfectly sharp
and clean): generate_dataset.py (Isaac Sim) and add_gazebo_frames.py (Gazebo) apply the same effects.
Labels stay valid: nothing here moves anything in the image.
Uses the `random` and `numpy.random` global generators: the caller seeds them.
"""
import math
import random

import numpy as np
from PIL import Image, ImageFilter

SENSOR = {
    "focus_blur_p": 0.4, "focus_blur_sigma_px": (0.3, 1.5),  # slightly out of focus / haze
    "motion_blur_p": 0.2, "motion_blur_px": (2, 8),           # drone vibration / movement
    "noise_p": 0.5, "noise_sigma": (1.0, 5.0),                # sensor noise (0-255 scale)
    "jpeg_quality": (55, 95),                                 # video stream / JPEG compression
    "exposure": (0.75, 1.25),                                 # overall gain (auto-exposure differences)
    # White balance along natural axes (independent per-channel gains made pink / mint-green fields):
    "white_balance_warm": (-0.06, 0.06),                      # red up + blue down (warm) or the opposite
    "white_balance_tint": (-0.02, 0.02),                      # slight green / magenta
    "gamma": (0.9, 1.1),
    # v5: video-stream softness (compressed / low-bitrate feed, Gazebo's soft look): render resolution divided by
    # this factor then upscaled, on frames without digital zoom (those are already resampled).
    "soft_p": 0.2, "soft_factor": (1.3, 2.2),
}


def r(value, digits):
    if isinstance(value, (list, tuple, np.ndarray)):
        return [round(float(v), digits) for v in value]
    return round(float(value), digits)


def apply_sensor_effects(image, digital_zoom, resample=True):
    """Returns (image, info). The JPEG quality to save with is info["jpeg_quality"].
    resample=False: the digital zoom was already applied by the caller (Gazebo frames: crop + upscale)."""
    W, H = image.size
    info = {"digital_zoom": r(digital_zoom, 3)}
    # 1. Digital zoom: the sensor only has W/zoom x H/zoom real pixels for this view -> sample down to
    #    that, then upscale back to full size like the camera does. This is the blur of zooming past 10x.
    #    Otherwise, sometimes, the softness of a compressed video stream (same resampling, smaller factor).
    factor = digital_zoom
    if digital_zoom <= 1.01 and random.random() < SENSOR["soft_p"]:
        factor = random.uniform(*SENSOR["soft_factor"])
        info["soft_factor"] = r(factor, 2)
    if factor > 1.01 and (resample or digital_zoom <= 1.01):
        small = image.resize((round(W / factor), round(H / factor)), Image.BOX)
        image = small.resize((W, H), Image.BICUBIC)
    # 2. Focus / atmospheric blur.
    if random.random() < SENSOR["focus_blur_p"]:
        sigma = random.uniform(*SENSOR["focus_blur_sigma_px"])
        image = image.filter(ImageFilter.GaussianBlur(sigma))
        info["focus_blur_sigma_px"] = r(sigma, 2)
    pixels = np.asarray(image).astype(np.float32)
    # 3. Motion blur: average of copies shifted along a random direction.
    if random.random() < SENSOR["motion_blur_p"]:
        length = random.randint(*SENSOR["motion_blur_px"])
        angle = random.uniform(0, math.pi)
        blurred = np.zeros_like(pixels)
        for t in range(length):
            shift = t - (length - 1) / 2
            blurred += np.roll(pixels, (round(shift * math.sin(angle)), round(shift * math.cos(angle))), axis=(0, 1))
        pixels = blurred / length
        info["motion_blur_px"], info["motion_blur_angle_deg"] = length, r(math.degrees(angle), 1)
    # 4. Exposure, white balance, gamma (auto-exposure and colour rendering differ from the renderer's).
    gain = random.uniform(*SENSOR["exposure"])
    warm, green = random.uniform(*SENSOR["white_balance_warm"]), random.uniform(*SENSOR["white_balance_tint"])
    balance = np.array([1 + warm, 1 + green, 1 - warm], np.float32)
    gamma = random.uniform(*SENSOR["gamma"])
    pixels = 255 * np.clip(pixels * gain * balance / 255, 0, 1) ** gamma
    info["exposure"], info["white_balance"], info["gamma"] = r(gain, 3), r(balance, 3), r(gamma, 3)
    # 5. Sensor noise.
    if random.random() < SENSOR["noise_p"]:
        sigma = random.uniform(*SENSOR["noise_sigma"])
        pixels += np.random.normal(0, sigma, pixels.shape).astype(np.float32)
        info["noise_sigma"] = r(sigma, 2)
    image = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    # 6. Compression: the quality to use when saving the JPEG.
    info["jpeg_quality"] = random.randint(*SENSOR["jpeg_quality"])
    return image, info
