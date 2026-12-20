"""Record the Hexa's D-80 camera (/camera/image) of a running Keen-Kestrel sim, ~2 Hz sim time, as JPEGs, so
several models can be scored on exactly the same frames (scripts/tools/score_frames.py).
Usage (inside deer-ros, host network, Keen-Kestrel DDS env): python3 record_camera.py OUT_DIR"""
import os, sys
import numpy as np, cv2, rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
PERIOD_NS = 500_000_000  # one frame per 0.5 s of sim time


class Recorder(Node):
    def __init__(self):
        super().__init__("camera_recorder")
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=5)
        self.last_saved, self.count = 0, 0
        self.create_subscription(Image, "/camera/image", self.on_image, qos)

    def on_image(self, msg):
        t = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        if t - self.last_saved < PERIOD_NS:
            return
        self.last_saved = t
        channels = 4 if msg.encoding in ("rgba8", "bgra8") else 3
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, channels)[:, :, :3]
        if msg.encoding.startswith("rgb"):
            img = img[:, :, ::-1]
        cv2.imwrite(os.path.join(OUT, f"{t:020d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        self.count += 1
        if self.count % 50 == 0:
            print(f"{self.count} frames", flush=True)


rclpy.init()
node = Recorder()
try:
    rclpy.spin(node)
except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
    pass
print(f"saved {node.count} frames", flush=True)
