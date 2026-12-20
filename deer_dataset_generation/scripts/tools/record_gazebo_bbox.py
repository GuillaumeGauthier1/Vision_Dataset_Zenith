"""Record a Gazebo test set: Keen-Kestrel bbox-camera frames + ground-truth boxes (all labels; deer = 10, 11), ~2 Hz sim time.
Usage (inside deer-ros, host network, Keen-Kestrel DDS env): python3 record_bbox.py OUT_DIR"""
import json, os, sys
import numpy as np, cv2, rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
PERIOD_NS = 500_000_000  # one frame per 0.5 s of sim time
DEER = {"10", "11"}


class Recorder(Node):
    def __init__(self):
        super().__init__("bbox_recorder")
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10)
        self.boxes = {}  # stamp ns -> list of boxes
        self.last_saved = 0
        self.count = 0
        self.create_subscription(Detection2DArray, "/kk/bbox_2d_brut", self.on_boxes, qos)
        self.create_subscription(Image, "/rgb", self.on_image, qos)

    @staticmethod
    def stamp(header):
        return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec

    def on_boxes(self, msg):
        boxes = []
        for d in msg.detections:
            label = (d.results[0].hypothesis.class_id if d.results else "") or d.id
            if True:  # keep every label; the evaluation keeps the deer (10, 11)
                b = d.bbox
                w, h = b.size_x, b.size_y
                if w >= 2 and h >= 2:
                    boxes.append([b.center.position.x - w / 2, b.center.position.y - h / 2,
                                  b.center.position.x + w / 2, b.center.position.y + h / 2, label])
        self.boxes[self.stamp(msg.header)] = boxes
        if len(self.boxes) > 100:
            for k in sorted(self.boxes)[:50]:
                del self.boxes[k]

    def on_image(self, msg):
        t = self.stamp(msg.header)
        if t - self.last_saved < PERIOD_NS or t not in self.boxes:
            return
        self.last_saved = t
        channels = 4 if msg.encoding in ("rgba8", "bgra8") else 3
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, channels)[:, :, :3]
        if msg.encoding.startswith("rgb"):
            img = img[:, :, ::-1]
        name = f"{t:020d}"
        cv2.imwrite(os.path.join(OUT, name + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        with open(os.path.join(OUT, name + ".json"), "w") as f:
            json.dump({"stamp_ns": t, "width": msg.width, "height": msg.height, "deer": self.boxes[t]}, f)
        self.count += 1
        if self.count % 20 == 0:
            print(f"{self.count} frames, last with {len(self.boxes[t])} boxes, labels {sorted(set(b[4] for b in self.boxes[t]))}", flush=True)


rclpy.init()
node = Recorder()
try:
    rclpy.spin(node)
except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
    pass
print(f"saved {node.count} frames", flush=True)
