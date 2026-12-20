"""ROS 2 node: detect AEAC deer decoys in the drone camera with our YOLO26 model, and show the result.

Subscribes:  /camera/image            sensor_msgs/Image (Keen-Kestrel: D-80 gimbal camera, 1280x720)
Publishes:   /deer/detections         vision_msgs/Detection2DArray (class_id = deer; older 2-class models: cerf_bois / cerf_sans_bois)
             /deer/image_annotated    sensor_msgs/Image (bgr8, boxes drawn)
Window:      "Deer detector" (press q in it to quit)

Parameters (--ros-args -p name:=value): model, image_topic, conf, imgsz, device, show.
"""

import json
import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String
from ultralytics import RTDETR, YOLO
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

WINDOW = "Deer detector"
# BGR. v3 models have one class "deer"; v1/v2 models had antlers (red) / no antlers (blue).
COLORS = {"deer": (0, 0, 255), "cerf_bois": (0, 0, 255), "cerf_sans_bois": (255, 128, 0)}


def image_to_bgr(msg: Image) -> np.ndarray:
    """sensor_msgs/Image -> OpenCV BGR array (without cv_bridge, to avoid numpy version conflicts)."""
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}[msg.encoding]
    array = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * channels]
    array = array.reshape(msg.height, msg.width, channels)
    conversions = {"rgb8": cv2.COLOR_RGB2BGR, "rgba8": cv2.COLOR_RGBA2BGR,
                   "bgra8": cv2.COLOR_BGRA2BGR, "mono8": cv2.COLOR_GRAY2BGR}
    return cv2.cvtColor(array, conversions[msg.encoding]) if msg.encoding in conversions else array.copy()


class DeerDetector(Node):
    def __init__(self):
        super().__init__("deer_detector")
        self.declare_parameter("model", "/models/yolo26s_1280_v5/weights/best.pt")
        self.declare_parameter("image_topic", "/camera/image")
        self.declare_parameter("conf", 0.25)       # minimum confidence to keep a detection
        self.declare_parameter("imgsz", 1280)      # same input size as training
        self.declare_parameter("device", "0")      # GPU 0 ("cpu" also works, slowly)
        self.declare_parameter("show", True)       # OpenCV window
        p = lambda name: self.get_parameter(name).value

        # RT-DETR checkpoints ("rtdetr" in the run name) need Ultralytics' RTDETR class (different post-processing).
        self.model = (RTDETR if "rtdetr" in p("model").lower() else YOLO)(p("model"))
        self.conf, self.imgsz, self.device, self.show = p("conf"), p("imgsz"), p("device"), p("show")
        self.model.predict(np.zeros((720, 1280, 3), np.uint8), imgsz=self.imgsz, device=self.device,
                           verbose=False)  # warm-up: the first call is slow
        self.get_logger().info(f"Model {p('model')} loaded, classes: {self.model.names}")

        # Keen-Kestrel's camera images are read with RELIABLE QoS. Depth 1: if inference is slower than
        # the camera, old frames are dropped and we always process the newest one.
        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(Image, p("image_topic"), self.on_image, qos)
        self.create_subscription(String, "/drone/telemetry", self.on_telemetry, 10)  # zoom, only to display it
        self.detections_pub = self.create_publisher(Detection2DArray, "/deer/detections", 10)
        self.annotated_pub = self.create_publisher(Image, "/deer/image_annotated", 1)

        self.zoom = 1.0
        self.frame = None          # last annotated frame, shown by the timer
        self.fps = 0.0
        self.last_time = time.time()
        if self.show:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW, 1280, 720)
            self.create_timer(1 / 30, self.refresh_window)  # keeps the window responsive

    def on_telemetry(self, msg: String):
        self.zoom = json.loads(msg.data)["zoom"]   # optical zoom (drone_teleop.py)

    def on_image(self, msg: Image):
        image = image_to_bgr(msg)
        start = time.time()
        result = self.model.predict(image, imgsz=self.imgsz, conf=self.conf, device=self.device,
                                    verbose=False)[0]
        inference_ms = (time.time() - start) * 1000

        detections = Detection2DArray(header=msg.header)
        counts = {name: 0 for name in self.model.names.values()}
        for box, class_id, score in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(),
                                        result.boxes.conf.tolist()):
            name = self.model.names[int(class_id)]
            counts[name] += 1
            x0, y0, x1, y1 = box
            detection = Detection2D(header=msg.header)
            detection.bbox.center.position.x = (x0 + x1) / 2
            detection.bbox.center.position.y = (y0 + y1) / 2
            detection.bbox.size_x, detection.bbox.size_y = x1 - x0, y1 - y0
            hypothesis = ObjectHypothesisWithPose()
            hypothesis.hypothesis.class_id, hypothesis.hypothesis.score = name, score
            detection.results.append(hypothesis)
            detection.id = name
            detections.detections.append(detection)
            # Draw the box and its label.
            color = COLORS.get(name, (0, 255, 0))
            cv2.rectangle(image, (int(x0), int(y0)), (int(x1), int(y1)), color, 2)
            cv2.putText(image, f"{name} {score:.2f}", (int(x0), max(15, int(y0) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        self.detections_pub.publish(detections)

        # Status bar: frame rate, inference time, zoom, counts.
        now = time.time()
        self.fps = 0.9 * self.fps + 0.1 / max(now - self.last_time, 1e-3)
        self.last_time = now
        status = (f"{self.fps:4.1f} fps | inference {inference_ms:4.0f} ms | zoom {self.zoom:.1f}x | "
                  + " | ".join(f"{name}: {n}" for name, n in counts.items()))
        cv2.rectangle(image, (0, 0), (image.shape[1], 24), (0, 0, 0), -1)
        cv2.putText(image, status, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        annotated = Image(header=msg.header, height=image.shape[0], width=image.shape[1],
                          encoding="bgr8", step=image.shape[1] * 3, data=image.tobytes())
        self.annotated_pub.publish(annotated)
        self.frame = image

    def refresh_window(self):
        if self.frame is None:
            waiting = np.zeros((720, 1280, 3), np.uint8)
            cv2.putText(waiting, "Waiting for /camera/image ... (is the Keen-Kestrel sim running?)", (40, 360),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(WINDOW, waiting)
        else:
            cv2.imshow(WINDOW, self.frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            raise KeyboardInterrupt


def main():
    rclpy.init()
    node = DeerDetector()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):  # q/ESC in the window, Ctrl+C or docker stop
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
