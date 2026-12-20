# Image for the deer detector + keyboard teleop nodes (ROS 2 Humble, same as Keen-Kestrel).
# Ubuntu 22.04 / Python 3.10. Built by: docker compose build (from deer_detection_ros2/).
FROM ros:humble-ros-base

# ROS packages: CycloneDDS (Keen-Kestrel's DDS) and vision_msgs (Detection2DArray).
# X11/Qt libraries: OpenCV's display window (cv2.imshow) needs them.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-humble-rmw-cyclonedds-cpp ros-humble-vision-msgs \
        python3-pip libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 libfontconfig1 \
        libxkbcommon-x11-0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0 \
        libxcb-render-util0 libxcb-shape0 libxcb-xfixes0 libxcb-xinerama0 libxcb-xkb1 \
    && rm -rf /var/lib/apt/lists/*

# PyTorch with CUDA 12.8 (needed for recent GPUs), then Ultralytics (YOLO26) and pymavlink.
# numpy < 2: ROS Humble's Python packages were built against numpy 1.x.
RUN pip3 install --no-cache-dir "numpy<2" torch torchvision --index-url https://download.pytorch.org/whl/cu128 \
    && pip3 install --no-cache-dir "numpy<2" "ultralytics>=8.4" pymavlink

# Ultralytics writes its settings here (avoids a warning about a read-only home).
ENV YOLO_CONFIG_DIR=/tmp/ultralytics

COPY docker/entrypoint.sh /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
