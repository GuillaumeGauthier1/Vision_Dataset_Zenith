#!/bin/bash
# Source ROS 2 before running the command (python3 /nodes/...).
set -e
source /opt/ros/humble/setup.bash
exec "$@"
