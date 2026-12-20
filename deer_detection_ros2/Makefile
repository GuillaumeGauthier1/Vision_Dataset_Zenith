# Deer detector + keyboard teleop for the Keen-Kestrel Gazebo sim. `make help` lists the targets.
# Start the sim first, in Keen-Kestrel:  make t1   (Hexa + deer scene nominal_t1)
SHELL := /bin/bash
.DEFAULT_GOAL := help
DC = docker compose

.PHONY: help build up survey detector teleop down logs topics

help: ## Show this help
	@awk 'BEGIN {FS = ":.*##"} /^[a-z_-]+:.*##/ {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@echo "  Variables: RUN=yolo26s_1280_v5 (model in ../deer_dataset_generation/runs)  MAVLINK_URL=tcp:127.0.0.1:5763"
	@echo "             TEAM=zenith (report name)  TERRAIN=/kk_worlds/<site> (sim terrain; TERRAIN= for flat ground)"

build: ## Build the image (first time ~10 min: PyTorch + Ultralytics)
	$(DC) build detector

# Allow containers (running as root) to open windows on your X display.
xhost:
	@xhost +SI:localuser:root >/dev/null

up: xhost survey-dir ## Start everything: survey + detector + teleop windows, zoom bridge (Ctrl+C to stop)
	$(DC) up

survey: xhost survey-dir ## Survey without YOLO: survey + teleop windows, zoom bridge
	$(DC) up survey teleop zoom_bridge

# Created by us (not by Docker as root) so the session and report files stay easy to manage.
survey-dir:
	@mkdir -p survey

detector: xhost ## Only the detector (e.g. to watch while flying with Mission Planner / QGC)
	$(DC) up detector

teleop: xhost ## Only the keyboard teleop + zoom bridge
	$(DC) up teleop zoom_bridge

down: ## Stop and remove the containers
	$(DC) down

logs: ## Follow the logs of the running nodes
	$(DC) logs -f

topics: ## List the ROS topics seen from our network/DDS settings (checks we see the sim)
	$(DC) run --rm --no-deps teleop ros2 topic list
