#!/usr/bin/env bash
set -euo pipefail

if [ ! -d /workspace/dsrl/aloha_sim_ws/src ]; then
  echo "[bootstrap_catkin] missing workspace: /workspace/dsrl/aloha_sim_ws/src"
  exit 1
fi

source /opt/ros/noetic/setup.bash

cd /workspace/dsrl/aloha_sim_ws

echo "[bootstrap_catkin] running rosdep install (best effort)..."
rosdep update || true
rosdep install --from-paths src --ignore-src -r -y || true

echo "[bootstrap_catkin] building catkin workspace..."
catkin_make

echo "[bootstrap_catkin] done."
