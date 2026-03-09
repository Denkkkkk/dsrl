#!/usr/bin/env bash
set -euo pipefail

source /opt/ros/noetic/setup.bash

if [ -d /workspace/dsrl ]; then
  export PYTHONPATH="/workspace/dsrl:/workspace/dsrl/diffusion_policy:${PYTHONPATH:-}"
fi

if [ -d /workspace/dsrl/aloha_sim_ws ]; then
  if [ ! -f /workspace/dsrl/aloha_sim_ws/devel/setup.bash ]; then
    echo "[entrypoint] catkin devel setup missing, bootstrap build..."
    /usr/local/bin/bootstrap_catkin.sh || true
  fi

  if [ -f /workspace/dsrl/aloha_sim_ws/devel/setup.bash ]; then
    source /workspace/dsrl/aloha_sim_ws/devel/setup.bash
  fi
fi

exec "$@"
