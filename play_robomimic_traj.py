import argparse
import os
import sys

import numpy as np
from omegaconf import OmegaConf

sys.path.append("./dppo")

from env_utils import make_robomimic_env


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))


def _abs_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(ROOT_DIR, path))


def _load_cfg(cfg_path: str):
    cfg = OmegaConf.load(cfg_path)
    OmegaConf.resolve(cfg)
    return cfg


def _slice_episode(actions, traj_lengths, episode_idx):
    if episode_idx < 0 or episode_idx >= len(traj_lengths):
        raise ValueError(f"episode_idx out of range: {episode_idx} (0..{len(traj_lengths)-1})")
    start = int(np.sum(traj_lengths[:episode_idx]))
    end = start + int(traj_lengths[episode_idx])
    return actions[start:end]


def main():
    parser = argparse.ArgumentParser(description="Play a Robomimic trajectory from a .npz dataset.")
    parser.add_argument("--config", required=True, help="Path to a DSRL robomimic config (e.g., cfg/robomimic/dsrl_transport.yaml)")
    parser.add_argument("--dataset", required=True, help="Path to dataset .npz (e.g., log/robomimic/transport/train.npz)")
    parser.add_argument("--episode", type=int, default=0, help="Episode index to play")
    parser.add_argument("--output", default="./traj.mp4", help="Output video path (.mp4)")
    parser.add_argument("--max-steps", type=int, default=0, help="Optional cap on steps (0 = full episode)")
    parser.add_argument("--render-hw", type=int, nargs=2, default=[256, 256], help="Render resolution H W")
    parser.add_argument("--camera", default="agentview", help="Robomimic camera name")
    args = parser.parse_args()

    cfg = _load_cfg(_abs_path(args.config))
    dataset_path = _abs_path(args.dataset)
    output_path = _abs_path(args.output)

    data = np.load(dataset_path, allow_pickle=False)
    actions = data["actions"]
    traj_lengths = data["traj_lengths"]

    episode_actions = _slice_episode(actions, traj_lengths, args.episode)
    if args.max_steps and args.max_steps > 0:
        episode_actions = episode_actions[: args.max_steps]

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Build robomimic env with offscreen rendering enabled
    env = make_robomimic_env(
        render=True,
        env=cfg.env_name,
        normalization_path=_abs_path(cfg.normalization_path),
        low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
        dppo_path=_abs_path(cfg.dppo_path),
    )
    # configure render options on wrapper
    if hasattr(env, "render_hw"):
        env.render_hw = tuple(args.render_hw)
    if hasattr(env, "render_camera_name"):
        env.render_camera_name = args.camera

    # start video writer
    env.reset(options={"video_path": output_path})

    for act in episode_actions:
        # actions in dataset are assumed to be normalized in [-1, 1]
        env.step(act)

    print(f"Saved video: {output_path}")


if __name__ == "__main__":
    main()
