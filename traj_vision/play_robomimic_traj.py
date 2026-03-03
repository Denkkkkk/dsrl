import argparse
import os
import sys
import math
import time
from datetime import datetime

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
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    OmegaConf.register_new_resolver("round_up", math.ceil, replace=True)
    OmegaConf.register_new_resolver("round_down", math.floor, replace=True)
    OmegaConf.register_new_resolver("now", lambda fmt: datetime.now().strftime(fmt), replace=True)
    OmegaConf.resolve(cfg)
    return cfg


def _slice_episode(actions, traj_lengths, episode_idx):
    if episode_idx < 0 or episode_idx >= len(traj_lengths):
        raise ValueError(f"episode_idx out of range: {episode_idx} (0..{len(traj_lengths)-1})")
    start = int(np.sum(traj_lengths[:episode_idx]))
    end = start + int(traj_lengths[episode_idx])
    return actions[start:end]


def _parse_episodes(spec, total):
    if spec is None:
        return [0]
    spec = str(spec).strip()
    if spec.lower() == "all":
        return list(range(total))
    if "-" in spec:
        start_s, end_s = spec.split("-", 1)
        start = int(start_s)
        end = int(end_s)
        if start > end:
            start, end = end, start
        return list(range(start, end + 1))
    if "," in spec:
        return [int(x) for x in spec.split(",") if x.strip()]
    return [int(spec)]


def main():
    parser = argparse.ArgumentParser(description="Play a Robomimic trajectory from a .npz dataset.")
    parser.add_argument("--config", required=True, help="Path to a DSRL robomimic config (e.g., cfg/robomimic/dsrl_transport.yaml)")
    parser.add_argument("--dataset", required=True, help="Path to dataset .npz (e.g., log/robomimic/transport/train.npz)")
    parser.add_argument("--episode", type=int, default=0, help="Episode index to play (legacy, use --episodes)")
    parser.add_argument("--episodes", default=None, help="Episode list/range, e.g. 0,1,2 or 0-9 or all")
    parser.add_argument("--output", default="./traj.mp4", help="Output video path (.mp4) or directory when playing multiple episodes")
    parser.add_argument("--max-steps", type=int, default=0, help="Optional cap on steps (0 = full episode)")
    parser.add_argument("--render-hw", type=int, nargs=2, default=[256, 256], help="Render resolution H W")
    parser.add_argument("--camera", default="agentview", help="Robomimic camera name")
    parser.add_argument("--live", action="store_true", help="Show live playback window")
    parser.add_argument("--fps", type=float, default=30.0, help="FPS for live playback (best effort)")
    parser.add_argument("--no-save", action="store_true", help="Do not save mp4 files")
    args = parser.parse_args()

    cfg = _load_cfg(_abs_path(args.config))
    dataset_path = _abs_path(args.dataset)
    output_path = _abs_path(args.output)

    data = np.load(dataset_path, allow_pickle=False)
    actions = data["actions"]
    traj_lengths = data["traj_lengths"]
    states = data["states"] if "states" in data else None

    # Print dataset format once
    print("Dataset format:")
    print(f"  keys: {list(data.keys())}")
    if states is not None:
        print(f"  states: shape={states.shape}, dtype={states.dtype}")
    print(f"  actions: shape={actions.shape}, dtype={actions.dtype}")
    print(f"  traj_lengths: shape={traj_lengths.shape}, dtype={traj_lengths.dtype}")
    print("Per-step (frame) content:")
    if states is not None:
        print(f"  state[t]: {states.shape[1]}-D vector")
    print(f"  action[t]: {actions.shape[1]}-D vector")
    print("  (no rewards/terminals/images stored in this npz)")

    total_eps = len(traj_lengths)
    if args.episodes is None:
        episodes = [args.episode]
    else:
        episodes = _parse_episodes(args.episodes, total_eps)
    episodes = [ep for ep in episodes if 0 <= ep < total_eps]
    if not episodes:
        raise ValueError("No valid episodes to play.")

    save_videos = not args.no_save
    if len(episodes) > 1 and output_path.endswith(".mp4"):
        output_dir = output_path[:-4]
    elif len(episodes) > 1:
        output_dir = output_path
    else:
        output_dir = os.path.dirname(output_path)
    if save_videos:
        os.makedirs(output_dir or ".", exist_ok=True)

    env = None
    try:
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

        # Live display (optional)
        live = args.live
        if live:
            try:
                import cv2  # noqa: F401
                use_cv2 = True
            except Exception:
                use_cv2 = False
                import matplotlib.pyplot as plt
                plt.ion()

        for ep in episodes:
            episode_actions = _slice_episode(actions, traj_lengths, ep)
            if args.max_steps and args.max_steps > 0:
                episode_actions = episode_actions[: args.max_steps]

            video_path = None
            if save_videos:
                if len(episodes) > 1:
                    video_path = os.path.join(output_dir, f"traj_ep{ep}.mp4")
                else:
                    video_path = output_path

            # start video writer for this episode
            if video_path is not None:
                env.reset(options={"video_path": video_path})
            else:
                env.reset()

            for act in episode_actions:
                env.step(act)
                if live:
                    frame = env.render(mode="rgb_array")
                    if use_cv2:
                        import cv2
                        cv2.imshow("robomimic playback", frame[..., ::-1])
                        cv2.waitKey(max(1, int(1000 / max(args.fps, 1e-3))))
                    else:
                        import matplotlib.pyplot as plt
                        plt.imshow(frame)
                        plt.pause(1.0 / max(args.fps, 1e-3))
                        plt.clf()
                    time.sleep(1.0 / max(args.fps, 1e-3))

            if video_path is not None:
                print(f"Saved video: {video_path}")
    finally:
        if env is not None:
            # ensure video writer and GL context are released
            if hasattr(env, "video_writer") and env.video_writer is not None:
                try:
                    env.video_writer.close()
                except Exception:
                    pass
            if hasattr(env, "close"):
                try:
                    env.close()
                except Exception:
                    pass


if __name__ == "__main__":
    main()
