import argparse
import os
import random
import sys
from datetime import datetime
from typing import Optional

import imageio
import numpy as np
import torch
from omegaconf import OmegaConf

import gym
import d4rl  # noqa: F401
import d4rl.gym_mujoco  # noqa: F401

sys.path.append("./dppo")

from stable_baselines3 import SAC, DSRL

from env_utils import (
    ActionChunkWrapper,
    ObservationWrapperGym,
    ObservationWrapperRobomimic,
    ObservationWrapperRobomimicHybrid,
    make_robomimic_env,
)
from utils import load_base_policy


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def _register_resolvers() -> None:
    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver("eval", eval, replace=True)
    if not OmegaConf.has_resolver("round_up"):
        OmegaConf.register_new_resolver("round_up", lambda x: int(np.ceil(float(x))), replace=True)
    if not OmegaConf.has_resolver("round_down"):
        OmegaConf.register_new_resolver("round_down", lambda x: int(np.floor(float(x))), replace=True)
    if not OmegaConf.has_resolver("now"):
        OmegaConf.register_new_resolver("now", lambda fmt: datetime.now().strftime(fmt), replace=True)


def _abs_path(path: str, root: str = PROJECT_ROOT) -> str:
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(root, path))


def _build_env(cfg, enable_offscreen: bool):
    obs_mode = str(OmegaConf.select(cfg, "env.obs_mode") or "lowdim")
    if cfg.env_name in ["halfcheetah-medium-v2", "hopper-medium-v2", "walker2d-medium-v2"]:
        env = gym.make(cfg.env_name)
        env = ObservationWrapperGym(env, cfg.normalization_path)
    elif cfg.env_name in ["lift", "can", "square", "transport"]:
        if obs_mode == "hybrid_image":
            low_dim_keys = cfg.env.wrappers.robomimic_image.low_dim_keys
            image_keys = cfg.env.wrappers.robomimic_image.image_keys
            env = make_robomimic_env(
                render=enable_offscreen,
                env=cfg.env_name,
                normalization_path=cfg.normalization_path,
                low_dim_keys=low_dim_keys,
                image_keys=image_keys,
                use_image_obs=True,
                dppo_path=cfg.dppo_path,
            )
            env = ObservationWrapperRobomimicHybrid(
                env,
                low_dim_keys=low_dim_keys,
                image_keys=image_keys,
                normalization_path=cfg.normalization_path,
                reward_offset=cfg.env.reward_offset,
            )
        else:
            env = make_robomimic_env(
                render=enable_offscreen,
                env=cfg.env_name,
                normalization_path=cfg.normalization_path,
                low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                use_image_obs=False,
                dppo_path=cfg.dppo_path,
            )
            env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
    else:
        raise ValueError(f"Unsupported env_name: {cfg.env_name}")
    env = ActionChunkWrapper(env, cfg, max_episode_steps=cfg.env.max_episode_steps)
    return env


def _load_agent(cfg, checkpoint: str, base_policy):
    checkpoint = _abs_path(checkpoint)
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    if cfg.algorithm == "dsrl_na":
        # Let checkpoint restore its own diffusion action shape and hyperparameters.
        # We only override the runtime diffusion policy handle.
        model = DSRL.load(checkpoint, device=cfg.device, diffusion_policy=base_policy)
        model.diffusion_policy = base_policy
        # Safety fallback for legacy checkpoints that may miss these attrs.
        if int(getattr(model, "diffusion_act_chunk", 0)) <= 0:
            model.diffusion_act_chunk = int(cfg.act_steps)
        if int(getattr(model, "diffusion_act_dim", 0)) <= 0:
            model.diffusion_act_dim = int(cfg.action_dim)
        return model
    if cfg.algorithm == "dsrl_sac":
        model = SAC.load(checkpoint, device=cfg.device)
        return model
    raise ValueError(f"Unsupported algorithm: {cfg.algorithm}")


def _predict_action(model, cfg, obs: np.ndarray, base_policy, deterministic: bool) -> np.ndarray:
    if cfg.algorithm == "dsrl_na":
        action, _ = model.predict_diffused(obs, deterministic=deterministic)
        return np.asarray(action, dtype=np.float32)
    if cfg.algorithm == "dsrl_sac":
        noise_action, _ = model.predict(obs, deterministic=deterministic)
        noise_action = np.asarray(noise_action, dtype=np.float32).reshape(1, cfg.act_steps, cfg.action_dim)
        noise_t = torch.as_tensor(noise_action, device=cfg.device, dtype=torch.float32)
        action = base_policy(obs, noise_t, return_numpy=True).reshape(-1)
        return action.astype(np.float32)
    raise ValueError(f"Unsupported algorithm: {cfg.algorithm}")


def _capture_frame(env) -> Optional[np.ndarray]:
    frame = None
    try:
        frame = env.render(mode="rgb_array")
    except TypeError:
        try:
            frame = env.render()
        except Exception:
            frame = None
    except Exception:
        frame = None
    if frame is None:
        return None
    frame = np.asarray(frame)
    if frame.ndim != 3:
        return None
    return frame


def _print_step_line(
    episode_id: int,
    total_episodes: int,
    chunk_step: int,
    max_chunk_steps: int,
    ep_return: float,
    running_success: float,
):
    msg = (
        f"[live] ep {episode_id}/{total_episodes} | chunk {chunk_step}/{max_chunk_steps} | "
        f"ep_return {ep_return:.3f} | running_success {running_success:.3f}"
    )
    print(msg, end="\r", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Visual inference for DSRL checkpoints")
    parser.add_argument(
        "--config",
        type=str,
        default="cfg/gym/dsrl_halfcheetah.yaml",
        help="Path to config yaml",
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to RL checkpoint (.zip)")
    parser.add_argument("--episodes", type=int, default=20, help="Number of evaluation episodes")
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Use stochastic policy sampling (default deterministic)",
    )
    parser.add_argument(
        "--realtime-render",
        action="store_true",
        help="Render in real time (human mode when available)",
    )
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Export video files for each episode",
    )
    parser.add_argument(
        "--video-dir",
        type=str,
        default="/home/lidongquan/lidongquan-data/dsrl/traj_vision",
        help="Directory for exported videos",
    )
    parser.add_argument("--video-fps", type=int, default=30, help="Video fps")
    parser.add_argument("--print-every", type=int, default=1, help="Print live stats every N chunk-steps")
    parser.add_argument(
        "--success-threshold",
        type=float,
        default=None,
        help="Episode return threshold for success (default cfg.env.best_reward_threshold_for_success)",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override seed in config")
    return parser.parse_args()


def main():
    args = parse_args()
    _register_resolvers()

    cfg_path = _abs_path(args.config)
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"config not found: {cfg_path}")
    cfg = OmegaConf.load(cfg_path)
    OmegaConf.resolve(cfg)

    if args.seed is not None:
        cfg.seed = int(args.seed)

    cfg.base_policy_path = _abs_path(str(cfg.base_policy_path))
    if OmegaConf.select(cfg, "base_policy_ckpt") is not None:
        cfg.base_policy_ckpt = _abs_path(str(cfg.base_policy_ckpt))
    cfg.normalization_path = _abs_path(str(cfg.normalization_path))
    cfg.dppo_path = _abs_path(str(cfg.dppo_path))
    if OmegaConf.select(cfg, "model.network_path") is not None:
        cfg.model.network_path = cfg.base_policy_path

    backend = str(OmegaConf.select(cfg, "base_policy_backend") or "dppo").lower()
    if backend == "diffusion_policy":
        ckpt_path = OmegaConf.select(cfg, "base_policy_ckpt")
        if ckpt_path is None:
            ckpt_path = cfg.base_policy_path
        if not os.path.exists(str(ckpt_path)):
            raise FileNotFoundError(f"base_policy_ckpt not found: {ckpt_path}")
    else:
        if not os.path.exists(cfg.base_policy_path):
            raise FileNotFoundError(f"base_policy_path not found: {cfg.base_policy_path}")
    if not os.path.exists(cfg.normalization_path):
        raise FileNotFoundError(f"normalization_path not found: {cfg.normalization_path}")

    seed = int(cfg.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    enable_offscreen = bool(args.save_video)
    env = _build_env(cfg, enable_offscreen=enable_offscreen)
    base_policy = load_base_policy(cfg)
    model = _load_agent(cfg, args.checkpoint, base_policy)

    deterministic = not args.stochastic
    max_chunk_steps = int(cfg.env.max_episode_steps / cfg.act_steps)
    rew_offset = float(cfg.env.reward_offset)
    success_threshold = (
        float(args.success_threshold)
        if args.success_threshold is not None
        else float(cfg.env.best_reward_threshold_for_success)
    )

    video_dir = _abs_path(args.video_dir)
    if args.save_video:
        os.makedirs(video_dir, exist_ok=True)

    ep_returns = []
    ep_lens_env = []
    ep_success_threshold = []
    ep_success_offset = []

    realtime_render_disabled = False
    frame_capture_failed = False

    obs, _ = env.reset(seed=seed)

    for ep in range(args.episodes):
        writer = None
        if args.save_video:
            video_path = os.path.join(video_dir, f"halfcheetah_ep_{ep:03d}.mp4")
            writer = imageio.get_writer(video_path, fps=args.video_fps)

        ep_return = 0.0
        ep_chunk_len = 0
        ep_step_success = False
        done = False

        while not done:
            action = _predict_action(model, cfg, obs, base_policy, deterministic=deterministic)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)

            reward = float(reward)
            ep_return += reward
            ep_chunk_len += 1
            if reward > -rew_offset:
                ep_step_success = True

            if args.realtime_render and not realtime_render_disabled:
                try:
                    env.render(mode="human")
                except Exception:
                    realtime_render_disabled = True
                    print("\n[warn] realtime render is unavailable in current runtime, disabling it.")

            if writer is not None:
                frame = _capture_frame(env)
                if frame is not None:
                    writer.append_data(frame)
                elif not frame_capture_failed:
                    frame_capture_failed = True
                    print("\n[warn] frame capture failed; video may be empty.")

            if args.print_every > 0 and ep_chunk_len % args.print_every == 0:
                running = np.mean(ep_success_threshold) if ep_success_threshold else 0.0
                _print_step_line(
                    episode_id=ep + 1,
                    total_episodes=args.episodes,
                    chunk_step=ep_chunk_len,
                    max_chunk_steps=max_chunk_steps,
                    ep_return=ep_return,
                    running_success=running,
                )

        if writer is not None:
            writer.close()

        ep_len_env = ep_chunk_len * cfg.act_steps
        succ_threshold = float(ep_return >= success_threshold)
        succ_offset = float(ep_step_success)

        ep_returns.append(ep_return)
        ep_lens_env.append(ep_len_env)
        ep_success_threshold.append(succ_threshold)
        ep_success_offset.append(succ_offset)

        avg_return = float(np.mean(ep_returns))
        avg_len = float(np.mean(ep_lens_env))
        sr_threshold = float(np.mean(ep_success_threshold))
        sr_offset = float(np.mean(ep_success_offset))
        print(
            "\n"
            f"[episode {ep + 1}/{args.episodes}] "
            f"return={ep_return:.3f}, len_env_steps={ep_len_env}, "
            f"success(threshold={success_threshold:.3f})={int(succ_threshold)}, "
            f"success(reward>-{rew_offset:.3f})={int(succ_offset)} | "
            f"running_avg_return={avg_return:.3f}, running_success={sr_threshold:.3f}, "
            f"running_success_offset={sr_offset:.3f}, running_avg_len={avg_len:.1f}"
        )

        if ep < args.episodes - 1:
            obs, _ = env.reset()

    env.close()

    print("\nInference complete")
    print(f"episodes={len(ep_returns)}")
    print(f"avg_return={np.mean(ep_returns):.4f}")
    print(f"avg_len_env_steps={np.mean(ep_lens_env):.1f}")
    print(f"success_rate_threshold={np.mean(ep_success_threshold):.4f}")
    print(f"success_rate_offset_rule={np.mean(ep_success_offset):.4f}")
    if args.save_video:
        print(f"video_dir={video_dir}")


if __name__ == "__main__":
    main()
