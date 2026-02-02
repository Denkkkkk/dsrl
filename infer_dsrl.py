import os
import random
import sys
from typing import Optional

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

import gym, d4rl  # noqa: F401
import d4rl.gym_mujoco  # noqa: F401

sys.path.append("./dppo")

from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from env_utils import (
	ActionChunkWrapper,
	DiffusionPolicyEnvWrapper,
	ObservationWrapperGym,
	ObservationWrapperRobomimic,
	make_robomimic_env,
)
from utils import load_base_policy


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _abs_path(path: str) -> str:
	if os.path.isabs(path):
		return path
	return os.path.normpath(os.path.join(BASE_DIR, path))


def _resolve_ckpt_path(path: str, fallback_root: Optional[str]) -> str:
	abs_path = _abs_path(path)
	if os.path.exists(abs_path):
		return abs_path
	if not fallback_root:
		return abs_path
	fallback_root = _abs_path(fallback_root)
	if not os.path.exists(fallback_root):
		return abs_path
	prefixes = ["./dppo/log", "dppo/log"]
	for prefix in prefixes:
		if path.startswith(prefix):
			suffix = path[len(prefix):].lstrip("/\\")
			candidate = os.path.join(fallback_root, suffix)
			if os.path.exists(candidate):
				return candidate
	if "/dppo/log/" in abs_path:
		suffix = abs_path.split("/dppo/log/", 1)[1]
		candidate = os.path.join(fallback_root, suffix)
		if os.path.exists(candidate):
			return candidate
	return abs_path


def _build_env(cfg):
	def make_env():
		if cfg.env_name in ["halfcheetah-medium-v2", "hopper-medium-v2", "walker2d-medium-v2"]:
			env = gym.make(cfg.env_name)
			env = ObservationWrapperGym(env, cfg.normalization_path)
		elif cfg.env_name in ["lift", "can", "square", "transport"]:
			env = make_robomimic_env(
				env=cfg.env_name,
				normalization_path=cfg.normalization_path,
				low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
				dppo_path=cfg.dppo_path,
			)
			env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
		else:
			raise ValueError(f"Unsupported env_name: {cfg.env_name}")
		env = ActionChunkWrapper(env, cfg, max_episode_steps=cfg.env.max_episode_steps)
		return env

	return make_env


def _load_agent(algorithm: str, ckpt_path: str, env, device: str, base_policy):
	if algorithm == "dsrl_sac":
		from stable_baselines3.sac import SAC

		model = SAC.load(ckpt_path, env=env, device=device)
		return model
	if algorithm == "dsrl_na":
		from stable_baselines3.dsrl.dsrl import DSRL

		model = DSRL.load(ckpt_path, env=env, device=device)
		model.diffusion_policy = base_policy
		return model
	raise ValueError(f"Unsupported algorithm: {algorithm}")


@hydra.main(config_path=os.path.join(BASE_DIR, "cfg/robomimic"), config_name="dsrl_can.yaml", version_base=None)
def main(cfg):
	OmegaConf.resolve(cfg)

	seed = int(cfg.seed)
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)

	checkpoint_root = OmegaConf.select(cfg, "checkpoint_root") or "./checkpoints/public"
	base_policy_path = _resolve_ckpt_path(cfg.base_policy_path, checkpoint_root)
	normalization_path = _resolve_ckpt_path(cfg.normalization_path, checkpoint_root)

	cfg.base_policy_path = base_policy_path
	cfg.normalization_path = normalization_path
	cfg.model.network_path = base_policy_path

	base_policy = load_base_policy(cfg)

	num_envs = int(OmegaConf.select(cfg, "eval_envs") or cfg.env.n_eval_envs or 1)
	vec_env_cls = DummyVecEnv if num_envs == 1 else SubprocVecEnv
	make_env = _build_env(cfg)
	env = make_vec_env(make_env, n_envs=num_envs, vec_env_cls=vec_env_cls)

	agent_ckpt = OmegaConf.select(cfg, "agent_checkpoint")
	use_agent = agent_ckpt is not None and len(str(agent_ckpt)) > 0

	if use_agent:
		agent_ckpt = _abs_path(str(agent_ckpt))
		if not os.path.exists(agent_ckpt):
			raise FileNotFoundError(f"Agent checkpoint not found: {agent_ckpt}")
		if cfg.algorithm == "dsrl_sac":
			env = DiffusionPolicyEnvWrapper(env, cfg, base_policy)
		model = _load_agent(cfg.algorithm, agent_ckpt, env, cfg.device, base_policy)
	else:
		model = None

	env.seed(seed + 1)

	max_steps = int(cfg.env.max_episode_steps / cfg.act_steps)
	total_episodes = int(OmegaConf.select(cfg, "eval_episodes") or cfg.num_evals or num_envs)
	total_episodes = max(total_episodes, num_envs)

	obs = env.reset()
	ep_rewards = np.zeros(num_envs)
	ep_lengths = np.zeros(num_envs)
	ep_success = np.zeros(num_envs)
	rew_offset = float(cfg.env.reward_offset)

	done_rewards = []
	done_lengths = []
	done_success = []

	noise_std = float(OmegaConf.select(cfg, "noise_std") or 0.0)
	noise_clip = float(cfg.train.action_magnitude)

	while len(done_rewards) < total_episodes:
		if use_agent:
			if cfg.algorithm == "dsrl_sac":
				action, _ = model.predict(obs, deterministic=True)
			else:
				action, _ = model.predict_diffused(obs, deterministic=True)
		else:
			obs_t = torch.tensor(obs, device=cfg.device, dtype=torch.float32)
			noise = torch.zeros((num_envs, cfg.act_steps, cfg.action_dim), device=cfg.device)
			if noise_std > 0:
				noise = noise + noise_std * torch.randn_like(noise)
			noise = torch.clamp(noise, -noise_clip, noise_clip)
			action = base_policy(obs_t, noise)
			action = action.reshape(num_envs, -1)

		obs, rewards, dones, infos = env.step(action)
		rewards = np.asarray(rewards)
		dones = np.asarray(dones)

		ep_rewards += rewards
		ep_lengths += 1
		ep_success[rewards > -rew_offset] = 1

		for i in range(num_envs):
			if dones[i]:
				done_rewards.append(ep_rewards[i])
				done_lengths.append(int(ep_lengths[i] * cfg.act_steps))
				done_success.append(ep_success[i])
				ep_rewards[i] = 0
				ep_lengths[i] = 0
				ep_success[i] = 0
				if len(done_rewards) >= total_episodes:
					break

	mean_reward = float(np.mean(done_rewards)) if done_rewards else 0.0
	mean_length = float(np.mean(done_lengths)) if done_lengths else 0.0
	success_rate = float(np.mean(done_success)) if done_success else 0.0

	print("Inference complete")
	print(f"episodes: {len(done_rewards)}")
	print(f"avg_reward: {mean_reward:.4f}")
	print(f"avg_length: {mean_length:.1f}")
	print(f"success_rate: {success_rate:.4f}")


if __name__ == "__main__":
	main()
