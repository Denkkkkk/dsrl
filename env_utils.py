import os
import numpy as np
from omegaconf import OmegaConf
import torch
import hydra
import sys
import gym
import gymnasium
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnvWrapper
import json

from dppo.env.gym_utils.wrapper import wrapper_dict
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.obs_utils as ObsUtils

# 处理cfg定义的low_dim_keys字段，
def make_robomimic_env(
	render=False,
	env='square',
	normalization_path=None,
	low_dim_keys=None,
	image_keys=None,
	use_image_obs=False,
	dppo_path=None,
):
	if use_image_obs:
		wrappers = OmegaConf.create({})
	else:
		wrappers = OmegaConf.create({
			'robomimic_lowdim': {
				'normalization_path': normalization_path,
				'low_dim_keys': low_dim_keys,
			},
		})
	obs_modality_dict = {
		"low_dim": low_dim_keys,
		"rgb": (
			image_keys if use_image_obs else None
		),
	}
	if obs_modality_dict["rgb"] is None:
		obs_modality_dict.pop("rgb")
	ObsUtils.initialize_obs_modality_mapping_from_dict(obs_modality_dict)
	robomimic_env_cfg_path = f'{dppo_path}/cfg/robomimic/env_meta/{env}.json'
	with open(robomimic_env_cfg_path, "r") as f:
		env_meta = json.load(f)
	env_meta["reward_shaping"] = False
	env = EnvUtils.create_env_from_metadata(
		env_meta=env_meta,
		render=False,
		render_offscreen=render,
		use_image_obs=use_image_obs,				# 低维模式仅用 state，图像模式则同时请求相机观测
	)
	env.env.hard_reset = False
	for wrapper, args in wrappers.items():
		env = wrapper_dict[wrapper](env, **args)
	return env


class ObservationWrapperRobomimic(gym.Env):
	def __init__(
		self,
		env,
		reward_offset=1,
	):
		self.env = env
		self.action_space = env.action_space
		self.observation_space = env.observation_space
		self.reward_offset = reward_offset

	def seed(self, seed=None):
		if seed is not None:
			np.random.seed(seed=seed)
		else:
			np.random.seed()

	def reset(self, **kwargs):
		options = kwargs.get("options", {})
		new_seed = options.get("seed", None)
		if new_seed is not None:
			self.seed(seed=new_seed)
		raw_obs = self.env.reset()
		obs = raw_obs['state'].flatten()
		return obs

	def step(self, action):
		raw_obs, reward, done, info = self.env.step(action)
		reward = (reward - self.reward_offset)
		obs = raw_obs['state'].flatten()
		return obs, reward, done, info

	def render(self, **kwargs):
		return self.env.render(**kwargs)


class ObservationWrapperRobomimicHybrid(gym.Env):
	def __init__(
		self,
		env,
		low_dim_keys,
		image_keys,
		normalization_path,
		reward_offset=1,
	):
		self.env = env
		self.low_dim_keys = list(low_dim_keys)
		self.image_keys = list(image_keys)
		self.reward_offset = reward_offset
		self.normalization = np.load(normalization_path)
		self.obs_min = self.normalization["obs_min"]
		self.obs_max = self.normalization["obs_max"]
		self.action_min = self.normalization["action_min"]
		self.action_max = self.normalization["action_max"]
		self._lowdim_slices = []

		obs_example = self._get_raw_obs_example()
		obs_space = spaces.Dict()
		offset = 0
		for key in self.low_dim_keys:
			dim = int(np.prod(obs_example[key].shape))
			self._lowdim_slices.append((key, offset, offset + dim))
			offset += dim
			obs_space[key] = spaces.Box(
				low=-np.ones(dim, dtype=np.float32),
				high=np.ones(dim, dtype=np.float32),
				dtype=np.float32,
			)
		for key in self.image_keys:
			img = self._to_chw(obs_example[key])
			obs_space[key] = spaces.Box(
				low=np.zeros_like(img, dtype=np.float32),
				high=np.ones_like(img, dtype=np.float32),
				dtype=np.float32,
			)

		self.observation_space = obs_space
		self.action_space = spaces.Box(
			low=-np.ones_like(self.action_min, dtype=np.float32),
			high=np.ones_like(self.action_max, dtype=np.float32),
			dtype=np.float32,
		)

	def _get_raw_obs_example(self):
		if hasattr(self.env, "get_observation"):
			return self.env.get_observation()
		return self.env.reset()

	def seed(self, seed=None):
		if seed is not None:
			np.random.seed(seed=seed)
		else:
			np.random.seed()

	def _to_chw(self, img):
		img = np.asarray(img)
		if img.ndim != 3:
			raise ValueError(f"Expected 3D image, got shape {img.shape}")
		if img.shape[0] != 3 and img.shape[-1] == 3:
			img = np.transpose(img, (2, 0, 1))
		img = img.astype(np.float32)
		if img.max() > 1.0:
			img = img / 255.0
		return img

	def _normalize_lowdim(self, raw_obs):
		vec = np.concatenate([np.asarray(raw_obs[k]).reshape(-1) for k in self.low_dim_keys], axis=0)
		vec = 2 * ((vec - self.obs_min) / (self.obs_max - self.obs_min + 1e-6) - 0.5)
		obs = {}
		for key, start, end in self._lowdim_slices:
			obs[key] = vec[start:end].astype(np.float32)
		return obs

	def _process_obs(self, raw_obs):
		obs = self._normalize_lowdim(raw_obs)
		for key in self.image_keys:
			obs[key] = self._to_chw(raw_obs[key]).astype(np.float32)
		return obs

	def _unnormalize_action(self, action):
		action = (np.asarray(action) + 1.0) / 2.0
		return action * (self.action_max - self.action_min) + self.action_min

	def reset(self, **kwargs):
		options = kwargs.get("options", {})
		new_seed = options.get("seed", None)
		if new_seed is not None:
			self.seed(seed=new_seed)
		raw_obs = self.env.reset()
		return self._process_obs(raw_obs)

	def step(self, action):
		raw_action = self._unnormalize_action(action)
		raw_obs, reward, done, info = self.env.step(raw_action)
		reward = (reward - self.reward_offset)
		obs = self._process_obs(raw_obs)
		return obs, reward, done, info

	def render(self, **kwargs):
		return self.env.render(**kwargs)
	

class ObservationWrapperGym(gym.Env):
	def __init__(
		self,
		env,
		normalization_path,
	):
		self.env = env
		self.action_space = env.action_space
		self.observation_space = env.observation_space
		normalization = np.load(normalization_path)
		self.obs_min = normalization["obs_min"]
		self.obs_max = normalization["obs_max"]
		self.action_min = normalization["action_min"]
		self.action_max = normalization["action_max"]

	def seed(self, seed=None):
		if seed is not None:
			np.random.seed(seed=seed)
		else:
			np.random.seed()

	def reset(self, **kwargs):
		options = kwargs.get("options", {})
		new_seed = options.get("seed", None)
		if new_seed is not None:
			self.seed(seed=new_seed)
		raw_obs = self.env.reset()
		obs = self.normalize_obs(raw_obs)
		return obs

	def step(self, action):
		raw_action = self.unnormalize_action(action)
		raw_obs, reward, done, info = self.env.step(raw_action)
		obs = self.normalize_obs(raw_obs)
		return obs, reward, done, info

	def render(self, **kwargs):
		return self.env.render(**kwargs)
	
	def normalize_obs(self, obs):
		return 2 * ((obs - self.obs_min) / (self.obs_max - self.obs_min + 1e-6) - 0.5)

	def unnormalize_action(self, action):
		action = (action + 1) / 2
		return action * (self.action_max - self.action_min) + self.action_min
	

# 定义actionchunk
class ActionChunkWrapper(gymnasium.Env):
	def __init__(self, env, cfg, max_episode_steps=300):
		self.max_episode_steps = max_episode_steps
		self.env = env
		self.act_steps = cfg.act_steps
		self.action_space = spaces.Box(
			low=np.tile(env.action_space.low, cfg.act_steps),
			high=np.tile(env.action_space.high, cfg.act_steps),
			dtype=np.float32
		)
		if isinstance(env.observation_space, spaces.Dict):
			self.observation_space = env.observation_space
		else:
			self.observation_space = spaces.Box(
				low=-np.ones(cfg.obs_dim),
				high=np.ones(cfg.obs_dim),
				dtype=np.float32
			)
		self.count = 0

	def reset(self, seed=None):
		obs = self.env.reset(seed=seed)
		self.count = 0
		return obs, {}
	
	def step(self, action):
		if len(action.shape) == 1:
			action = action.reshape(self.act_steps, -1)
		obs_ = []
		reward_ = []
		done_ = []
		info_ = []
		done_i = False
		for i in range(action.shape[0]):
			self.count += 1
			obs_i, reward_i, done_i, info_i = self.env.step(action[i])
			obs_.append(obs_i)
			reward_.append(reward_i)
			done_.append(done_i)
			info_.append(info_i)
		obs = obs_[-1]
		reward = sum(reward_)
		done = np.max(done_)
		info = info_[-1]
		if self.count >= self.max_episode_steps:
			done = True
		if done:
			info['terminal_observation'] = obs
		return obs, reward, done, False, info

	def render(self, **kwargs):
		return self.env.render(**kwargs)
	
	def close(self):
		return
	

class DiffusionPolicyEnvWrapper(VecEnvWrapper):
	def __init__(self, env, cfg, base_policy):
		super().__init__(env)
		self.action_horizon = cfg.act_steps
		self.action_dim = cfg.action_dim
		self.action_space = spaces.Box(
			low=-cfg.train.action_magnitude*np.ones(self.action_dim*self.action_horizon),
			high=cfg.train.action_magnitude*np.ones(self.action_dim*self.action_horizon),
			dtype=np.float32
		)
		self.obs_dim = cfg.obs_dim
		self.observation_space = env.observation_space
		self.env = env
		if hasattr(cfg, "model") and hasattr(cfg.model, "device"):
			self.device = cfg.model.device
		else:
			self.device = cfg.device
		self.base_policy = base_policy
		self.obs = None

	def step_async(self, actions):
		actions = torch.tensor(actions, device=self.device, dtype=torch.float32)
		actions = actions.view(-1, self.action_horizon, self.action_dim)
		diffused_actions = self.base_policy(self.obs, actions)
		self.venv.step_async(diffused_actions)

	def step_wait(self):
		obs, rewards, dones, infos = self.venv.step_wait()
		if isinstance(obs, dict):
			self.obs = {
				k: torch.as_tensor(v, device=self.device, dtype=torch.float32)
				for k, v in obs.items()
			}
			obs_out = {
				k: v.detach().cpu().numpy()
				for k, v in self.obs.items()
			}
			return obs_out, rewards, dones, infos
		self.obs = torch.tensor(obs, device=self.device, dtype=torch.float32)
		obs_out = self.obs
		return obs_out.detach().cpu().numpy(), rewards, dones, infos

	def reset(self):
		obs = self.venv.reset()
		if isinstance(obs, dict):
			self.obs = {
				k: torch.as_tensor(v, device=self.device, dtype=torch.float32)
				for k, v in obs.items()
			}
			return {k: v.detach().cpu().numpy() for k, v in self.obs.items()}
		self.obs = torch.tensor(obs, device=self.device, dtype=torch.float32)
		obs_out = self.obs
		return obs_out.detach().cpu().numpy()
	
