import torch
import wandb
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
import hydra
import os
import dill
from omegaconf import OmegaConf



class DPPOBasePolicyWrapper:
	def __init__(self, base_policy):
		self.base_policy = base_policy
		
	def __call__(self, obs, initial_noise, return_numpy=True):
		cond = {
			"state": obs,
			"noise_action": initial_noise,
		}
		with torch.no_grad():
			samples = self.base_policy(cond=cond, deterministic=True)
		diffused_actions = (samples.trajectories.detach())
		if return_numpy:
			diffused_actions = diffused_actions.cpu().numpy()
		return diffused_actions	


class DiffusionPolicyBasePolicyWrapper:
	def __init__(self, base_policy, device):
		self.base_policy = base_policy
		self.device = torch.device(device)
		self.expected_obs_keys = None
		normalizer = getattr(base_policy, "normalizer", None)
		if normalizer is not None and hasattr(normalizer, "params_dict"):
			keys = [k for k in normalizer.params_dict.keys() if k != "action"]
			if len(keys) > 0:
				self.expected_obs_keys = list(keys)

	def _to_obs_dict(self, obs):
		if isinstance(obs, dict):
			obs_dict = {}
			keys = self.expected_obs_keys if self.expected_obs_keys is not None else list(obs.keys())
			for key in keys:
				if key not in obs:
					continue
				value = obs[key]
				tensor = torch.as_tensor(value, device=self.device, dtype=torch.float32)
				# Convert [B, ...] to [B, To=1, ...]
				if tensor.ndim in (2, 4):
					tensor = tensor.unsqueeze(1)
				# Handle uint8 image observations from SB3 dict envs.
				if tensor.ndim >= 4 and torch.max(tensor) > 1.0:
					tensor = tensor / 255.0
				obs_dict[key] = tensor
			if len(obs_dict) == 0:
				raise KeyError(
					f"No matching observation keys for diffusion policy. "
					f"expected={self.expected_obs_keys}, got={list(obs.keys())}"
				)
			return obs_dict

		tensor = torch.as_tensor(obs, device=self.device, dtype=torch.float32)
		if tensor.ndim == 2:
			tensor = tensor.unsqueeze(1)
		return {"state": tensor}

	def __call__(self, obs, initial_noise, return_numpy=True):
		obs_dict = self._to_obs_dict(obs)
		initial_noise = torch.as_tensor(initial_noise, device=self.device, dtype=torch.float32)
		with torch.no_grad():
			result = self.base_policy.predict_action(obs_dict, initial_noise=initial_noise)
		diffused_actions = result["action"].detach()
		if return_numpy:
			diffused_actions = diffused_actions.cpu().numpy()
		return diffused_actions


def _load_diffusion_policy_from_ckpt(cfg):
	ckpt_path = OmegaConf.select(cfg, "base_policy_ckpt")
	if ckpt_path is None:
		ckpt_path = cfg.base_policy_path
	ckpt_path = os.path.abspath(str(ckpt_path))
	if not os.path.exists(ckpt_path):
		raise FileNotFoundError(f"Diffusion policy checkpoint not found: {ckpt_path}")

	device = str(OmegaConf.select(cfg, "device") or "cpu")
	with open(ckpt_path, "rb") as f:
		payload = torch.load(f, pickle_module=dill, map_location=device)
	ws_cfg = payload["cfg"]
	workspace_cls = hydra.utils.get_class(ws_cfg._target_)
	workspace = workspace_cls(ws_cfg)
	workspace.load_payload(payload, exclude_keys=None, include_keys=None)

	use_ema_cfg = OmegaConf.select(cfg, "base_policy_use_ema")
	use_ema = True if use_ema_cfg is None else bool(use_ema_cfg)
	if use_ema and hasattr(workspace, "ema_model") and workspace.ema_model is not None:
		policy = workspace.ema_model
	else:
		policy = workspace.model

	policy = policy.to(device)
	policy.eval()
	return DiffusionPolicyBasePolicyWrapper(policy, device=device)


def load_base_policy(cfg):
	backend = str(OmegaConf.select(cfg, "base_policy_backend") or "dppo").lower()
	if backend == "dppo":
		base_policy = hydra.utils.instantiate(cfg.model)
		base_policy = base_policy.eval()
		return DPPOBasePolicyWrapper(base_policy)
	if backend == "diffusion_policy":
		return _load_diffusion_policy_from_ckpt(cfg)
	raise ValueError(f"Unsupported base_policy_backend: {backend}")


class LoggingCallback(BaseCallback):
	def __init__(self, 
		action_chunk=4, 
		log_freq=1000,
		use_wandb=True, 
		eval_env=None, 
		eval_freq=70, 
		eval_episodes=2, 
		verbose=0, 
		rew_offset=0, 
		num_train_env=1,
		num_eval_env=1,
		algorithm='dsrl_sac',
		max_steps=-1,
		deterministic_eval=False,
	):
		super().__init__(verbose)
		self.action_chunk = action_chunk
		self.log_freq = log_freq
		self.episode_rewards = []
		self.episode_lengths = []
		self.use_wandb = use_wandb
		self.eval_env = eval_env
		self.eval_episodes = eval_episodes
		self.eval_freq = eval_freq
		self.log_count = 0
		self.total_reward = 0
		self.rew_offset = rew_offset
		self.total_timesteps = 0
		self.num_train_env = num_train_env
		self.num_eval_env = num_eval_env
		self.episode_success = np.zeros(self.num_train_env)
		self.episode_completed = np.zeros(self.num_train_env)
		self.algorithm = algorithm
		self.max_steps = max_steps
		self.deterministic_eval = deterministic_eval

	def _on_step(self):
		for info in self.locals['infos']:
			if 'episode' in info:
				self.episode_rewards.append(info['episode']['r'])
				self.episode_lengths.append(info['episode']['l'])
		rew = self.locals['rewards']
		self.total_reward += np.mean(rew)
		self.episode_success[rew > -self.rew_offset] = 1
		self.episode_completed[self.locals['dones']] = 1
		self.total_timesteps += self.action_chunk * self.model.n_envs
		if self.n_calls % self.log_freq == 0:
			if len(self.episode_rewards) > 0:
				if self.use_wandb:
					self.log_count += 1
					wandb.log({
						"train/ep_len_mean": np.mean(self.episode_lengths),
						"train/success_rate": np.sum(self.episode_success) / np.sum(self.episode_completed),
						"train/ep_rew_mean": np.mean(self.episode_rewards),
						"train/rew_mean": np.mean(self.total_reward),
						"train/timesteps": self.total_timesteps,
						"train/ent_coef": self.locals['self'].logger.name_to_value['train/ent_coef'],
						"train/actor_loss": self.locals['self'].logger.name_to_value['train/actor_loss'],
						"train/critic_loss": self.locals['self'].logger.name_to_value['train/critic_loss'],
						"train/ent_coef_loss": self.locals['self'].logger.name_to_value['train/ent_coef_loss'],
					}, step=self.log_count)
					if np.sum(self.episode_completed) > 0:
						wandb.log({
							"train/success_rate": np.sum(self.episode_success) / np.sum(self.episode_completed),
						}, step=self.log_count)
					if self.algorithm == 'dsrl_na':
						wandb.log({
							"train/noise_critic_loss": self.locals['self'].logger.name_to_value['train/noise_critic_loss'],
						}, step=self.log_count)
				self.episode_rewards = []
				self.episode_lengths = []
				self.total_reward = 0
				self.episode_success = np.zeros(self.num_train_env)
				self.episode_completed = np.zeros(self.num_train_env)

		if self.n_calls % self.eval_freq == 0:
			self.evaluate(self.locals['self'], deterministic=False)
			if self.deterministic_eval:
				self.evaluate(self.locals['self'], deterministic=True)
		return True
	
	def evaluate(self, agent, deterministic=False):
		if self.eval_episodes > 0:
			env = self.eval_env
			with torch.no_grad():
				success, rews = [], []
				rew_total, total_ep = 0, 0
				rew_ep = np.zeros(self.num_eval_env)
				for i in range(self.eval_episodes):
					obs = env.reset()
					if isinstance(obs, dict):
						n_obs = next(iter(obs.values())).shape[0]
					else:
						n_obs = obs.shape[0]
					success_i = np.zeros(n_obs)
					r = []
					for _ in range(self.max_steps):
						if self.algorithm == 'dsrl_sac':
							action, _ = agent.predict(obs, deterministic=deterministic)
						elif self.algorithm == 'dsrl_na':
							action, _ = agent.predict_diffused(obs, deterministic=deterministic)
						next_obs, reward, done, info = env.step(action)
						obs = next_obs
						rew_ep += reward
						rew_total += sum(rew_ep[done])
						rew_ep[done] = 0 
						total_ep += np.sum(done)
						success_i[reward > -self.rew_offset] = 1
						r.append(reward)
					success.append(success_i.mean())
					rews.append(np.mean(np.array(r)))
					print(f'eval episode {i} at timestep {self.total_timesteps}')
				success_rate = np.mean(success)
				if total_ep > 0:
					avg_rew = rew_total / total_ep
				else:
					avg_rew = 0
				if self.use_wandb:
					name = 'eval'
					if deterministic:
						wandb.log({
							f"{name}/success_rate_deterministic": success_rate,
							f"{name}/reward_deterministic": avg_rew,
						}, step=self.log_count)
					else:
						wandb.log({
							f"{name}/success_rate": success_rate,
							f"{name}/reward": avg_rew,
							f"{name}/timesteps": self.total_timesteps,
						}, step=self.log_count)

	def set_timesteps(self, timesteps):
		self.total_timesteps = timesteps



def collect_rollouts(model, env, num_steps, base_policy, cfg):
	obs = env.reset()
	for i in range(num_steps):
		noise = torch.randn(cfg.env.n_envs, cfg.act_steps, cfg.action_dim).to(device=cfg.device)
		if cfg.algorithm == 'dsrl_sac':
			noise[noise < -cfg.train.action_magnitude] = -cfg.train.action_magnitude
			noise[noise > cfg.train.action_magnitude] = cfg.train.action_magnitude
		if isinstance(obs, dict):
			obs_input = {
				k: torch.as_tensor(v, device=cfg.device, dtype=torch.float32)
				for k, v in obs.items()
			}
		else:
			obs_input = torch.tensor(obs, device=cfg.device, dtype=torch.float32)
		action = base_policy(obs_input, noise)
		next_obs, reward, done, info = env.step(action)
		if cfg.algorithm == 'dsrl_na':
			action_store = action
		elif cfg.algorithm == 'dsrl_sac':
			action_store = noise.detach().cpu().numpy()
		action_store = action_store.reshape(-1, action_store.shape[1] * action_store.shape[2])
		if cfg.algorithm == 'dsrl_sac':
			action_store = model.policy.scale_action(action_store)
		model.replay_buffer.add(
				obs=obs,
				next_obs=next_obs,
				action=action_store,
				reward=reward,
				done=done,
				infos=info,
			)
		obs = next_obs
	model.replay_buffer.final_offline_step()
	


def load_offline_data(model, offline_data_path, n_env):
	# this function should only be applied with dsrl_na
	offline_data = np.load(offline_data_path)
	obs = offline_data['states']
	next_obs = offline_data['states_next']
	actions = offline_data['actions']
	rewards = offline_data['rewards']
	terminals = offline_data['terminals']
	for i in range(int(obs.shape[0]/n_env)):
		model.replay_buffer.add(
					obs=obs[n_env*i:n_env*i+n_env],
					next_obs=next_obs[n_env*i:n_env*i+n_env],
					action=actions[n_env*i:n_env*i+n_env],
					reward=rewards[n_env*i:n_env*i+n_env],
					done=terminals[n_env*i:n_env*i+n_env],
					infos=[{}] * n_env,
				)
	model.replay_buffer.final_offline_step()
