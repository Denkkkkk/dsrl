import os
import warnings
warnings.filterwarnings("ignore")
import math
import torch
import random
import wandb
import numpy as np
import hydra
from omegaconf import OmegaConf
import gym, d4rl
import d4rl.gym_mujoco
import sys
sys.path.append('./dppo')
 
from stable_baselines3 import SAC, DSRL
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from env_utils import (
	DiffusionPolicyEnvWrapper,
	ObservationWrapperRobomimic,
	ObservationWrapperRobomimicHybrid,
	ObservationWrapperGym,
	ActionChunkWrapper,
	make_robomimic_env,
)
from utils import load_base_policy, load_offline_data, collect_rollouts, LoggingCallback

# 允许在配置文件里使用 ${eval:...} / ${round_up:...} 等动态表达式
OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil)
OmegaConf.register_new_resolver("round_down", math.floor)

base_path = os.path.dirname(os.path.abspath(__file__))



@hydra.main(
	config_path=os.path.join(base_path, "cfg/robomimic"), config_name="dsrl_can.yaml", version_base=None
)
def main(cfg: OmegaConf):
	# 解析配置中的动态字段
	OmegaConf.resolve(cfg)

	# 固定随机种子，保证可复现
	random.seed(cfg.seed)
	np.random.seed(cfg.seed)
	torch.manual_seed(cfg.seed)

	# 可选地初始化 WandB 日志
	if cfg.use_wandb:
		wandb.init(
			project=cfg.wandb.project,
			name=cfg.name,
			group=cfg.wandb.group,
			monitor_gym=True,
			save_code=True,
			config=OmegaConf.to_container(cfg, resolve=True),
		)

	# 以“动作块”为单位的最大步数（环境一步=act_steps 个真实动作）
	MAX_STEPS = int(cfg.env.max_episode_steps / cfg.act_steps)
	obs_mode = str(OmegaConf.select(cfg, "env.obs_mode") or "lowdim")
	policy_type = OmegaConf.select(cfg, "policy_type")
	if policy_type is None:
		policy_type = "MultiInputPolicy" if obs_mode == "hybrid_image" else "MlpPolicy"
	else:
		policy_type = str(policy_type)

	num_env = cfg.env.n_envs
	def make_env():
		# Gym 低维任务：先做观测归一化
		if cfg.env_name in ['halfcheetah-medium-v2', 'hopper-medium-v2', 'walker2d-medium-v2']:
			env = gym.make(cfg.env_name)
			env = ObservationWrapperGym(env, cfg.normalization_path)
		# Robomimic 任务：按 env_meta 构建，并转为低维状态
		elif cfg.env_name in ['lift', 'can', 'square', 'transport']:
			if obs_mode == "hybrid_image":
				low_dim_keys = cfg.env.wrappers.robomimic_image.low_dim_keys
				image_keys = cfg.env.wrappers.robomimic_image.image_keys
				env = make_robomimic_env(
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
					env=cfg.env_name,
					normalization_path=cfg.normalization_path,
					low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
					use_image_obs=False,
					dppo_path=cfg.dppo_path,
				)
				env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
		# 动作分块包装：一次输出 act_steps 个动作
		env = ActionChunkWrapper(env, cfg, max_episode_steps=cfg.env.max_episode_steps)
		return env

	# 加载/实例化扩散基座策略（DPPO diffusion），并包装成可调用接口
	base_policy = load_base_policy(cfg)
	# 训练环境：多进程向量化
	env = make_vec_env(make_env, n_envs=num_env, vec_env_cls=SubprocVecEnv)
	# DSRL-SAC 需要把动作空间映射到扩散噪声空间
	if cfg.algorithm == 'dsrl_sac':
		env = DiffusionPolicyEnvWrapper(env, cfg, base_policy)
	env.seed(cfg.seed + 1)
	post_linear_modules = None
	# 可选的 LayerNorm（用于稳定训练）
	if cfg.train.use_layer_norm:
		post_linear_modules = [torch.nn.LayerNorm]

	# 构建 actor/critic 网络结构
	net_arch = []
	for _ in range(cfg.train.num_layers):
		net_arch.append(cfg.train.layer_size)
	policy_kwargs = dict(
		net_arch=dict(pi=net_arch, qf=net_arch),
		activation_fn=torch.nn.Tanh,
		log_std_init=0.0,
		post_linear_modules=post_linear_modules,
		n_critics=cfg.train.n_critics,
	)
	#ldq 模型的配置
	if cfg.algorithm == 'dsrl_sac':
		# DSRL-SAC：把噪声动作当作 SAC 动作
		model = SAC(
			policy_type,
			env,
			learning_rate=cfg.train.actor_lr,
			buffer_size=20000000,      # Replay buffer size
			learning_starts=1,    # How many steps before learning starts (total steps for all env combined)
			batch_size=cfg.train.batch_size,
			tau=cfg.train.tau,                # Target network update rate
			gamma=cfg.train.discount,               # Discount factor
			train_freq=cfg.train.train_freq,             # Update the model every train_freq steps
			gradient_steps=cfg.train.utd,         # How many gradient steps to do at each update
			action_noise=None,        # No additional action noise
			optimize_memory_usage=False,
			ent_coef="auto" if cfg.train.ent_coef == -1 else cfg.train.ent_coef,          # Automatic entropy tuning
			target_update_interval=1, # Update target network every interval
			target_entropy="auto" if cfg.train.target_ent == -1 else cfg.train.target_ent,    # Automatic target entropy
			use_sde=False,
			sde_sample_freq=-1,
			tensorboard_log=cfg.logdir,
			verbose=1,
			policy_kwargs=policy_kwargs,
		)
	elif cfg.algorithm == 'dsrl_na':
		# DSRL-NA：噪声评论家 + 通过 diffusion_policy 生成动作
		model = DSRL(
			policy_type,
			env,
			learning_rate=cfg.train.actor_lr,
			buffer_size=10000000,      # Replay buffer size
			learning_starts=1,    # How many steps before learning starts (total steps for all env combined)
			batch_size=cfg.train.batch_size,
			tau=cfg.train.tau,                # Target network update rate
			gamma=cfg.train.discount,               # Discount factor
			train_freq=cfg.train.train_freq,             # Update the model every train_freq steps
			gradient_steps=cfg.train.utd,         # How many gradient steps to do at each update
			action_noise=None,        # No additional action noise
			optimize_memory_usage=False,
			ent_coef="auto" if cfg.train.ent_coef == -1 else cfg.train.ent_coef,          # Automatic entropy tuning
			target_update_interval=1, # Update target network every interval
			target_entropy="auto" if cfg.train.target_ent == -1 else cfg.train.target_ent,    # Automatic target entropy
			use_sde=False,
			sde_sample_freq=-1,
			tensorboard_log=cfg.logdir,
			verbose=1,
			policy_kwargs=policy_kwargs,
			diffusion_policy=base_policy,
			diffusion_act_dim=(cfg.act_steps, cfg.action_dim),
			noise_critic_grad_steps=cfg.train.noise_critic_grad_steps,
			critic_backup_combine_type=cfg.train.critic_backup_combine_type,
		)

	# 保存 RL checkpoint
	checkpoint_callback = CheckpointCallback(
		save_freq=cfg.save_model_interval, 
		save_path=cfg.logdir+'/checkpoint/',
		name_prefix='ft_policy',
		save_replay_buffer=cfg.save_replay_buffer, 
		save_vecnormalize=True,
	)

	num_env_eval = cfg.env.n_eval_envs
	# 评估环境：单独构建一组向量环境
	eval_env = make_vec_env(make_env, n_envs=num_env_eval, vec_env_cls=SubprocVecEnv)
	if cfg.algorithm == 'dsrl_sac':
		eval_env = DiffusionPolicyEnvWrapper(eval_env, cfg, base_policy)
	eval_env.seed(cfg.seed + num_env + 1) 

	# 评估与训练日志（评估逻辑在 LoggingCallback 内）
	logging_callback = LoggingCallback(
		action_chunk = cfg.act_steps, 
		eval_episodes = int(cfg.num_evals / num_env_eval), 
		log_freq=MAX_STEPS, 
		use_wandb=cfg.use_wandb, 
		eval_env=eval_env, 
		eval_freq=cfg.eval_interval,
		num_train_env=num_env,
		num_eval_env=num_env_eval,
		rew_offset=cfg.env.reward_offset,
		algorithm=cfg.algorithm,
		max_steps=MAX_STEPS,
		deterministic_eval=cfg.deterministic_eval,
	)

	# 训练前先跑一轮评估作为基线
	logging_callback.evaluate(model, deterministic=False)
	if cfg.deterministic_eval:
		logging_callback.evaluate(model, deterministic=True)
	logging_callback.log_count += 1

	# 可选：加载离线数据到 replay buffer（仅 dsrl_na）
	if cfg.load_offline_data:
		load_offline_data(model, cfg.offline_data_path, num_env)
	# 可选：用基座 diffusion policy 先填充一部分 replay buffer
	if cfg.train.init_rollout_steps > 0:
		collect_rollouts(model, env, cfg.train.init_rollout_steps, base_policy, cfg)	
		logging_callback.set_timesteps(cfg.train.init_rollout_steps * num_env)

	callbacks = [checkpoint_callback, logging_callback]
	# 开始训练
	model.learn(
		total_timesteps=20000000,
		callback = callbacks
	)

	# 保存最终模型
	if len(cfg.name) > 0:
		model.save(cfg.logdir+"/checkpoint/final")

	# 关闭环境与 WandB
	env.close()
	if cfg.use_wandb:
		wandb.finish()


if __name__ == "__main__":
	main()
