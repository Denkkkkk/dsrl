# DSRL Inference Guide

This guide shows how to run inference in simulation with the checkpoints you already downloaded under `./checkpoints/public`.

## Where `./dppo/log` is defined

The default `./dppo/log` path is **not a global setting**. It is hard-coded in the DSRL config files:

- `cfg/gym/dsrl_*.yaml`
  - `base_policy_path: ./dppo/log/gym-pretrain/...`
  - `normalization_path: ./dppo/log/gym/${env_name}/normalization.npz`
- `cfg/robomimic/dsrl_*.yaml`
  - `base_policy_path: ./dppo/log/robomimic-pretrain/...`
  - `normalization_path: ./dppo/log/robomimic/${env_name}/normalization.npz`

The top-level `README.md` also instructs downloading checkpoints into `./dppo/log`.

If your checkpoints are under `./checkpoints/public`, either:
- Copy/soft-link them into `./dppo/log`, **or**
- Use `infer_dsrl.py` and pass `+checkpoint_root=./checkpoints/public`, which remaps those paths automatically.

## What is required for inference

There are **two** different inference cases:

1) **Base diffusion policy only** (no RL fine-tuning)
   - Uses pre-trained diffusion checkpoints (e.g., `state_3000.pt`) + normalization stats.
   - This does **not** reproduce DSRL results in the paper (those require RL checkpoints).

2) **DSRL / SAC fine-tuned policy**
   - Requires an RL checkpoint (e.g., `ft_policy_XXXX_steps.zip` or `final.zip`) produced by running `train_dsrl.py`.
   - This is the only way to reproduce the DSRL experimental results.

## Quick Start (Gym)

Base diffusion policy (no RL checkpoint):
```bash
python infer_dsrl.py --config-path=cfg/gym --config-name=dsrl_hopper.yaml \
  +checkpoint_root=./checkpoints/public \
  +eval_envs=1 +eval_episodes=10 device=cpu
```

With an RL checkpoint:
```bash
python infer_dsrl.py --config-path=cfg/gym --config-name=dsrl_hopper.yaml \
  +checkpoint_root=./checkpoints/public \
  +agent_checkpoint=./logs/.../checkpoint/ft_policy_2000000_steps.zip
```

## Quick Start (Robomimic)

Base diffusion policy (no RL checkpoint):
```bash
python infer_dsrl.py --config-path=cfg/robomimic --config-name=dsrl_can.yaml \
  +checkpoint_root=./checkpoints/public \
  +eval_envs=1 +eval_episodes=10 device=cpu
```

With an RL checkpoint:
```bash
python infer_dsrl.py --config-path=cfg/robomimic --config-name=dsrl_can.yaml \
  +checkpoint_root=./checkpoints/public \
  +agent_checkpoint=./logs/.../checkpoint/ft_policy_2000000_steps.zip
```

## Important config fields to check

In the task config you use (`cfg/gym/dsrl_*.yaml` or `cfg/robomimic/dsrl_*.yaml`):

- `env_name` (task selection)
- `obs_dim`, `action_dim`, `cond_steps`, `act_steps`
- `model.use_ddim`, `model.ddim_steps`, `model.ft_denoising_steps`
- `base_policy_path`, `normalization_path`
- `algorithm` (`dsrl_na` or `dsrl_sac`)

## What the inference script prints

`infer_dsrl.py` prints:
- `avg_reward`
- `avg_length`
- `success_rate`

These are aggregated over finished episodes.

## Notes

- For `algorithm: dsrl_sac`, the environment is wrapped in `DiffusionPolicyEnvWrapper`, and the policy outputs noise actions.
- For `algorithm: dsrl_na`, the policy outputs actions that are diffused internally via `predict_diffused`.
- If you want results comparable to the paper, you must use the RL checkpoint trained for that task.
