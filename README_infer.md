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

## Diffusion Policy backend (new)

The project now supports loading base policy from `diffusion_policy` `.ckpt` directly.

Set in your config:

- `base_policy_backend: diffusion_policy`
- `base_policy_ckpt: /abs/path/to/state_3500.ckpt`
- `base_policy_use_ema: True`

For image-hybrid observation:

- `env.obs_mode: hybrid_image`
- `policy_type: MultiInputPolicy`
- define camera/low-dim keys in `env.wrappers.robomimic_image`

For lowdim compatibility:

- keep `base_policy_backend: dppo`
- keep `env.obs_mode: lowdim`

## ALOHA Offline Eval (single episode)

Use the fixed Python env:

```bash
/home/lidongquan/.conda/envs/dsrl/bin/python \
  /home/lidongquan/lidongquan-data/dsrl/diffusion_policy/tools/infer_aloha_ckpt_compare.py \
  --ckpt /home/lidongquan/lidongquan-data/dsrl/logs/aloha-pretrain/table8_aloha_close_lowest_diffusion_transformer_hybrid/checkpoints/state_3500.ckpt \
  --episode_idx 0 \
  --device cuda:0 \
  --print_every 50 \
  --max_print_steps 20 \
  --save_csv /home/lidongquan/lidongquan-data/dsrl/results/aloha_offline_eval/ep_0_state3500.csv \
  --save_json /home/lidongquan/lidongquan-data/dsrl/results/aloha_offline_eval/ep_0_state3500.json
```

If `cuda:0` is not available, the script will fall back to CPU automatically.

If both `--save_csv` and `--save_json` are omitted, outputs are auto-saved to:

- `/home/lidongquan/lidongquan-data/dsrl/results/aloha_offline_eval/ep_<EP_IDX>_state3500.csv`
- `/home/lidongquan/lidongquan-data/dsrl/results/aloha_offline_eval/ep_<EP_IDX>_state3500.json`
