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
- `base_policy_ckpt: logs/.../checkpoints/state_3500.ckpt`
- `base_policy_use_ema: True`

For image-hybrid observation:

- `env.obs_mode: hybrid_image`
- `policy_type: MultiInputPolicy`
- define camera/low-dim keys in `env.wrappers.robomimic_image`

For lowdim compatibility:

- keep `base_policy_backend: dppo`
- keep `env.obs_mode: lowdim`

## ALOHA Offline Eval (single episode)

Run from repo root:

```bash
cd /path/to/dsrl

python diffusion_policy/tools/infer_aloha_ckpt_compare.py \
  --ckpt logs/aloha-pretrain/table8_aloha_close_lowest_diffusion_transformer_hybrid/checkpoints/state_3500.ckpt \
  --episode_idx 0 \
  --device cuda:0 \
  --print_every 50 \
  --max_print_steps 20 \
  --save_csv results/aloha_offline_eval/ep_0_state3500.csv \
  --save_json results/aloha_offline_eval/ep_0_state3500.json
```

If `cuda:0` is not available, the script will fall back to CPU automatically.

If both `--save_csv` and `--save_json` are omitted, outputs are auto-saved to:

- `results/aloha_offline_eval/ep_<EP_IDX>_state3500.csv`
- `results/aloha_offline_eval/ep_<EP_IDX>_state3500.json`

## ALOHA RViz Replay (pose_control-compatible)

This path does **not** depend on `pose_control` hardware drivers. It reuses the same topic convention:

- `/master/joint_left|right`
- `/puppet/joint_left|right`

Run from repo root:

```bash
cd /path/to/dsrl
```

Prepare ROS environment (example for ROS1 Noetic + `aloha_sim_ws`):

```bash
source /opt/ros/noetic/setup.bash
cd aloha_sim_ws
catkin_make
cd ..
source aloha_sim_ws/devel/setup.bash
```

1) Start RViz + robot_state_publisher:

```bash
roslaunch cfg/aloha_real/aloha_rviz_replay.launch
```

2) Start joint bridge (`master` as main source, output `/joint_states`):

```bash
python diffusion_policy/tools/aloha_joint_topics_to_joint_states.py \
  --topics_yaml cfg/aloha_real/ros_topics.yaml \
  --joint_source master \
  --arm_pair flfr \
  --joint_layout pose_control_7d \
  --gripper_input auto \
  --joint_states_topic /joint_states \
  --publish_hz 30
```

3) Replay one dataset episode to real-style topics:

```bash
python diffusion_policy/tools/aloha_replay_hdf5_to_real_topics.py \
  --dataset_dir datasets/close_the_lowest_drawer \
  --episode_idx 0 \
  --topics_yaml cfg/aloha_real/ros_topics.yaml \
  --rate_hz 10 \
  --publish_master \
  --publish_puppet \
  --publish_images
```

Optional: publish link pose topics from TF (for logging/analysis):

```bash
python diffusion_policy/tools/aloha_link_pose_publisher.py \
  --base_frame base_link \
  --arm_prefix fl \
  --topic_ns / \
  --rate_hz 50
```
