# Table-8 Reproduction (Diffusion Policy + ALOHA 10 Episodes)

This document describes the strict setup implemented for:

- 4-camera image input
- Transformer-Hybrid diffusion policy
- exact `3500` optimizer updates
- external `initial_noise` injection support for later DSRL fine-tuning

## 1) Environment

Use the repo root:

```bash
cd /path/to/dsrl
```

Use the diffusion-policy training script:

```bash
bash pretrain_dp/run_pretrain_close_lowest_drawer_table8_imgqpos_abs.sh
```

Image+qpos relative-action target variant:

```bash
bash pretrain_dp/run_pretrain_close_lowest_drawer_table8_imgqpos_rel.sh
```

Camera ablations on the same relative-action target:

```bash
bash pretrain_dp/run_pretrain_close_lowest_drawer_table8_camhigh_qpos_rel.sh
bash pretrain_dp/run_pretrain_close_lowest_drawer_table8_camhighlow_qpos_rel.sh
```

Optional overrides:

```bash
DEVICE=cuda:0 MAX_UPDATES=3500 MAX_EPISODES=10 USE_WANDB=false \
RUN_NAME=table8_close_lowest_imgqpos_abs \
bash pretrain_dp/run_pretrain_close_lowest_drawer_table8_imgqpos_abs.sh
```

For image+qpos relative-action target:

```bash
DEVICE=cuda:0 MAX_UPDATES=3500 MAX_EPISODES=10 USE_WANDB=false \
RUN_NAME=table8_close_lowest_imgqpos_rel \
bash pretrain_dp/run_pretrain_close_lowest_drawer_table8_imgqpos_rel.sh
```

If the requested `RUN_NAME` / `RUN_DIR` already exists, the launcher now auto-creates
a fresh directory by appending `_<timestamp>` to avoid overwriting existing
`latest.ckpt`, `state_3500.ckpt`, and log files. Set
`ALLOW_RUN_DIR_REUSE=true` only if you intentionally want to reuse the old
directory.

## 2) What this runs

The `imgqpos_abs` script launches:

- `diffusion_policy/train.py`
- config: `train_diffusion_transformer_aloha_table8`
- task config: `task/aloha_close_lowest_image`
- scheduler: `DDIMScheduler`

The `imgqpos_rel` script launches:

- `diffusion_policy/train.py`
- config: `train_diffusion_transformer_aloha_table8_imgqpos_rel`
- task config: `task/aloha_close_lowest_image_qpos_rel`
- scheduler: `DDIMScheduler`

The camera-ablation scripts also launch:

- `diffusion_policy/train.py`
- config: `train_diffusion_transformer_aloha_table8_imgqpos_rel`
- task config: `task/aloha_close_lowest_cam_high_qpos_rel`
- task config: `task/aloha_close_lowest_cam_high_low_qpos_rel`
- scheduler: `DDIMScheduler`

Dataset source defaults to:

- `${ROOT_DIR}/datasets/close_the_lowest_drawer`

Invalid HDF5 files are skipped automatically; episodes are selected in index order until 10 valid files are collected.

## 3) Expected artifacts

Under `RUN_DIR` (default: `logs/aloha-pretrain/<RUN_NAME>`):

- `checkpoints/state_3500.ckpt` (exact-step checkpoint)
- `checkpoints/latest.ckpt`
- `used_files.json` (actual selected episode files)
- `logs.json.txt`
- `.hydra/{config,hydra,overrides}.yaml`
- `wandb/` when `USE_WANDB=true`

If the base `RUN_DIR` already exists, the actual output path becomes
`<RUN_DIR>_<timestamp>` and is printed by the launcher before training starts.
Use that printed path for downstream `base_policy_ckpt`.

## 4) Key Table-8-aligned hyperparameters

Configured in `diffusion_policy/diffusion_policy/config/train_diffusion_transformer_aloha_table8.yaml`:

- batch size: `256`
- lr: `3e-4`
- warmup: `0`
- max updates: `3500`
- action chunk (`n_action_steps`): `1`
- train denoising steps: `100`
- inference denoising steps: `8`
- sampler: `DDIM`
- Transformer: `n_layer=3`, `n_head=1`, `n_emb=1024`, `dim_feedforward=512`
- crop shape: `[216, 288]` for `240x320` input

Image+qpos relative-action counterpart:

- `diffusion_policy/diffusion_policy/config/train_diffusion_transformer_aloha_table8_imgqpos_rel.yaml`
- task keeps 4 RGB cameras plus `qpos` in `shape_meta.obs`
- dataset target is transformed from absolute command to `action - qpos`
- rollout / real inference converts predicted delta back to absolute joint command before publishing

## 5) DSRL integration

The trained `.ckpt` can be used directly as DSRL base policy:

- set `base_policy_backend=diffusion_policy`
- set `base_policy_ckpt=/path/to/state_3500.ckpt`
- set `base_policy_use_ema=True`

`initial_noise` injection is already wired through `base_policy(obs, initial_noise, ...)`.

## 6) Offline eval (single episode)

Use your project Python env:

```bash
python diffusion_policy/tools/infer_aloha_ckpt_compare.py \
  --ckpt logs/aloha-pretrain/table8_aloha_close_lowest_diffusion_transformer_hybrid_imgqpos_abs_ddim/checkpoints/state_3500.ckpt \
  --episode_idx 0 \
  --device cuda:0 \
  --print_every 50 \
  --max_print_steps 20 \
  --save_csv results/aloha_offline_eval/ep_0_state3500.csv \
  --save_json results/aloha_offline_eval/ep_0_state3500.json
```

If both `--save_csv` and `--save_json` are omitted, the tool auto-saves to:

- `results/aloha_offline_eval/ep_<EP_IDX>_state3500.csv`
- `results/aloha_offline_eval/ep_<EP_IDX>_state3500.json`

## 7) Paper Notes (C.4)

For the statement "pi_dp input is image-only", the paper does not contain that exact sentence.
Closest evidence:

- PDF page 22, C.4.1 lines 53-54: single-task pi_dp is a CNN-based diffusion policy.
- PDF page 23, Table 8 lines 13 and 26: image encoder is ResNet-18 for pi_dp.
- PDF page 22, C.4.2 lines 74-75: multi-task pi_dp uses image-goal conditioning.

Related but different statement:

- PDF page 23 lines 71-73: DSRL/RLPD input features are proprioceptive state plus image features from pi_dp's pretrained ResNet encoder.
