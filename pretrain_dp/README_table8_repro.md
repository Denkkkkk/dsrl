# Table-8 Reproduction (Diffusion Policy + ALOHA 10 Episodes)

This document describes the strict setup implemented for:

- 4-camera image input
- Transformer-Hybrid diffusion policy
- exact `3500` optimizer updates
- external `initial_noise` injection support for later DSRL fine-tuning

## 1) Environment

Use the repo root:

```bash
cd /home/lidongquan/lidongquan-data/dsrl
```

Use the diffusion-policy training script:

```bash
bash pretrain_dp/run_pretrain_close_lowest_drawer_table8_img.sh
```

Optional overrides:

```bash
DEVICE=cuda:0 MAX_UPDATES=3500 MAX_EPISODES=10 USE_WANDB=false \
RUN_NAME=table8_close_lowest \
bash pretrain_dp/run_pretrain_close_lowest_drawer_table8_img.sh
```

## 2) What this runs

The script launches:

- `diffusion_policy/train.py`
- config: `train_diffusion_transformer_aloha_table8`
- task config: `task/aloha_close_lowest_image`

Dataset source defaults to:

- `${ROOT_DIR}/datasets/close_the_lowest_drawer`

Invalid HDF5 files are skipped automatically; episodes are selected in index order until 10 valid files are collected.

## 3) Expected artifacts

Under `RUN_DIR` (default: `logs/aloha-pretrain/<RUN_NAME>`):

- `checkpoints/state_3500.ckpt` (exact-step checkpoint)
- `checkpoints/latest.ckpt`
- `used_files.json` (actual selected episode files)
- `logs.json.txt`

## 4) Key Table-8-aligned hyperparameters

Configured in `diffusion_policy/diffusion_policy/config/train_diffusion_transformer_aloha_table8.yaml`:

- batch size: `256`
- lr: `3e-4`
- warmup: `0`
- max updates: `3500`
- action chunk (`n_action_steps`): `1`
- train denoising steps: `100`
- inference denoising steps: `8`
- Transformer: `n_layer=3`, `n_head=1`, `n_emb=1024`, `dim_feedforward=512`
- crop shape: `[216, 288]` for `240x320` input

## 5) DSRL integration

The trained `.ckpt` can be used directly as DSRL base policy:

- set `base_policy_backend=diffusion_policy`
- set `base_policy_ckpt=/path/to/state_3500.ckpt`
- set `base_policy_use_ema=True`

`initial_noise` injection is already wired through `base_policy(obs, initial_noise, ...)`.

## 6) Offline eval (single episode)

Use the fixed Python env (system `python` may miss `cv2`):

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

If both `--save_csv` and `--save_json` are omitted, the tool auto-saves to:

- `/home/lidongquan/lidongquan-data/dsrl/results/aloha_offline_eval/ep_<EP_IDX>_state3500.csv`
- `/home/lidongquan/lidongquan-data/dsrl/results/aloha_offline_eval/ep_<EP_IDX>_state3500.json`
