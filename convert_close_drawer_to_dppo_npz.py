#!/usr/bin/env python3
"""
Convert episode_*.hdf5 files into DPPO pretrain npz format.

Output npz keys:
  - states:      (N, obs_dim) float32
  - actions:     (N, act_dim) float32
  - rewards:     (N,) float32 (all zeros)
  - terminals:   (N,) bool (all False)
  - traj_lengths:(E,) int32

This script is designed for datasets like:
  action: (T, 14)
  observations/qpos: (T, 14)
  observations/qvel: (T, 14)
"""

import argparse
import os
import re
from typing import List, Optional, Sequence, Tuple

import h5py
import numpy as np


def _episode_index(path: str) -> int:
    name = os.path.basename(path)
    m = re.match(r"episode_(\d+)\.hdf5$", name)
    if m is None:
        return 10**12
    return int(m.group(1))


def _find_episode_files(input_dir: str) -> List[str]:
    files = []
    for name in os.listdir(input_dir):
        if re.match(r"episode_\d+\.hdf5$", name):
            files.append(os.path.join(input_dir, name))
    files.sort(key=_episode_index)
    return files


def _try_read_dataset(h5f: h5py.File, key: str) -> Optional[np.ndarray]:
    if key not in h5f:
        return None
    return h5f[key][()]


def _load_episode(
    path: str, action_key: str, state_keys: Sequence[str]
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    try:
        with h5py.File(path, "r") as f:
            action = _try_read_dataset(f, action_key)
            if action is None:
                return None

            state_parts = []
            for key in state_keys:
                value = _try_read_dataset(f, key)
                if value is None:
                    return None
                state_parts.append(value)

            states = np.concatenate(state_parts, axis=-1)
            actions = action

            if states.ndim != 2 or actions.ndim != 2:
                return None
            if states.shape[0] != actions.shape[0]:
                return None
            if states.shape[0] == 0:
                return None
            return states.astype(np.float32), actions.astype(np.float32)
    except Exception:
        return None


def _normalize_minmax(x: np.ndarray, xmin: np.ndarray, xmax: np.ndarray) -> np.ndarray:
    return (2.0 * (x - xmin) / (xmax - xmin + 1e-6) - 1.0).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        type=str,
        required=True,
        help="Directory containing episode_*.hdf5",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory to save npz files",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=10,
        help="Number of valid episodes to use",
    )
    parser.add_argument(
        "--action-key",
        type=str,
        default="action",
        help="Action dataset key in hdf5",
    )
    parser.add_argument(
        "--state-keys",
        type=str,
        default="observations/qpos,observations/qvel",
        help="Comma-separated state keys to concatenate",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Normalize states/actions to [-1, 1] and save normalization stats",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default="train_10ep.npz",
        help="Output train npz filename",
    )
    parser.add_argument(
        "--normalization-name",
        type=str,
        default="normalization_10ep.npz",
        help="Output normalization filename",
    )
    args = parser.parse_args()

    state_keys = [k.strip() for k in args.state_keys.split(",") if k.strip()]
    if len(state_keys) == 0:
        raise ValueError("No valid --state-keys provided.")

    episode_files = _find_episode_files(args.input_dir)
    if len(episode_files) == 0:
        raise ValueError(f"No episode_*.hdf5 found in {args.input_dir}")

    used_files: List[str] = []
    all_states: List[np.ndarray] = []
    all_actions: List[np.ndarray] = []
    traj_lengths: List[int] = []

    for path in episode_files:
        loaded = _load_episode(path, args.action_key, state_keys)
        if loaded is None:
            print(f"[SKIP] invalid/incomplete: {path}")
            continue
        states, actions = loaded
        used_files.append(path)
        all_states.append(states)
        all_actions.append(actions)
        traj_lengths.append(states.shape[0])
        print(
            f"[USE ] {path} | T={states.shape[0]} | obs_dim={states.shape[1]} | act_dim={actions.shape[1]}"
        )
        if len(used_files) >= args.max_episodes:
            break

    if len(used_files) < args.max_episodes:
        raise RuntimeError(
            f"Only found {len(used_files)} valid episodes, required {args.max_episodes}."
        )

    states = np.concatenate(all_states, axis=0).astype(np.float32)
    actions = np.concatenate(all_actions, axis=0).astype(np.float32)
    traj_lengths_np = np.array(traj_lengths, dtype=np.int32)
    rewards = np.zeros((states.shape[0],), dtype=np.float32)
    terminals = np.zeros((states.shape[0],), dtype=bool)

    os.makedirs(args.output_dir, exist_ok=True)

    if args.normalize:
        obs_min = states.min(axis=0)
        obs_max = states.max(axis=0)
        act_min = actions.min(axis=0)
        act_max = actions.max(axis=0)
        states = _normalize_minmax(states, obs_min, obs_max)
        actions = _normalize_minmax(actions, act_min, act_max)

        norm_path = os.path.join(args.output_dir, args.normalization_name)
        np.savez_compressed(
            norm_path,
            obs_min=obs_min.astype(np.float32),
            obs_max=obs_max.astype(np.float32),
            action_min=act_min.astype(np.float32),
            action_max=act_max.astype(np.float32),
            used_files=np.array(used_files, dtype=object),
            traj_lengths=traj_lengths_np,
        )
        print(f"[SAVE] normalization: {norm_path}")

    out_path = os.path.join(args.output_dir, args.output_name)
    np.savez_compressed(
        out_path,
        states=states,
        actions=actions,
        rewards=rewards,
        terminals=terminals,
        traj_lengths=traj_lengths_np,
    )
    print(f"[SAVE] train npz: {out_path}")
    print(
        f"[INFO] episodes={len(traj_lengths)} total_steps={states.shape[0]} obs_dim={states.shape[1]} action_dim={actions.shape[1]}"
    )


if __name__ == "__main__":
    main()
