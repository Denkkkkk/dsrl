import argparse
import math
import os
import sys
import time
from typing import Optional, Sequence

import numpy as np


def _try_import_h5py():
    try:
        import h5py  # noqa: F401
        return h5py
    except Exception as exc:
        print("Missing dependency: h5py")
        print("Install with one of:")
        print("  pip install h5py")
        print("  conda install -c conda-forge h5py")
        raise exc


def _iter_datasets(h5obj, prefix=""):
    for key in h5obj.keys():
        obj = h5obj[key]
        path = f"{prefix}/{key}" if prefix else key
        if hasattr(obj, "keys"):
            for sub in _iter_datasets(obj, path):
                yield sub
        else:
            yield path, obj


def _auto_image_keys(h5obj):
    keys = []
    for path, dset in _iter_datasets(h5obj):
        if dset.ndim in (4, 5) and any(tok in path.lower() for tok in ["rgb", "image", "images", "camera"]):
            keys.append(path)
    return keys


def _load_dataset(h5obj, path):
    parts = path.split("/")
    node = h5obj
    for part in parts:
        node = node[part]
    return node


def _normalize_frame(frame: np.ndarray) -> np.ndarray:
    if frame.dtype != np.uint8:
        fmin = float(frame.min())
        fmax = float(frame.max())
        if fmax <= 1.0 and fmin >= 0.0:
            frame = (frame * 255.0).clip(0, 255)
        else:
            frame = np.clip(frame, 0, 255)
        frame = frame.astype(np.uint8)
    if frame.ndim == 3 and frame.shape[0] in (1, 3, 4):
        frame = np.transpose(frame, (1, 2, 0))
    return frame


def _select_camera(frames: np.ndarray, cam_index: int) -> np.ndarray:
    if frames.ndim == 5:
        # (T, N, H, W, C) or (T, N, C, H, W)
        return frames[:, cam_index]
    return frames


def _make_grid(frames: Sequence[np.ndarray], cols: int = 0, pad: int = 0, pad_value: int = 0) -> np.ndarray:
    if not frames:
        raise ValueError("No frames to stitch.")
    if cols <= 0:
        cols = int(math.ceil(math.sqrt(len(frames))))
    rows = int(math.ceil(len(frames) / cols))
    h, w = frames[0].shape[:2]
    c = frames[0].shape[2] if frames[0].ndim == 3 else 1
    grid_h = rows * h + pad * (rows - 1)
    grid_w = cols * w + pad * (cols - 1)
    grid = np.full((grid_h, grid_w, c), pad_value, dtype=frames[0].dtype)
    for idx, frame in enumerate(frames):
        r = idx // cols
        c_idx = idx % cols
        y = r * (h + pad)
        x = c_idx * (w + pad)
        grid[y : y + h, x : x + w] = frame
    return grid


def main():
    parser = argparse.ArgumentParser(description="Play trajectories from an HDF5 dataset (online + offline).")
    parser.add_argument("--dataset", required=True, help="Path to .hdf5 file")
    parser.add_argument("--group", default=None, help="Optional group path inside HDF5")
    parser.add_argument("--image-key", default=None, help="Dataset path for image frames (comma-separated or 'all')")
    parser.add_argument("--camera-index", type=int, default=0, help="Camera index if multiple cameras stored")
    parser.add_argument("--start", type=int, default=0, help="Start frame index")
    parser.add_argument("--max-frames", type=int, default=0, help="Max number of frames (0 = all)")
    parser.add_argument("--stride", type=int, default=1, help="Frame stride")
    parser.add_argument("--fps", type=float, default=30.0, help="Playback FPS (best effort)")
    parser.add_argument("--live", action="store_true", help="Show live playback window")
    parser.add_argument("--no-save", action="store_true", help="Do not save mp4")
    parser.add_argument("--output", default="./hdf5_traj.mp4", help="Output video path")
    parser.add_argument("--all-cams", action="store_true", help="Play all camera streams and stitch them")
    parser.add_argument("--grid-cols", type=int, default=0, help="Grid columns for stitched view (0=auto)")
    parser.add_argument("--pad", type=int, default=0, help="Padding between stitched frames")
    parser.add_argument("--pad-value", type=int, default=0, help="Padding color value (0-255)")
    args = parser.parse_args()

    h5py = _try_import_h5py()

    dataset_path = os.path.abspath(os.path.expanduser(args.dataset))
    output_path = os.path.abspath(os.path.expanduser(args.output))

    with h5py.File(dataset_path, "r") as f:
        root = f[args.group] if args.group else f

        # Print dataset format
        print("Dataset format:")
        for path, dset in _iter_datasets(root):
            print(f"  {path}: shape={dset.shape}, dtype={dset.dtype}")

        candidates = _auto_image_keys(root)
        image_keys = []
        if args.image_key:
            if args.image_key.strip().lower() == "all":
                image_keys = candidates
            else:
                image_keys = [k.strip() for k in args.image_key.split(",") if k.strip()]
        elif args.all_cams:
            image_keys = candidates

        if not image_keys:
            if len(candidates) == 1:
                image_keys = [candidates[0]]
                print(f"Auto-selected image key: {image_keys[0]}")
            elif len(candidates) > 1:
                print("Multiple image keys found, please specify --image-key or --all-cams:")
                for c in candidates:
                    print(f"  - {c}")
                return
            else:
                print("No image-like dataset found. Please specify --image-key.")
                return

        # Load dataset handles
        frames_list = []
        for key in image_keys:
            dset = _load_dataset(root, key)
            dset = _select_camera(dset, args.camera_index)
            frames_list.append(dset)

        multi_cam = len(frames_list) > 1
        if multi_cam:
            print(f"Using {len(frames_list)} cameras for stitched playback.")
        else:
            frames = frames_list[0]

        start = max(args.start, 0)
        total_frames = min(d.shape[0] for d in frames_list)
        end = total_frames if args.max_frames <= 0 else min(total_frames, start + args.max_frames)
        idx = list(range(start, end, max(1, args.stride)))

        # Setup video writer if needed
        save_video = not args.no_save
        writer = None
        if save_video:
            try:
                import imageio
                os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
                writer = imageio.get_writer(output_path, fps=int(max(1, args.fps)))
            except Exception:
                writer = None
                print("Failed to initialize imageio writer; skipping save.")

        # Live viewer setup
        live = args.live
        use_cv2 = False
        if live:
            try:
                import cv2  # noqa: F401
                use_cv2 = True
            except Exception:
                use_cv2 = False
                import matplotlib.pyplot as plt
                plt.ion()

        for i in idx:
            if multi_cam:
                frames_now = []
                for dset in frames_list:
                    frame = _normalize_frame(dset[i])
                    frames_now.append(frame)
                frame = _make_grid(frames_now, cols=args.grid_cols, pad=args.pad, pad_value=args.pad_value)
            else:
                frame = _normalize_frame(frames[i])

            if writer is not None:
                writer.append_data(frame)
            if live:
                if use_cv2:
                    import cv2
                    cv2.imshow("hdf5 playback", frame[..., ::-1])
                    cv2.waitKey(max(1, int(1000 / max(args.fps, 1e-3))))
                else:
                    import matplotlib.pyplot as plt
                    plt.imshow(frame)
                    plt.pause(1.0 / max(args.fps, 1e-3))
                    plt.clf()
                time.sleep(1.0 / max(args.fps, 1e-3))

        if writer is not None:
            writer.close()
            print(f"Saved video: {output_path}")


if __name__ == "__main__":
    main()
