"""Pack calibrated NYUDv2 RGB-D sequences into the chunks used for training."""

import argparse
import csv
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

def scene_names(frames_root: Path, split_csv: Path | None) -> list[str]:
    if split_csv is None:
        return sorted(p.name for p in frames_root.iterdir() if p.is_dir() and not p.name.startswith("."))

    # The CSV selects scenes in first-appearance order. A selected scene uses
    # all its calibrated frames, including frames absent from individual rows.
    names = {}
    with split_csv.open(newline="", encoding="utf-8-sig") as stream:
        for line, row in enumerate(csv.reader(stream), 1):
            if not row or not any(field.strip() for field in row):
                continue
            image = Path(row[0].strip().replace("\\", "/"))
            name = image.parent.name
            if len(row) < 2 or not name or name == ".." or image.suffix.lower() != ".jpg":
                raise ValueError(f"{split_csv}:{line}: expected scene/frame.jpg,scene/frame.png")
            names[name] = None
    return list(names)


def numbered_files(directory: Path, suffix: str) -> dict[int, Path]:
    files = {}
    for path in directory.glob(f"*{suffix}"):
        if path.stem.isdecimal() and path.is_file():
            frame = int(path.stem)
            if frame in files:
                raise ValueError(f"duplicate frame {frame} in {directory} ({suffix})")
            files[frame] = path
    if not files:
        raise ValueError(f"no numbered {suffix} files in {directory}")
    if min(files) != 1 or max(files) != len(files):
        raise ValueError(f"{suffix} frame IDs in {directory} must be consecutive from 1")
    return files


def read_camera(path: Path) -> tuple[np.ndarray, np.ndarray]:
    # Each local calibration file stores a single pickled dictionary.
    try:
        camera = np.load(path, allow_pickle=True).item()
        intrinsics = np.asarray(camera["intrinsic"], dtype=np.float32).reshape(4)
        pose = np.asarray(camera["T"], dtype=np.float32)
        size = np.asarray(camera["image_size"], dtype=np.float32).reshape(2)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error
    if pose.shape not in ((3, 4), (4, 4)):
        raise ValueError(f"{path}: expected a 3x4 or 4x4 world-to-camera matrix")
    row = np.concatenate((intrinsics, np.zeros(2, dtype=np.float32), pose[:3].ravel()))
    if not np.isfinite(row).all() or not np.all(intrinsics[:2] > 0):
        raise ValueError(f"{path}: invalid camera intrinsics or pose")
    if not np.isfinite(size).all() or not np.all(size > 0):
        raise ValueError(f"{path}: invalid camera image size")
    if np.linalg.det(pose[:3, :3]) == 0:
        raise ValueError(f"{path}: singular camera pose")
    return row, size


def encoded_image(path: Path) -> torch.Tensor:
    data = np.fromfile(path, dtype=np.uint8)
    if not data.size:
        raise ValueError(f"empty frame file: {path}")
    return torch.from_numpy(data)


def read_scene(name: str, frames_root: Path, cameras_root: Path) -> dict:
    rgb = numbered_files(frames_root / name, ".jpg")
    depth = numbered_files(frames_root / name, ".png")
    poses = numbered_files(cameras_root / name, ".npy")
    if rgb.keys() != depth.keys():
        raise ValueError("RGB and depth frame IDs differ")
    if len(poses) < 2 or not poses.keys() <= rgb.keys():
        raise ValueError("at least two calibrated frames with matching RGB and depth are required")

    ids = sorted(poses)
    cameras, sizes = zip(*(read_camera(poses[i]) for i in ids))
    return {
        "key": name,
        "url": "",
        "timestamps": torch.tensor(ids, dtype=torch.int64),
        "cameras": torch.from_numpy(np.stack(cameras)),
        "image_size": torch.from_numpy(np.stack(sizes)),
        "images": [encoded_image(rgb[i]) for i in ids],
        "depths": [encoded_image(depth[i]) for i in ids],
    }


def write_chunks(names, frames_root, cameras_root, destination, target_bytes):
    index = {}
    chunk = []
    chunk_bytes = 0
    chunk_count = 0

    def flush():
        nonlocal chunk_bytes, chunk_count
        filename = f"{chunk_count:06d}.torch"
        torch.save(chunk, destination / filename)
        index.update((scene["key"], filename) for scene in chunk)
        print(f"Saved {filename} ({len(chunk)} scenes, {chunk_bytes / 1e6:.1f} MB of frames)")
        chunk.clear()
        chunk_bytes = 0
        chunk_count += 1

    for name in names:
        try:
            scene = read_scene(name, frames_root, cameras_root)
        except (FileNotFoundError, ValueError) as error:
            print(f"Skipping {name}: {error}", file=sys.stderr)
            continue
        chunk.append(scene)
        chunk_bytes += sum(t.numel() for field in ("images", "depths") for t in scene[field])
        if chunk_bytes >= target_bytes:
            flush()
    if chunk:
        flush()
    if not index:
        raise ValueError("No complete scenes found. Check the frame and camera directories.")
    (destination / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    return len(index), chunk_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-root", type=Path, required=True, help="Parent of the RGB-D scene directories")
    parser.add_argument("--cameras-root", type=Path, required=True, help="Directory containing SCENE/FRAME.npy")
    parser.add_argument("--output-root", type=Path, required=True, help="Typically DATA_ROOT/nyudv2_torch_trunk")
    parser.add_argument("--csv", type=Path, help="Headerless RGB,depth CSV selecting scenes for this split")
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--chunk-mb", type=int, default=100, help="Target MB of encoded frames per chunk (default 100)")
    args = parser.parse_args()
    if args.chunk_mb < 1:
        parser.error("--chunk-mb must be positive")
    for root in (args.frames_root, args.cameras_root):
        if not root.is_dir():
            parser.error(f"Missing input directory: {root}")
    output = args.output_root / args.split
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error(f"Output split already exists and is not empty: {output}")
    try:
        names = scene_names(args.frames_root, args.csv)
        args.output_root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output_root) as temp:
            staging = Path(temp) / args.split
            staging.mkdir()
            count, chunks = write_chunks(
                names, args.frames_root, args.cameras_root, staging, args.chunk_mb * 1_000_000
            )
            staging.rename(output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Exported {count} scenes to {output} in {chunks} chunks. Skipped {len(names) - count} scenes.")


if __name__ == "__main__":
    main()
