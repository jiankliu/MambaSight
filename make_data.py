"""Build Natural Movie One examples for model.py from preprocessed Allen files.

Requires Python 3.10+, NumPy and Pillow >= 9.1.
Run: python make_data.py --root /path/to/Allen_dataset --out movie_one --limit 10
Omit --limit to export all complete windows. Use a new output directory.

Expected files under --root:
    signal/natural_movie_one/<session>/<frame>/<presentation>.npz
    image/natural_movie_one/<frame>.png
Each signal file contains arr_0 with 20 regional channels and at least 32 bins.
The script starts with these preprocessed files, not raw Neuropixels NWB data.

Load one exported example:
    import numpy as np
    import torch
    from model import Model
    with np.load("movie_one/000000.npz") as sample:
        spikes = torch.from_numpy(sample["spikes"]).unsqueeze(0)
        target = torch.from_numpy(sample["target"]).unsqueeze(0)
    prediction = Model()(spikes)

Multiple response windows may share a target frame. No split is imposed.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


MOVIE = "natural_movie_one"
N_FRAMES = 900
WINDOW = 8
N_SESSIONS = 5
CHANNELS = 20
BINS = 32
TARGET_OFFSET = 6  # Seventh frame, counting from one.


def candidates(root):
    """Match starts by frame and presentation, retaining the first five sessions."""
    signal = root / "signal" / MOVIE
    groups = defaultdict(list)
    for session in sorted(signal.iterdir()):
        if not session.is_dir():
            continue
        for path in session.glob("*/*.npz"):
            frame = path.parent.name
            if 0 <= int(frame) <= N_FRAMES - WINDOW:
                groups[frame, path.name].append(session.name)
    for (frame, filename), sessions in sorted(groups.items()):
        if len(sessions) >= N_SESSIONS:
            yield int(frame), int(Path(filename).stem), sessions[:N_SESSIONS]


def make_sample(root, start, presentation, sessions):
    """Return one time-major spike array and its contrast-stretched target."""
    if len(sessions) != N_SESSIONS or len(set(sessions)) != N_SESSIONS:
        raise ValueError("Expected five distinct recording sessions")
    recordings = []
    for session in sessions:
        chunks = []
        for offset in range(WINDOW):
            folder = root / "signal" / MOVIE / session / str(start + offset)
            path = folder / f"{presentation + offset}.npz"
            with np.load(path, allow_pickle=False) as archive:
                data = archive["arr_0"]
                if data.ndim != 2 or data.shape[0] != CHANNELS or data.shape[1] < BINS:
                    raise ValueError(f"Unexpected shape {data.shape} in {path}")
                chunks.append(data[:, :BINS].astype(np.float32))
        recordings.append(np.concatenate(chunks, axis=1))
    spikes = np.concatenate(recordings, axis=0).T.copy()
    if not np.isfinite(spikes).all():
        raise ValueError(f"Non-finite input at frame {start}, presentation {presentation}")

    frame_id = start + TARGET_OFFSET
    with Image.open(root / "image" / MOVIE / f"{frame_id}.png") as source:
        image = source.convert("L").resize((152, 76), Image.Resampling.BILINEAR)
    target = np.asarray(image, dtype=np.float32) / 255.0
    low, high = np.percentile(target, [1, 99])
    if high > low:
        target = np.clip((target - low) / (high - low), 0, 1)
    return dict(spikes=spikes, target=target[None].astype(np.float32), frame_id=frame_id,
                start=start, presentation=presentation, sessions=np.asarray(sessions))


def main():
    parser = argparse.ArgumentParser(description="Prepare Natural Movie One spike/image pairs.")
    parser.add_argument("--root", required=True, type=Path, help="Parent of signal/ and image/")
    parser.add_argument("--out", required=True, type=Path, help="New output directory")
    parser.add_argument("--limit", type=int, help="Maximum number of complete samples")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    for tree in ("signal", "image"):
        folder = args.root / tree / MOVIE
        if not folder.is_dir():
            parser.error(f"Missing directory: {folder}")
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")

    written = skipped = 0
    for start, presentation, sessions in candidates(args.root):
        try:
            sample = make_sample(args.root, start, presentation, sessions)
        except FileNotFoundError as error:
            # A missing chunk invalidates the whole pair. Never substitute a random window.
            if skipped == 0:
                print(f"First missing file: {error.filename}")
            skipped += 1
            continue
        if written == 0:
            args.out.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(args.out / f"{written:06d}.npz", **sample)
        written += 1
        if written == args.limit:
            break
    print(f"Saved {written} pairs. Skipped {skipped} incomplete windows.")
    if not written:
        parser.error("No complete windows. Check the file layout and presentation IDs.")


if __name__ == "__main__":
    main()
