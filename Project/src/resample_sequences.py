"""
src/resample_sequences.py

Changes the frame count of your ALREADY-COLLECTED MP_Data sequences,
without re-recording anything. Picks evenly-spaced frames from what
you already captured to create a shorter (faster to fill, lower delay)
or longer (more complete motion) version of your dataset.

Writes to a new folder (default MP_Data_resampled) — your original
MP_Data is never touched, so you can freely compare different lengths.

Usage:
    python src/resample_sequences.py --target-length 30
    python src\\train_model.py --data MP_Data_resampled --model-out data/gesture_model_30.h5 --labels-out data/label_map_30.pkl
"""

import argparse
import os

import numpy as np


def resample(frames, target_length):
    indices = np.linspace(0, len(frames) - 1, target_length).astype(int)
    return [frames[i] for i in indices]


def main():
    parser = argparse.ArgumentParser(description="Resample MP_Data sequences to a different frame count.")
    parser.add_argument("--source", default="MP_Data")
    parser.add_argument("--dest", default="MP_Data_resampled")
    parser.add_argument("--source-length", type=int, default=45, help="Frame count your current MP_Data was recorded at")
    parser.add_argument("--target-length", type=int, required=True, help="New frame count to resample to")
    args = parser.parse_args()

    words = sorted(d for d in os.listdir(args.source) if os.path.isdir(os.path.join(args.source, d)))

    for word in words:
        word_src = os.path.join(args.source, word)
        word_dst = os.path.join(args.dest, word)
        os.makedirs(word_dst, exist_ok=True)
        seqs = sorted([d for d in os.listdir(word_src) if d.isdigit()], key=int)
        print(f'Resampling "{word}": {len(seqs)} sequences -> {args.target_length} frames each')

        for seq in seqs:
            seq_src = os.path.join(word_src, seq)
            frame_files = [f"{i}.npy" for i in range(args.source_length)]
            if not all(os.path.exists(os.path.join(seq_src, f)) for f in frame_files):
                continue
            frames = [np.load(os.path.join(seq_src, f)) for f in frame_files]

            seq_dst = os.path.join(word_dst, seq)
            os.makedirs(seq_dst, exist_ok=True)
            for i, frame in enumerate(resample(frames, args.target_length)):
                np.save(os.path.join(seq_dst, f"{i}.npy"), frame)

    print(f"\nDone -> '{args.dest}'.")
    print(f"Train on it with: python src\\train_model.py --data {args.dest}")
    print(f"Then set SEQUENCE_LENGTH = {args.target_length} in gesture_to_text.py before testing live.")


if __name__ == "__main__":
    main()
