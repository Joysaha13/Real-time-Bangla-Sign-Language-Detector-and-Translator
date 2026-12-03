"""
src/train_model.py

Trains an LSTM motion classifier on the sequence data collected by
collect_sequences.py (folders of .npy landmark files under MP_Data/).

Unlike a single-frame RandomForest, this model reads a whole 30-frame
sequence per sample, so it can actually learn motion, not just a pose.

Words are discovered automatically from the folder names in MP_Data/ —
you don't need to hardcode a word list. Run this again any time after
collecting more words or more samples; it will retrain on everything
currently in MP_Data/.

Usage:
    python src/train_model.py --data MP_Data --model-out data/gesture_model.h5
"""

import argparse
import os
import pickle

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# SEQUENCE_LENGTH is no longer hardcoded — pass it with --sequence-length to
# match whatever length the data in --data was actually recorded/resampled at.
# NUM_FEATURES is also not hardcoded — it's read from the actual saved data below.


def load_dataset(data_path, sequence_length):
    actions = sorted([
        d for d in os.listdir(data_path)
        if os.path.isdir(os.path.join(data_path, d))
    ])
    if len(actions) < 2:
        raise SystemExit(
            f"Found only {len(actions)} word(s) in '{data_path}': {actions}\n"
            "You need at least 2 different words collected before training a classifier. "
            "Run collect_sequences.py again to add more words."
        )

    label_map = {action: idx for idx, action in enumerate(actions)}
    sequences, labels = [], []

    for action in actions:
        action_path = os.path.join(data_path, action)
        seq_dirs = sorted(
            [d for d in os.listdir(action_path) if d.isdigit()],
            key=int,
        )
        for seq in seq_dirs:
            seq_path = os.path.join(action_path, seq)
            frame_files = [f"{i}.npy" for i in range(sequence_length)]
            if not all(os.path.exists(os.path.join(seq_path, f)) for f in frame_files):
                print(f"  Skipping incomplete sequence: {seq_path}")
                continue
            window = [np.load(os.path.join(seq_path, f)) for f in frame_files]
            sequences.append(window)
            labels.append(label_map[action])

        print(f'  "{action}": {len(seq_dirs)} sequences found')

    if not sequences:
        raise SystemExit(
            f"No complete sequences found in '{data_path}' with sequence_length={sequence_length}.\n"
            "This usually means --sequence-length doesn't match how this data was actually recorded/resampled — "
            "double check the frame count and try again."
        )

    X = np.array(sequences)                       # (num_samples, sequence_length, num_features)
    y = to_categorical(labels, num_classes=len(actions)).astype(int)
    return X, y, actions, label_map


def build_model(num_classes, num_features, sequence_length):
    model = Sequential([
        LSTM(64, return_sequences=True, activation="relu", input_shape=(sequence_length, num_features)),
        LSTM(128, return_sequences=True, activation="relu"),
        Dropout(0.3),
        LSTM(64, return_sequences=False, activation="relu"),
        Dense(64, activation="relu"),
        Dense(32, activation="relu"),
        Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["categorical_accuracy"])
    return model


def main():
    parser = argparse.ArgumentParser(description="Train a motion-based gesture classifier.")
    parser.add_argument("--data", default="MP_Data", help="Path to the MP_Data folder from collect_sequences.py")
    parser.add_argument("--model-out", default="data/gesture_model.h5", help="Where to save the trained model")
    parser.add_argument("--labels-out", default="data/label_map.pkl", help="Where to save the word<->index mapping")
    parser.add_argument("--test-size", type=float, default=0.15, help="Fraction of data held out for testing")
    parser.add_argument("--epochs", type=int, default=200, help="Training epochs")
    parser.add_argument(
        "--sequence-length", type=int, default=45,
        help="Frames per sample in --data — must match how it was recorded (collect_sequences.py) "
             "or resampled (resample_sequences.py --target-length)"
    )
    args = parser.parse_args()

    print(f"Scanning '{args.data}' for collected words (expecting {args.sequence_length} frames per sequence)...")
    X, y, actions, label_map = load_dataset(args.data, args.sequence_length)
    num_features = X.shape[2]
    print(f"\nLoaded {len(X)} total sequences across {len(actions)} words: {actions}")
    print(f"Feature vector size: {num_features} per frame")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42
    )

    model = build_model(num_classes=len(actions), num_features=num_features, sequence_length=args.sequence_length)
    model.fit(X_train, y_train, epochs=args.epochs, validation_data=(X_test, y_test))

    y_pred = np.argmax(model.predict(X_test), axis=1)
    y_true = np.argmax(y_test, axis=1)
    accuracy = accuracy_score(y_true, y_pred)

    print(f"\nTest accuracy: {accuracy:.2%}\n")
    print("Classification report:")
    print(classification_report(y_true, y_pred, target_names=actions))

    os.makedirs(os.path.dirname(args.model_out) or ".", exist_ok=True)
    model.save(args.model_out)
    with open(args.labels_out, "wb") as f:
        pickle.dump(actions, f)  # index -> word, in the same order used for training

    print(f"Saved trained model to {args.model_out}")
    print(f"Saved label map to {args.labels_out}")


if __name__ == "__main__":
    main()
