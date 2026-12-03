"""
run.py

A single menu for the whole project — collect data, train, run live
recognition, or convert an external dataset — without typing a different
`python src\\...` command each time. Just run this file and pick a number.

Usage:
    python run.py
"""

import os
import subprocess
import sys

SRC = "src"


def ask(prompt, default):
    val = input(f"{prompt} [{default}]: ").strip()
    return val if val else default


def run_script(script_name, args):
    cmd = [sys.executable, os.path.join(SRC, script_name)] + args
    print(f"\n> {' '.join(cmd)}\n")
    subprocess.run(cmd)


def collect_data():
    source = ask("Camera source (0 = webcam, or an RTSP URL)", "0")
    run_script("collect_sequences.py", ["--source", source])


def train_model():
    epochs = ask("Training epochs", "200")
    run_script("train_model.py", ["--epochs", epochs])


def run_recognition():
    source = ask("Camera source (0 = webcam, or an RTSP URL)", "0")
    font = ask("Font path", "fonts/Kalpurush.ttf")
    run_script("gesture_to_text.py", ["--source", source, "--font", font])


def convert_dataset():
    root = ask("Path to the downloaded/unzipped dataset folder", "")
    if not root:
        print("No path given — cancelled.")
        return
    ext = ask("Video file extension", ".mp4")
    run_script("convert_video_dataset.py", ["--dataset-root", root, "--video-ext", ext])


MENU = {
    "1": ("Collect new gesture data", collect_data),
    "2": ("Train the model", train_model),
    "3": ("Run live gesture-to-text recognition", run_recognition),
    "4": ("Convert an external video dataset", convert_dataset),
    "5": ("Exit", None),
}


def main():
    while True:
        print("\n=== BdSL Translator ===")
        for key, (label, _) in MENU.items():
            print(f"  {key}. {label}")

        choice = input("Choose an option: ").strip()

        if choice == "5" or choice.lower() == "exit":
            print("Bye!")
            break
        elif choice in MENU:
            _, func = MENU[choice]
            func()
        else:
            print("Not a valid option — try again.")


if __name__ == "__main__":
    main()
