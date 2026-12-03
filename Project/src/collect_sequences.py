# collect_sequences.py
import cv2
import mediapipe as mp
import numpy as np
import os
import argparse
import threading

DATA_PATH = "MP_Data"
SEQUENCE_LENGTH = 45  # frames per motion sample (~1.5 sec at 30fps)
os.makedirs(DATA_PATH, exist_ok=True)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


def open_capture(source, width=640, height=480):
    """
    source="0" (or any digit) -> local webcam, use the Windows DSHOW backend,
    and ask the driver to capture at this resolution directly.
    Anything else (e.g. an rtsp:// URL) -> network stream via FFMPEG backend,
    tuned for low latency.
    """
    if source.isdigit():
        cap = cv2.VideoCapture(int(source), cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        return cap
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;udp|fflags;nobuffer|flags;low_delay"
    cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep only the latest frame, avoid growing lag
    return cap


class ThreadedCapture:
    """
    Reads frames continuously in a background thread and always hands back
    the newest one. Prevents RTSP network jitter/decode delay (or slow
    webcam driver calls) from stalling the main loop.
    """

    def __init__(self, source, width=640, height=480):
        self.cap = open_capture(source, width, height)
        self.ret = False
        self.frame = None
        self.lock = threading.Lock()
        self.stopped = False
        self.thread = threading.Thread(target=self._update, daemon=True)

    def start(self):
        if not self.cap.isOpened():
            return None
        self.thread.start()
        return self

    def _update(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            with self.lock:
                self.ret, self.frame = ret, frame

    def read(self):
        with self.lock:
            if self.frame is None:
                return False, None
            return self.ret, self.frame.copy()

    def isOpened(self):
        return self.cap.isOpened()

    def release(self):
        self.stopped = True
        self.thread.join(timeout=1)
        self.cap.release()


def normalize_hand(coords_flat):
    """
    Rescales one hand's 63 raw values (21 landmarks x xyz) to be relative to
    the wrist and scaled by hand size, instead of raw frame-relative
    coordinates. Makes the same hand shape/motion produce the same numbers
    regardless of where in frame the hand is or how close to the camera.
    """
    if np.all(coords_flat == 0):
        return coords_flat  # hand not detected this frame — leave as zeros
    pts = coords_flat.reshape(21, 3)
    wrist = pts[0].copy()
    pts = pts - wrist  # position relative to the wrist
    scale = np.linalg.norm(pts[9])  # wrist -> middle-finger-MCP distance, a stable hand-size reference
    scale = scale if scale > 1e-6 else 1e-6
    return (pts / scale).flatten()


def extract_landmarks(results):
    """Always returns 126 values: Left hand (63) + Right hand (63), zero-filled if a hand is missing."""
    detected = {"Left": None, "Right": None}
    if results.multi_hand_landmarks and results.multi_handedness:
        for lm, handed in zip(results.multi_hand_landmarks, results.multi_handedness):
            label = handed.classification[0].label  # "Left" or "Right"
            coords = np.array([[p.x, p.y, p.z] for p in lm.landmark]).flatten()
            detected[label] = normalize_hand(coords)
    return np.concatenate([
        detected["Left"] if detected["Left"] is not None else np.zeros(21 * 3),
        detected["Right"] if detected["Right"] is not None else np.zeros(21 * 3),
    ])


def get_next_seq_number(word_path):
    if not os.path.exists(word_path):
        return 0
    existing = [int(d) for d in os.listdir(word_path) if d.isdigit()]
    return max(existing) + 1 if existing else 0


def collect_word(cap, word, num_sequences):
    word_path = os.path.join(DATA_PATH, word)
    os.makedirs(word_path, exist_ok=True)
    start_seq = get_next_seq_number(word_path)  # continues numbering if you add more later

    for seq in range(start_seq, start_seq + num_sequences):
        seq_path = os.path.join(word_path, str(seq))
        os.makedirs(seq_path, exist_ok=True)

        # --- "get ready" pause so you control exactly when recording starts ---
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                continue  # background thread hasn't delivered a frame yet
            frame = cv2.flip(frame, 1)
            cv2.putText(frame, f'Word: "{word}"  |  Sample {seq - start_seq + 1}/{num_sequences}',
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, "SPACE = start recording   |   Q / ESC = stop everything",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.imshow("Collecting", frame)
            key = cv2.waitKey(10) & 0xFF
            if key == 32:      # SPACE
                break
            if key in (ord('q'), 27):   # Q or ESC
                return True    # signal: quit everything

        # --- record the motion clip ---
        frame_num = 0
        while frame_num < SEQUENCE_LENGTH:
            ret, frame = cap.read()
            if not ret or frame is None:
                continue  # retry the same frame_num rather than leave a gap
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                for hl in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)

            cv2.putText(frame, f'RECORDING "{word}"  frame {frame_num+1}/{SEQUENCE_LENGTH}',
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow("Collecting", frame)

            keypoints = extract_landmarks(results)
            np.save(os.path.join(seq_path, f"{frame_num}.npy"), keypoints)

            key = cv2.waitKey(10) & 0xFF
            if key in (ord('q'), 27):
                return True
            frame_num += 1

    return False  # finished normally, no quit requested


def main():
    parser = argparse.ArgumentParser(description="Collect motion sequences for gesture training.")
    parser.add_argument(
        "--source", default="0",
        help='Video source: webcam index (e.g. "0") or an RTSP URL '
             '(e.g. "rtsp://user:pass@192.168.1.50:554/cam/realmonitor?channel=1&subtype=1")'
    )
    parser.add_argument(
        "--width", type=int, default=640,
        help="Capture/process at this width, for speed (default 640)"
    )
    parser.add_argument(
        "--model-complexity", type=int, default=0, choices=[0, 1],
        help="MediaPipe hand-detection complexity: 0 = faster/lighter (default), 1 = more accurate/slower"
    )
    args = parser.parse_args()

    global hands
    hands = mp_hands.Hands(
        max_num_hands=2,
        model_complexity=args.model_complexity,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    height = int(args.width * 3 / 4)
    cap = ThreadedCapture(args.source, width=args.width, height=height)
    cap = cap.start()
    if cap is None:
        raise SystemExit(f"Could not open video source: {args.source}")

    try:
        while True:
            word = input('\nEnter the Bangla word to record (or "exit" to finish): ').strip()
            if word.lower() == "exit" or word == "":
                break
            try:
                num_sequences = int(input(f'How many samples for "{word}"? [default 40]: ') or 40)
            except ValueError:
                num_sequences = 40

            quit_requested = collect_word(cap, word, num_sequences)
            if quit_requested:
                print("Stopped early (Q/ESC pressed).")
                break
            print(f'Finished collecting "{word}".')
    finally:
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        print("Webcam released.")


if __name__ == "__main__":
    main()
