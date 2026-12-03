"""
src/gesture_to_text.py

Loads your trained gesture_model.h5 and runs real-time MOTION prediction
on your webcam feed (both hands), overlaying the predicted word on the
video. Uses a rolling buffer of SEQUENCE_LENGTH frames, matching how the
model was trained. Hands-only — no Face Mesh — for speed.

Usage:
    python src/gesture_to_text.py --model data/gesture_model.h5 --labels data/label_map.pkl
"""

import argparse
import io
import os
import pickle
import threading
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
import serial
try:
    import msvcrt  # Windows only: lets keys work from the terminal window too
except ImportError:
    msvcrt = None
from gtts import gTTS
from pydub import AudioSegment
from pydub.effects import compress_dynamic_range, normalize
from PIL import Image, ImageDraw, ImageFont
from tensorflow.keras.models import load_model

# Bangla dependent vowel signs that visually render BEFORE their base
# consonant despite being encoded AFTER it in Unicode logical order
# (e.g. কে is stored as ক + ে, but ে must be drawn to the left of ক).
# A full shaping engine (HarfBuzz/Raqm) handles this automatically, but
# that needs FriBiDi installed separately on Windows and often isn't
# available. This does the same reordering by hand for plain Pillow.
PRE_BASE_VOWELS = {"\u09BF", "\u09C7", "\u09C8"}  # ি, ে, ৈ


def fix_bangla_vowel_order(text):
    chars = list(text)
    i = 1
    while i < len(chars):
        if chars[i] in PRE_BASE_VOWELS:
            chars[i - 1], chars[i] = chars[i], chars[i - 1]
            i += 1  # skip past the pair we just swapped
        i += 1
    return "".join(chars)

SEQUENCE_LENGTH = 45  # must match collect_sequences.py / train_model.py
CONFIDENCE_THRESHOLD = 0.8
PREDICT_EVERY_N_FRAMES = 5  # run the (expensive) model less often than every frame
MOTION_THRESHOLD = 0.015    # mean per-coordinate change below this = "not really moving"
IDLE_LABEL = "idle"         # if you train an explicit idle/background class, name it this
IDLE_RESET_THRESHOLD = 15   # ~0.5s with no real movement -> treat as "between signs"
DISPLAY_HOLD_FRAMES = 45    # keep a recognized word visible this long after its last confirmation,
                            # separate from the buffer/idle logic, so it doesn't flash and vanish
SENTENCE_STABLE_CYCLES = 3  # word must be the top confident guess this many prediction cycles
                            # in a row before it's actually committed to the sentence — filters
                            # out brief flashes/misclassifications during hand transitions

serial_lock = threading.Lock()  # protects the ESP32 connection from concurrent read/write
                                 # (main loop reads button state, background threads write audio)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


class ThreadedCapture:
    """
    Reads frames continuously in a background thread and always hands back
    the newest one. Prevents RTSP network jitter/decode delay from stalling
    the main loop, and stops backlog from building up over time.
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


def draw_bangla_text(frame, text, position, font, color_bgr):
    """
    Draws text at an exact (x, y) position — no auto-wrapping or centering.
    cv2.putText can't render Bangla at all, so this goes through Pillow,
    with our own vowel-sign reordering applied first (see
    fix_bangla_vowel_order above) since Pillow's basic layout draws
    glyphs in raw logical order otherwise.
    """
    fixed_text = fix_bangla_vowel_order(text)
    img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])  # BGR -> RGB
    draw.text(position, fixed_text, font=font, fill=color_rgb)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def normalize_hand(coords_flat):
    """Must match collect_sequences.py exactly — same wrist-relative, hand-size-scaled normalization."""
    if np.all(coords_flat == 0):
        return coords_flat
    pts = coords_flat.reshape(21, 3)
    wrist = pts[0].copy()
    pts = pts - wrist
    scale = np.linalg.norm(pts[9])
    scale = scale if scale > 1e-6 else 1e-6
    return (pts / scale).flatten()


def extract_landmarks(results):
    """Must match collect_sequences.py exactly: Left hand (63) + Right hand (63) = 126."""
    detected = {"Left": None, "Right": None}
    if results.multi_hand_landmarks and results.multi_handedness:
        for lm, handed in zip(results.multi_hand_landmarks, results.multi_handedness):
            label = handed.classification[0].label
            coords = np.array([[p.x, p.y, p.z] for p in lm.landmark]).flatten()
            detected[label] = normalize_hand(coords)
    return np.concatenate([
        detected["Left"] if detected["Left"] is not None else np.zeros(21 * 3),
        detected["Right"] if detected["Right"] is not None else np.zeros(21 * 3),
    ])


def open_capture(source, width=640, height=480):
    """
    source="0" (or any digit) -> local webcam, use the Windows DSHOW backend.
    Anything else (e.g. an rtsp:// URL) -> network stream via FFMPEG backend.
    """
    if source.isdigit():
        cap = cv2.VideoCapture(int(source), cv2.CAP_DSHOW)
        # Ask the camera driver to capture at this resolution directly,
        # instead of decoding full-res frames just to downscale them later.
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        return cap
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;udp|fflags;nobuffer|flags;low_delay"
    cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep only the latest frame, avoid growing lag
    return cap


speech_lock = threading.Lock()  # one sentence is spoken at a time, never overlapping


def play_on_laptop(sound):
    """
    Plays an AudioSegment through the laptop's own speakers and blocks until
    it finishes. On Windows this uses the built-in winsound module (no extra
    installs, no ffplay needed); elsewhere it falls back to pydub's player.
    """
    try:
        import winsound
        wav_buf = io.BytesIO()
        sound.export(wav_buf, format="wav")
        winsound.PlaySound(wav_buf.getvalue(), winsound.SND_MEMORY)
    except ImportError:
        from pydub.playback import play
        play(sound)


def notify_esp32(esp32, command):
    """Sends a one-byte status command (W / S / E) to the ESP32's buzzer. Safe to call with esp32=None."""
    if not esp32 or not esp32.is_open:
        return
    try:
        with serial_lock:
            esp32.write(command)
    except Exception as e:
        print(f"ESP32 notify failed: {e}")


def speak_sentence(text, esp32=None):
    """
    Converts Bangla text to speech (gTTS — needs internet) and plays it
    through the laptop speakers. If an ESP32 is connected, it also gets a
    short "sentence spoken" signal for its buzzer.
    Runs on a background thread: the network call and playback take a few
    seconds and must not freeze the video loop.
    """
    print(f"Speaking: '{text}'...")
    try:
        tts = gTTS(text=text, lang="bn", slow=False)
        mp3_fp = io.BytesIO()
        tts.write_to_fp(mp3_fp)
        mp3_fp.seek(0)
        sound = AudioSegment.from_file(mp3_fp, format="mp3")

        # gTTS audio is fairly quiet and uneven. Compressing the dynamic
        # range pulls the loud peaks down toward the quiet parts, and then
        # normalizing can raise the WHOLE clip up to just below full scale
        # without clipping — much louder overall than the raw file.
        sound = compress_dynamic_range(sound, threshold=-28.0, ratio=6.0, attack=5.0, release=60.0)
        sound = normalize(sound, headroom=0.3)

        with speech_lock:
            notify_esp32(esp32, b"S")
            play_on_laptop(sound)
        print("Done speaking.")
    except Exception as e:
        # Most likely cause: no internet (gTTS needs it) or FFmpeg not
        # installed (pydub needs it to decode the mp3 gTTS returns).
        print(f"Speech output failed: {e}")
        notify_esp32(esp32, b"E")


def main():
    parser = argparse.ArgumentParser(description="Real-time motion gesture-to-text translation.")
    parser.add_argument("--model", default="data/gesture_model.h5", help="Path to the trained model file")
    parser.add_argument("--labels", default="data/label_map.pkl", help="Path to the saved label map")
    parser.add_argument("--font", default="fonts/Kalpurush.ttf", help="Path to a Bangla-supporting .ttf font")
    parser.add_argument(
        "--source", default="0",
        help='Video source: webcam index (e.g. "0") or an RTSP URL '
             '(e.g. "rtsp://user:pass@192.168.1.50:554/cam/realmonitor?channel=1&subtype=1")'
    )
    parser.add_argument(
        "--width", type=int, default=640,
        help="Resize frames to this width before processing, for speed (0 = no resize)"
    )
    parser.add_argument(
        "--model-complexity", type=int, default=0, choices=[0, 1],
        help="MediaPipe hand-detection complexity: 0 = faster/lighter (default), 1 = more accurate/slower"
    )
    parser.add_argument("--esp32-port", default=None, help='Optional: serial port of the ESP32 buzzer/status module (e.g. "COM11"). Speech always plays on the laptop; omit this to run without the ESP32.')
    parser.add_argument("--esp32-baud", type=int, default=115200, help="Must match Serial.begin(...) in the Arduino sketch")
    args = parser.parse_args()

    model = load_model(args.model)
    with open(args.labels, "rb") as f:
        actions = pickle.load(f)  # list where index == model output index

    esp32 = None
    if args.esp32_port:
        try:
            esp32 = serial.Serial(args.esp32_port, args.esp32_baud, timeout=1)
            print(f"Connected to ESP32 on {args.esp32_port}")

        except Exception as e:
            print(f"Could not open ESP32 serial port ({e}) — continuing without the buzzer/status module.")

    try:
        font_large = ImageFont.truetype(args.font, 36)
        font_small = ImageFont.truetype(args.font, 22)
    except OSError:
        raise SystemExit(
            f"Couldn't load font at '{args.font}'. Download a Bangla-supporting .ttf "
            "(e.g. Kalpurush) or point --font at C:\\Windows\\Fonts\\Nirmala.ttf"
        )

    sequence_buffer = deque(maxlen=SEQUENCE_LENGTH)
    predicted_word = ""
    confidence = 0.0
    display_word, display_confidence, display_hold = "", 0.0, 0
    debug_word, debug_confidence = "", 0.0
    idle_frames = 0
    prev_landmarks = None

    sentence_words = []       # words confirmed so far in the current sentence
    last_added_word = None    # prevents one held sign from being appended repeatedly
    last_finished_sentence = ""  # kept on screen briefly after a sentence completes
    pending_word = None       # candidate word being watched for sustained recognition
    pending_stable_count = 0

    cap = ThreadedCapture(args.source, width=args.width or 640, height=int((args.width or 640) * 3 / 4))
    cap = cap.start()
    if cap is None:
        raise SystemExit(f"Could not open video source: {args.source}")
    print("Starting real-time recognition. Press 'q' or ESC to quit.")
    if msvcrt:
        while msvcrt.kbhit():
            msvcrt.getwch()

    frame_count = 0

    try:
        with mp_hands.Hands(
            max_num_hands=2,
            model_complexity=args.model_complexity,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        ) as hands:
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    continue  # background thread hasn't delivered a frame yet — don't stop, just wait

                if args.width > 0 and frame.shape[1] > args.width:
                    scale = args.width / frame.shape[1]
                    frame = cv2.resize(frame, (args.width, int(frame.shape[0] * scale)))

                frame_count += 1
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb)

                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                current_landmarks = extract_landmarks(results)
                hand_present = bool(results.multi_hand_landmarks)
                movement = np.mean(np.abs(current_landmarks - prev_landmarks)) if prev_landmarks is not None else 1.0
                prev_landmarks = current_landmarks

                if hand_present and movement >= MOTION_THRESHOLD:
                    idle_frames = 0  # actively moving -> reset the idle counter
                else:
                    # either no hand, or a hand that's just sitting still — both count as "not signing"
                    idle_frames += 1
                    if idle_frames == IDLE_RESET_THRESHOLD:
                        sequence_buffer.clear()
                        predicted_word = ""
                        confidence = 0.0
                        last_added_word = None  # short pause over -> next confirmed word can be added fresh
                        pending_word = None
                        pending_stable_count = 0

                sequence_buffer.append(current_landmarks)

                if len(sequence_buffer) == SEQUENCE_LENGTH and frame_count % PREDICT_EVERY_N_FRAMES == 0:
                    input_data = np.expand_dims(np.array(sequence_buffer), axis=0)  # (1, SEQUENCE_LENGTH, 126)
                    res = model.predict(input_data, verbose=0)[0]
                    best_idx = int(np.argmax(res))
                    debug_word, debug_confidence = actions[best_idx], res[best_idx]  # always shown, no threshold

                    if res[best_idx] > CONFIDENCE_THRESHOLD:
                        word = actions[best_idx]
                        if word == IDLE_LABEL:
                            predicted_word = ""  # explicit "nothing's happening" class -> show blank
                            confidence = 0.0
                        else:
                            predicted_word = word
                            confidence = res[best_idx]

                            # Require this word to be the top confident guess for
                            # several cycles in a row before trusting it at all —
                            # a single flash during a hand transition shouldn't
                            # show on screen OR be added to the sentence.
                            if word == pending_word:
                                pending_stable_count += 1
                            else:
                                pending_word = word
                                pending_stable_count = 1

                            if pending_stable_count >= SENTENCE_STABLE_CYCLES:
                                # Reset the display hold timer every time this word
                                # keeps being reconfirmed — it only starts counting
                                # down once recognition actually stops confirming it.
                                display_word, display_confidence, display_hold = word, res[best_idx], DISPLAY_HOLD_FRAMES

                                if word != last_added_word:
                                    sentence_words.append(word)
                                    notify_esp32(esp32, b"W")
                                    last_added_word = word

                if display_hold > 0:
                    display_hold -= 1
                    if display_hold == 0:
                        display_word = ""

                if display_word:
                    frame = draw_bangla_text(
                        frame,
                        f"{display_word} ({display_confidence:.0%})",
                        (10, 15),
                        font_large,
                        (0, 255, 0),
                    )

                if sentence_words:
                    frame = draw_bangla_text(
                        frame,
                        "Sentence: " + " ".join(sentence_words),
                        (10, 60),
                        font_small,
                        (255, 220, 100),
                    )
                elif last_finished_sentence:
                    frame = draw_bangla_text(
                        frame,
                        "Last: " + last_finished_sentence,
                        (10, 60),
                        font_small,
                        (150, 150, 150),
                    )

                if debug_word:
                    frame = draw_bangla_text(
                        frame,
                        f"top guess: {debug_word} ({debug_confidence:.0%})",
                        (10, frame.shape[0] - 70),
                        font_small,
                        (180, 180, 255),
                    )

                frame = draw_bangla_text(
                    frame, "Q/ESC quit   C clear   F finish sentence now", (10, frame.shape[0] - 40),
                    font_small, (0, 255, 255)
                )
                cv2.imshow("Gesture to Text", frame)

                key = cv2.waitKey(10) & 0xFF
                # Also accept keys typed in the terminal window, so it doesn't
                # matter which window currently has focus.
                if key == 255 and msvcrt and msvcrt.kbhit():
                    ch = msvcrt.getwch().lower()
                    key = {"q": ord("q"), "c": ord("c"), "f": ord("f"), "\x1b": 27}.get(ch, 255)

                if key in (ord("q"), 27):
                    print("[key] Q/ESC pressed — quitting.")
                    break
                elif key == ord("c"):
                    print("[key] C pressed — sentence cleared.")
                    sentence_words = []
                    last_added_word = None
                    last_finished_sentence = ""
                    display_word, display_hold = "", 0
                    pending_word, pending_stable_count = None, 0
                elif key == ord("f"):
                    if sentence_words:
                        last_finished_sentence = " ".join(sentence_words)
                        print(f"[key] F pressed — Sentence: {last_finished_sentence}")
                        threading.Thread(
                            target=speak_sentence, args=(last_finished_sentence, esp32), daemon=True
                        ).start()
                        sentence_words = []
                        last_added_word = None
                    else:
                        print("[key] F pressed, but the sentence is empty — no word has been confirmed yet.")
    finally:
        if esp32:
            esp32.close()
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        print("Webcam released.")


if __name__ == "__main__":
    main()
