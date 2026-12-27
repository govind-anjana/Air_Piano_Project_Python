"""
╔══════════════════════════════════════════════════════════════╗
║              AIR PIANO PRO — Full Upgraded Script            ║
║  Features: Smoothing · Debounce · Polyphony · Particles      ║
║            Velocity · Gestures · HUD · Cross-platform audio  ║
╚══════════════════════════════════════════════════════════════╝

Requirements:
    pip install opencv-python mediapipe pygame numpy

Sound files expected in ./sounds/ folder:
    piano-c_C_major.wav, piano-d_D_major.wav, ... piano-b_B_major.wav

Controls:
    Q           → Quit
    R           → Toggle ripple effects
    P           → Toggle particles
    H           → Toggle HUD
    ↑ / ↓       → Shift octave (or use fist gesture)
    SPACE       → Toggle sustain mode (or open-palm gesture)
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import os
import sys
import time
from collections import deque
from threading import Thread

# ─────────────────────────────────────────────
#  Optional pygame import (graceful fallback)
# ─────────────────────────────────────────────
try:
    import pygame
    pygame.mixer.pre_init(44100, -16, 2, 512)
    pygame.mixer.init()
    pygame.mixer.set_num_channels(32)
    AUDIO_BACKEND = "pygame"
except ImportError:
    AUDIO_BACKEND = "afplay"   # macOS fallback
    import subprocess

# ══════════════════════════════════════════════
#  CONFIG  (edit freely)
# ══════════════════════════════════════════════
MODEL_PATH       = "hand_landmarker.task"
SOUND_DIR        = "sounds"

NOTES            = ["C", "D", "E", "F", "G", "A", "B"]
NOTE_COLORS_BASE = [          # per-key accent color (B G R)
    (255, 80,  80),           # C  — blue
    (255, 160, 50),           # D  — cyan
    (200, 255, 80),           # E  — green
    (80,  255, 200),          # F  — teal
    (80,  180, 255),          # G  — orange
    (200, 80,  255),          # A  — violet
    (100, 100, 255),          # B  — red
]

KEY_ZONE_HEIGHT  = 220        # px from top of frame
NUM_HANDS        = 2
SMOOTH_WINDOW    = 6          # EMA window (frames)
DEBOUNCE_FRAMES  = 3          # frames before note triggers
MIN_VELOCITY     = 0.25       # quietest note (0–1)
MAX_VELOCITY     = 1.0        # loudest note (0–1)
VELOCITY_SCALE   = 50.0       # pixel-speed → velocity divisor

SHOW_RIPPLE      = True
SHOW_PARTICLES   = True
SHOW_HUD         = True

FINGERTIP_IDS    = [4, 8, 12, 16, 20]   # thumb → pinky
KNUCKLE_IDS      = [3, 6, 10, 14, 18]


# ══════════════════════════════════════════════
#  AUDIO SYSTEM
# ══════════════════════════════════════════════
class AudioEngine:
    def __init__(self, sound_dir: str, notes: list):
        self.backend = AUDIO_BACKEND
        self.sounds  = {}

        for note in notes:
            fname = f"piano-{note.lower()}_{note}_major.wav"
            path  = os.path.join(sound_dir, fname)
            if not os.path.exists(path):
                print(f"[WARN] Missing sound file: {path}")
                continue
            if self.backend == "pygame":
                try:
                    self.sounds[note] = pygame.mixer.Sound(path)
                except Exception as e:
                    print(f"[WARN] Could not load {path}: {e}")
            else:
                self.sounds[note] = path   # store path for afplay

    def play(self, note: str, velocity: float = 0.8):
        if note not in self.sounds:
            return
        velocity = float(np.clip(velocity, MIN_VELOCITY, MAX_VELOCITY))

        if self.backend == "pygame":
            snd = self.sounds[note]
            ch  = snd.play()
            if ch:
                ch.set_volume(velocity)
        else:
            # afplay (macOS) — non-blocking, no volume control
            path = self.sounds[note]
            Thread(
                target=lambda: subprocess.Popen(
                    ["afplay", path], stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL
                ),
                daemon=True
            ).start()


# ══════════════════════════════════════════════
#  LANDMARK SMOOTHER  (Exponential Moving Average)
# ══════════════════════════════════════════════
class LandmarkSmoother:
    def __init__(self, window: int = SMOOTH_WINDOW, alpha: float = 0.4):
        self.alpha   = alpha          # EMA weight for latest sample
        self.history: dict[str, deque] = {}

    def smooth(self, finger_id: str, x: int, y: int):
        if finger_id not in self.history:
            self.history[finger_id] = deque(maxlen=1)
            self.history[finger_id].append((x, y))
            return x, y

        px, py = self.history[finger_id][-1]
        sx = int(self.alpha * x + (1 - self.alpha) * px)
        sy = int(self.alpha * y + (1 - self.alpha) * py)
        self.history[finger_id].append((sx, sy))
        return sx, sy

    def purge(self, active_ids: set):
        stale = [k for k in self.history if k not in active_ids]
        for k in stale:
            del self.history[k]


# ══════════════════════════════════════════════
#  DEBOUNCE TRACKER
# ══════════════════════════════════════════════
class DebounceTracker:
    def __init__(self, required_frames: int = DEBOUNCE_FRAMES):
        self.required = required_frames
        self.state: dict[str, dict] = {}

    def check(self, finger_id: str, key_idx: int) -> bool:
        """Returns True only on the frame the debounce threshold is met."""
        prev = self.state.get(finger_id, {})
        if prev.get("key") == key_idx:
            count = prev["count"] + 1
            self.state[finger_id] = {"key": key_idx, "count": count}
            return count == self.required
        else:
            self.state[finger_id] = {"key": key_idx, "count": 1}
            return False

    def clear(self, finger_id: str):
        self.state.pop(finger_id, None)


# ══════════════════════════════════════════════
#  VELOCITY TRACKER
# ══════════════════════════════════════════════
class VelocityTracker:
    def __init__(self):
        self.prev: dict[str, tuple] = {}

    def get(self, finger_id: str, cx: int, cy: int) -> float:
        px, py = self.prev.get(finger_id, (cx, cy))
        self.prev[finger_id] = (cx, cy)
        dist = np.hypot(cx - px, cy - py)
        return float(np.clip(
            MIN_VELOCITY + dist / VELOCITY_SCALE,
            MIN_VELOCITY, MAX_VELOCITY
        ))


# ══════════════════════════════════════════════
#  VISUAL EFFECTS
# ══════════════════════════════════════════════
class Ripple:
    __slots__ = ["x", "y", "r", "max_r", "alpha", "color"]

    def __init__(self, x, y, color):
        self.x     = x
        self.y     = y
        self.r     = 6
        self.max_r = 70
        self.alpha = 255
        self.color = color


class Particle:
    __slots__ = ["x", "y", "vx", "vy", "life", "color"]

    def __init__(self, x, y, color):
        angle    = np.random.uniform(0, 2 * np.pi)
        speed    = np.random.uniform(2, 7)
        self.x   = float(x)
        self.y   = float(y)
        self.vx  = np.cos(angle) * speed
        self.vy  = np.sin(angle) * speed - 2.0   # slight upward bias
        self.life  = 1.0
        self.color = color


class EffectsEngine:
    def __init__(self):
        self.ripples:   list[Ripple]   = []
        self.particles: list[Particle] = []

    def spawn(self, x: int, y: int, color: tuple, with_ripple=True, with_particles=True):
        if with_ripple and SHOW_RIPPLE:
            self.ripples.append(Ripple(x, y, color))
        if with_particles and SHOW_PARTICLES:
            for _ in range(12):
                self.particles.append(Particle(x, y, color))

    def update_and_draw(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        effect_layer = frame.copy()

        # — Ripples —
        alive_ripples = []
        for r in self.ripples:
            if r.alpha > 0 and r.r < r.max_r:
                a = r.alpha / 255.0
                cv2.circle(effect_layer, (r.x, r.y), int(r.r), r.color, 2,
                           lineType=cv2.LINE_AA)
                cv2.circle(effect_layer, (r.x, r.y), max(1, int(r.r * 0.5)),
                           r.color, 1, lineType=cv2.LINE_AA)
                r.r     += 3.5
                r.alpha -= 18
                alive_ripples.append(r)
        self.ripples = alive_ripples

        # blend ripple layer
        cv2.addWeighted(effect_layer, 0.55, frame, 0.45, 0, frame)

        # — Particles —
        alive_particles = []
        for p in self.particles:
            if p.life > 0:
                px, py = int(p.x), int(p.y)
                if 0 <= px < w and 0 <= py < h:
                    radius = max(1, int(3 * p.life))
                    alpha  = p.life
                    c = tuple(int(ch * alpha) for ch in p.color)
                    cv2.circle(frame, (px, py), radius, c, -1,
                               lineType=cv2.LINE_AA)
                p.x   += p.vx
                p.y   += p.vy
                p.vy  += 0.25   # gravity
                p.vx  *= 0.97   # drag
                p.life -= 0.055
                alive_particles.append(p)
        self.particles = alive_particles


# ══════════════════════════════════════════════
#  GESTURE DETECTOR
# ══════════════════════════════════════════════
def detect_gesture(hand_landmarks, w: int, h: int) -> str:
    """
    Returns: 'fist' | 'open' | 'play'
    fist  → all fingers curled   → shift octave
    open  → all fingers extended → sustain ON
    play  → mix of up/down       → normal playing
    """
    tips   = FINGERTIP_IDS[1:]   # exclude thumb
    knucks = KNUCKLE_IDS[1:]
    up_count = sum(
        hand_landmarks[t].y < hand_landmarks[k].y
        for t, k in zip(tips, knucks)
    )
    if up_count == 0:
        return "fist"
    if up_count >= 4:
        return "open"
    return "play"


# ══════════════════════════════════════════════
#  HUD DRAWING
# ══════════════════════════════════════════════
def draw_hud(frame: np.ndarray, fps: float, active_keys: int,
             octave: int, sustain: bool, backend: str):
    h, w = frame.shape[:2]
    bar_h = 36

    # semi-transparent bar at bottom
    bar = frame[h - bar_h:h, :].copy()
    bar[:] = (10, 10, 10)
    frame[h - bar_h:h, :] = cv2.addWeighted(
        bar, 0.65, frame[h - bar_h:h, :], 0.35, 0
    )

    sustain_txt = "  [SUSTAIN ON]" if sustain else ""
    text = (f"FPS {fps:4.1f}   Keys: {active_keys}   "
            f"Octave: {octave + 4}   Audio: {backend}{sustain_txt}")
    cv2.putText(frame, text, (12, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (160, 255, 180), 1,
                lineType=cv2.LINE_AA)


# ══════════════════════════════════════════════
#  PIANO KEY DRAWING
# ══════════════════════════════════════════════
def draw_piano(frame: np.ndarray, overlay: np.ndarray,
               pressed_keys: set, key_w: int, notes: list,
               note_colors: list, zone_h: int):
    for i, note in enumerate(notes):
        x1, x2 = i * key_w, (i + 1) * key_w
        is_pressed = i in pressed_keys
        base_color = note_colors[i]

        if is_pressed:
            color  = base_color
            alpha  = 0.75
            border = base_color
        else:
            # Faint tint of the note color at rest
            color  = tuple(int(c * 0.18) for c in base_color)
            alpha  = 0.35
            border = (80, 80, 80)

        cv2.rectangle(overlay, (x1, 0), (x2, zone_h), color, -1)
        cv2.rectangle(frame,   (x1, 0), (x2, zone_h), border, 1,
                      lineType=cv2.LINE_AA)

        # Note label
        label_x = x1 + key_w // 2
        label_y = zone_h - 20
        text_color = base_color if is_pressed else (200, 200, 200)
        cv2.putText(frame, note, (label_x - 8, label_y),
                    cv2.FONT_HERSHEY_DUPLEX, 0.85, text_color, 1,
                    lineType=cv2.LINE_AA)

        # Glow block under pressed key
        if is_pressed:
            glow = frame[zone_h:zone_h + 18, x1:x2].copy()
            glow_overlay = glow.copy()
            glow_overlay[:] = base_color
            frame[zone_h:zone_h + 18, x1:x2] = cv2.addWeighted(
                glow_overlay, 0.45, glow, 0.55, 0
            )

    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


# ══════════════════════════════════════════════
#  FINGERTIP POINTER
# ══════════════════════════════════════════════
def draw_pointer(frame: np.ndarray, cx: int, cy: int, color: tuple,
                 in_zone: bool):
    outer_color = color if in_zone else (150, 150, 150)
    cv2.circle(frame, (cx, cy), 10, outer_color, 2, lineType=cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), 4,  (255, 255, 255), -1, lineType=cv2.LINE_AA)
    if in_zone:
        cv2.circle(frame, (cx, cy), 14, outer_color, 1, lineType=cv2.LINE_AA)


# ══════════════════════════════════════════════
#  MEDIAPIPE INIT
# ══════════════════════════════════════════════
def build_detector(model_path: str, num_hands: int):
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=num_hands,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.55,
    )
    return vision.HandLandmarker.create_from_options(options)


# ══════════════════════════════════════════════
#  MAIN LOOP
# ══════════════════════════════════════════════
def main():
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model not found: {MODEL_PATH}")
        print("Download from: https://storage.googleapis.com/mediapipe-models/"
              "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task")
        sys.exit(1)

    # --- Init subsystems ---
    audio    = AudioEngine(SOUND_DIR, NOTES)
    smoother = LandmarkSmoother()
    debounce = DebounceTracker()
    velocity = VelocityTracker()
    effects  = EffectsEngine()
    detector = build_detector(MODEL_PATH, NUM_HANDS)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 60)

    # --- State ---
    active_touches: dict[str, int] = {}   # finger_id → key_idx
    octave_offset   = 0                   # 0 = octave 4, 1 = octave 5, etc.
    sustain_mode    = False
    sustained_keys: set[int] = set()

    show_ripple    = SHOW_RIPPLE
    show_particles = SHOW_PARTICLES
    show_hud       = SHOW_HUD

    fps_counter = deque(maxlen=30)
    last_fist_time = 0.0
    FIST_COOLDOWN  = 0.8   # seconds between octave shifts

    print("[INFO] Air Piano Pro started. Press Q to quit.")
    print(f"[INFO] Audio backend: {AUDIO_BACKEND}")

    while cap.isOpened():
        t0 = time.perf_counter()
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        overlay  = np.zeros_like(frame)

        key_w = w // len(NOTES)

        # ── MediaPipe detection ──────────────────────────────────────────
        mp_img = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        )
        result = detector.detect(mp_img)

        # ── Gesture pass (per hand) ──────────────────────────────────────
        now = time.perf_counter()
        if result.hand_landmarks:
            for hand in result.hand_landmarks:
                gesture = detect_gesture(hand, w, h)
                if gesture == "fist" and (now - last_fist_time) > FIST_COOLDOWN:
                    octave_offset = (octave_offset + 1) % 3
                    last_fist_time = now
                elif gesture == "open":
                    sustain_mode = True
                elif gesture == "play":
                    sustain_mode = False

        if not sustain_mode:
            sustained_keys.clear()

        # ── Finger tracking ──────────────────────────────────────────────
        current_touches: dict[str, int] = {}
        pressed_keys: set[int] = set()
        active_finger_ids: set[str] = set()

        if result.hand_landmarks:
            for hand_idx, hand in enumerate(result.hand_landmarks):
                for tip_idx in FINGERTIP_IDS:
                    tip = hand[tip_idx]
                    raw_x = int(tip.x * w)
                    raw_y = int(tip.y * h)
                    finger_id = f"{hand_idx}_{tip_idx}"
                    active_finger_ids.add(finger_id)

                    # Smooth
                    cx, cy = smoother.smooth(finger_id, raw_x, raw_y)

                    # Velocity
                    vel = velocity.get(finger_id, cx, cy)

                    # In key zone?
                    in_zone = cy < KEY_ZONE_HEIGHT
                    note_color = NOTE_COLORS_BASE[min(
                        cx // key_w, len(NOTES) - 1
                    )]

                    # Draw pointer
                    draw_pointer(frame, cx, cy, note_color, in_zone)

                    if in_zone:
                        key_idx = cx // key_w
                        if key_idx >= len(NOTES):
                            continue
                        current_touches[finger_id] = key_idx
                        pressed_keys.add(key_idx)

                        # Debounce → trigger note
                        triggered = debounce.check(finger_id, key_idx)
                        if triggered or (
                            finger_id in active_touches
                            and active_touches[finger_id] != key_idx
                        ):
                            audio.play(NOTES[key_idx], vel)
                            effects.spawn(cx, cy, note_color,
                                          with_ripple=show_ripple,
                                          with_particles=show_particles)
                            if sustain_mode:
                                sustained_keys.add(key_idx)
                    else:
                        debounce.clear(finger_id)

        # Purge stale smoother entries
        smoother.purge(active_finger_ids)
        active_touches = current_touches

        # Merge sustained keys into pressed display
        pressed_keys |= sustained_keys

        # ── Draw piano keys ──────────────────────────────────────────────
        draw_piano(frame, overlay, pressed_keys, key_w, NOTES,
                   NOTE_COLORS_BASE, KEY_ZONE_HEIGHT)

        # ── Draw effects ─────────────────────────────────────────────────
        effects.update_and_draw(frame)

        # ── Divider line ─────────────────────────────────────────────────
        cv2.line(frame, (0, KEY_ZONE_HEIGHT), (w, KEY_ZONE_HEIGHT),
                 (60, 60, 60), 1)

        # ── HUD ──────────────────────────────────────────────────────────
        dt = time.perf_counter() - t0
        fps_counter.append(1.0 / dt if dt > 0 else 60.0)
        avg_fps = sum(fps_counter) / len(fps_counter)

        if show_hud:
            draw_hud(frame, avg_fps, len(pressed_keys),
                     octave_offset, sustain_mode, AUDIO_BACKEND)

        # ── Octave indicator ─────────────────────────────────────────────
        oct_txt = f"Oct {octave_offset + 4}"
        cv2.putText(frame, oct_txt, (w - 90, KEY_ZONE_HEIGHT - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1,
                    lineType=cv2.LINE_AA)

        # ── Sustain indicator ────────────────────────────────────────────
        if sustain_mode:
            cv2.putText(frame, "SUSTAIN", (12, KEY_ZONE_HEIGHT - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 255, 200), 1,
                        lineType=cv2.LINE_AA)

        cv2.imshow("Air Piano Pro", frame)

        # ── Keyboard controls ────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            show_ripple = not show_ripple
            print(f"[INFO] Ripple: {'ON' if show_ripple else 'OFF'}")
        elif key == ord('p'):
            show_particles = not show_particles
            print(f"[INFO] Particles: {'ON' if show_particles else 'OFF'}")
        elif key == ord('h'):
            show_hud = not show_hud
        elif key == 82:   # ↑ arrow
            octave_offset = min(octave_offset + 1, 2)
        elif key == 84:   # ↓ arrow
            octave_offset = max(octave_offset - 1, 0)
        elif key == 32:   # SPACE
            sustain_mode = not sustain_mode

    cap.release()
    cv2.destroyAllWindows()
    if AUDIO_BACKEND == "pygame":
        pygame.mixer.quit()
    print("[INFO] Air Piano Pro closed.")


if __name__ == "__main__":
    main()  