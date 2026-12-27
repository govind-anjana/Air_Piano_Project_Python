"""
Air Piano Pro — README (as a runnable Python file)

This project turns your webcam into an "air piano":
- Uses MediaPipe Hand Landmarker (hand_landmarker.task) to track hands/fingertips
- Draws a simple 7-key zone (C D E F G A B)
- Plays matching piano .wav notes when fingertips enter the key zone

Files in this folder:
- air_piano.py            Main application
- hand_landmarker.task    MediaPipe hand landmark model file (NOT installed; just keep it here)
- sounds/                 Folder containing .wav files for notes

Quick start
1) Create/activate a virtual environment (recommended)
2) Install dependencies
3) Run the app

Windows / macOS / Linux dependencies
    pip install opencv-python mediapipe pygame numpy

Run
    python air_piano.py

Model file (required)
- Ensure `hand_landmarker.task` exists next to `air_piano.py`.
- If you move it, update MODEL_PATH in `air_piano.py`.

Sound files (required)
Place these in `./sounds/`:
    piano-c_C_major.wav
    piano-d_D_major.wav
    piano-e_E_major.wav
    piano-f_F_major.wav
    piano-g_G_major.wav
    piano-a_A_major.wav
    piano-b_B_major.wav

Controls (in the OpenCV window)
- Q: quit
- R: toggle ripple effects
- P: toggle particles
- H: toggle HUD
- Up / Down arrows: shift octave
- Space: toggle sustain

Gestures (approximate)
- Fist: shift octave (cooldown applied)
- Open palm: sustain ON
- Mixed/playing pose: sustain OFF (normal playing)

Notes about Windows compatibility
- The core app (OpenCV + MediaPipe) is cross-platform.
- Audio is cross-platform IF `pygame` is installed.
  If `pygame` is missing, `air_piano.py` falls back to `afplay`, which is macOS-only.
  So on Windows, install `pygame` (recommended).

Troubleshooting
- Webcam not found: close other apps using the camera; try a different camera index in
  `cv2.VideoCapture(0)` (e.g. 1).
- Black window / low FPS: lower camera resolution in `air_piano.py`.
- Missing sounds: verify filenames exactly match those listed above.
"""

from __future__ import annotations


def main() -> None:
    # Print the module docstring as the README content.
    print(__doc__.strip())


if __name__ == "__main__":
    main()

