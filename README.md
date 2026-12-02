# AirGrab

AirGrab is an interactive webcam hand-tracking mini-game built with OpenCV and MediaPipe. Pinch with your thumb and index finger in mid-air to grab floating shapes and drop them into their matching colored target zones.

## Project Structure

- `main.py` — Entry point, configuration constants, webcam loop, and HUD display
- `hand_tracker.py` — MediaPipe `HandLandmarker` setup, position/ratio smoothing, and hysteresis pinch detection
- `virtual_objects.py` — `VirtualObject` and `TargetZone` classes with semi-transparent overlays, drop shadows, and grab scale-up effects
- `game.py` — Grab-and-drop logic, target matching, score, timer, win banner, and placement sound effects
- `requirements.txt` — Python dependencies

## Setup & Installation

1. Open PowerShell in the `AirGrab` folder and create/activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install the required libraries:

   ```powershell
   pip install -r requirements.txt
   ```

## Running AirGrab

```powershell
python main.py
```

On the first run, `hand_landmarker.task` is downloaded automatically into the project folder. If you have multiple webcams, you can pick one explicitly:

```powershell
python main.py --camera 1
```

## How to Play & Controls

1. Hold one hand up in front of your webcam.
2. Move the midpoint circle between your thumb tip and index fingertip over a floating shape.
3. **Pinch** your thumb and index finger together to grab the shape (it scales up and highlights with a white border).
4. Drag the shape onto its matching colored **DROP** zone and **open your fingers** to place it and score a point.
5. Place all 4 shapes to win!

| Key | Action |
| --- | --- |
| `r` | Reset objects, score, and timer |
| `q` | Quit AirGrab |

## Configuration

All key tuning parameters (pinch thresholds, smoothing factors, object opacity, grab scale, shadow offset, sound toggle, and keyboard shortcuts) are defined as constants at the top of `main.py`.
