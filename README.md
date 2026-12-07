# AirGrab

Interactive webcam hand-tracking drag-and-drop game built with Python, OpenCV, and MediaPipe.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-opencv--python-5C3EE8.svg)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-%3E%3D0.10.30-0097A7.svg)](https://developers.google.com/mediapipe)
[![Build Status](https://img.shields.io/badge/Build-Placeholder-lightgrey.svg)](https://github.com/Kavi511/AirGrab)

## Screenshots / Demo

![AirGrab Demo](docs/screenshot.png)

> **Live Demo:** None (runs locally as a desktop OpenCV webcam application).

## Table of Contents

- [About the Project](#about-the-project)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Environment Variables](#environment-variables)
  - [Running Locally](#running-locally)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)
- [Authors and Contact](#authors-and-contact)
- [Acknowledgements](#acknowledgements)

## About the Project

AirGrab turns a standard laptop webcam into a touchless drag-and-drop mini-game. Using MediaPipe hand landmark detection, it tracks your thumb tip and index fingertip in real time so you can pinch virtual shapes in mid-air and place them into matching colored target zones.

It is designed for Python learners, computer-vision beginners, and developers exploring lightweight gesture-based interfaces without specialized depth hardware.

## Features

- **Real-time single-hand tracking:** Detects 21 hand landmarks and draws hand connections on a mirrored webcam feed using MediaPipe `HandLandmarker` (`VIDEO` mode).
- **Palm-scaled pinch detection:** Normalizes thumb-to-index distance by palm size and applies exponential smoothing plus start/release hysteresis (`PINCH_START_RATIO` / `PINCH_RELEASE_RATIO`) to reduce jitter and threshold flicker.
- **Interactive virtual objects & target zones:** Renders 4 semi-transparent shapes (squares and circles) with drop shadows, grab scale-up (`GRAB_SCALE`), highlight borders, and matching `DROP` zones.
- **Game state & feedback:** Tracks score (`Score: X/4`), elapsed timer, a centered `"You win!"` overlay, and non-blocking Windows chime effects via `winsound`.
- **Configurable HUD & controls:** Displays pinch state, thumb/index pixel coordinates, and FPS on screen, with tuning constants grouped at the top of `main.py`.

## Tech Stack

| Category | Technology |
| --- | --- |
| Language | Python 3.10+ (tested with Python 3.13) |
| Computer Vision | OpenCV (`opencv-python`) |
| Hand Tracking | MediaPipe Tasks Vision (`mediapipe>=0.10.30`) |
| Audio & Utilities | Python Standard Library (`winsound` on Windows, `urllib`, `threading`, `argparse`) |

## Getting Started

### Prerequisites

- **Python:** 3.10 or higher
- **Package manager:** `pip`
- **Hardware:** A working built-in or USB webcam
- **Network:** Internet access on first run so `hand_tracker.py` can download `hand_landmarker.task`

### Installation

1. Clone the repository and move into the project directory:

   ```powershell
   git clone https://github.com/Kavi511/AirGrab.git
   cd AirGrab
   ```

2. Create and activate a virtual environment (Windows PowerShell):

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   <details>
   <summary>macOS / Linux activation</summary>

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

   </details>

3. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

### Environment Variables

No environment variables are required to run AirGrab.

### Running Locally

Start the application:

```powershell
python main.py
```

- **Build / deploy command:** None (local Python script)
- **Test command:** None (no automated test suite configured)

## Usage

### Run Options

Auto-detect the default webcam (checks camera indices `0`, `1`, and `2`):

```powershell
python main.py
```

Specify a camera index manually if you have multiple cameras:

```powershell
python main.py --camera 1
```

### How to Play

1. Hold one hand up in front of your webcam until the 21 hand landmarks appear.
2. Position the midpoint circle between your thumb tip and index fingertip over any floating shape.
3. **Pinch** your thumb and index finger together to grab the shape.
4. Drag it into the matching colored **`DROP`** zone and **open your fingers** to place it and score a point.
5. Place all 4 shapes to trigger the **`You win!`** banner.

### Keyboard Controls

| Key / Action | Effect |
| --- | --- |
| `r` | Reset all objects, score, and timer |
| `q` or window `×` | Quit AirGrab |

### Configuration

All main tuning constants (pinch thresholds, smoothing weights, object opacity, grab scale, shadow offset, sound toggle, and control keys) are defined at the top of `main.py`.

## Project Structure

```text
AirGrab/
├── main.py               # Entry point, configuration constants, webcam loop, and HUD
├── hand_tracker.py       # MediaPipe HandLandmarker setup, smoothing, and pinch detection
├── virtual_objects.py    # VirtualObject and TargetZone rendering, shadows, and scaling
├── game.py               # Grab/drop logic, score, timer, win banner, and sound chimes
├── requirements.txt      # Python package dependencies
├── README.md             # Project documentation
├── LICENSE               # MIT License
└── hand_landmarker.task  # Downloaded automatically on first run (if not present)
```

## Roadmap

- [ ] `[Placeholder: Add multi-hand mode or additional object shapes]`
- [ ] `[Placeholder: Add difficulty levels or timed challenges]`
- [ ] `[Placeholder: Add cross-platform audio backend]`

## Contributing

Contributions are welcome. To propose a change:

1. Fork the repository.
2. Create a feature branch: `git checkout -b feature/your-change`
3. Commit your changes: `git commit -m "Add your change"`
4. Push to your fork: `git push origin feature/your-change`
5. Open a Pull Request describing what you changed and why.

## License

Distributed under the MIT License. See [LICENSE](LICENSE) for the full license text.

## Authors and Contact

- **Kavishka Herath** — GitHub: [@Kavi511](https://github.com/Kavi511) | LinkedIn: `[LinkedIn URL]` | Email: `[your-email@example.com]`

## Acknowledgements

- [MediaPipe Hand Landmarker](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker) by Google
- [OpenCV](https://opencv.org/)
- `[Placeholder: Add any additional inspirations, tutorials, or contributors]`
