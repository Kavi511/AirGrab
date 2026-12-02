from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

from game import Game, draw_text_with_outline
from hand_tracker import HandState, HandTracker
from virtual_objects import create_game_entities

# ==============================================================================
# Configuration Constants (tweak these to customize AirGrab)
# ==============================================================================
WINDOW_TITLE = "AirGrab"
DEFAULT_CAMERA_INDEX: int | None = None  # None = auto-detect indices 0, 1, 2
MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")

# Hand tracking & pinch hysteresis thresholds (fraction of palm size)
PINCH_START_RATIO = 0.32
PINCH_RELEASE_RATIO = 0.42
POSITION_SMOOTHING = 0.40
RATIO_SMOOTHING = 0.50
MIN_DETECTION_CONFIDENCE = 0.50
MIN_PRESENCE_CONFIDENCE = 0.50
MIN_TRACKING_CONFIDENCE = 0.50

# Virtual object & target visual polish
OBJECT_ALPHA = 0.50
GRAB_SCALE = 1.15
SHADOW_OFFSET = (8, 10)
SHADOW_ALPHA = 0.35
TARGET_ALPHA = 0.18
TARGET_SCALE = 1.25

# Audio & keyboard controls
SOUND_ENABLED = True
RESET_KEY = "r"
QUIT_KEY = "q"
# ==============================================================================


def open_webcam(preferred_index: int | None = None) -> tuple[cv2.VideoCapture, int]:
    """Try common camera indices and backends to open a working webcam."""
    indices = [preferred_index] if preferred_index is not None else [0, 1, 2]
    backends = (
        [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        if sys.platform == "win32"
        else [cv2.CAP_ANY]
    )

    for index in indices:
        for backend in backends:
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    return cap, index
            cap.release()

    raise RuntimeError("Could not open any webcam.")


def draw_hand_hud(
    frame: cv2.typing.MatLike,
    hand_state: HandState,
    grabbed: bool,
    fps: float,
) -> None:
    """Draw pinch status, fingertip coordinates, and FPS onto the frame."""
    _, frame_width, _ = frame.shape

    if hand_state.detected and hand_state.thumb_tip and hand_state.index_tip:
        status_text = (
            "PINCH (GRAB)" if grabbed else ("PINCH" if hand_state.is_pinching else "OPEN")
        )
        status_color = (0, 255, 0) if hand_state.is_pinching else (255, 255, 255)
        draw_text_with_outline(frame, status_text, (15, 35), color=status_color)
        draw_text_with_outline(
            frame,
            f"Thumb Tip: {hand_state.thumb_tip}",
            (15, 65),
            color=(0, 255, 255),
        )
        draw_text_with_outline(
            frame,
            f"Index Tip: {hand_state.index_tip}",
            (15, 95),
            color=(0, 255, 0),
        )
    else:
        draw_text_with_outline(frame, "No hand detected", (15, 35), color=(0, 200, 255))

    draw_text_with_outline(
        frame,
        f"FPS: {int(round(fps))}",
        (frame_width - 175, 35),
        color=(255, 255, 255),
    )


def main() -> None:
    """Run the AirGrab webcam hand-tracking mini-game."""
    parser = argparse.ArgumentParser(description="AirGrab webcam hand-tracking game")
    parser.add_argument(
        "--camera",
        type=int,
        default=DEFAULT_CAMERA_INDEX,
        help="Optional camera index to open (default: auto-detect 0, 1, 2)",
    )
    args = parser.parse_args()

    try:
        tracker = HandTracker(
            model_path=MODEL_PATH,
            pinch_start_ratio=PINCH_START_RATIO,
            pinch_release_ratio=PINCH_RELEASE_RATIO,
            position_smoothing=POSITION_SMOOTHING,
            ratio_smoothing=RATIO_SMOOTHING,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_presence_confidence=MIN_PRESENCE_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        )
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    try:
        cap, camera_index = open_webcam(args.camera)
    except RuntimeError as exc:
        tracker.close()
        print(
            f"Error: {exc}\n"
            "Check that your webcam is enabled, allowed in Windows Privacy settings, "
            "and not in use by another app or AirGrab window.",
            file=sys.stderr,
        )
        sys.exit(1)

    window_name = f"{WINDOW_TITLE} (Camera {camera_index})"
    game: Game | None = None
    prev_frame_time = time.perf_counter()
    smoothed_fps = 0.0

    try:
        with tracker:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Error: Failed to read frame from webcam.", file=sys.stderr)
                    break

                # Compute smoothed FPS for the HUD.
                now_time = time.perf_counter()
                dt = now_time - prev_frame_time
                prev_frame_time = now_time
                if dt > 0:
                    instant_fps = 1.0 / dt
                    smoothed_fps = (
                        instant_fps
                        if smoothed_fps == 0.0
                        else 0.9 * smoothed_fps + 0.1 * instant_fps
                    )

                # Mirror the webcam image for natural selfie-style interaction.
                mirrored_frame = cv2.flip(frame, 1)
                frame_height, frame_width, _ = mirrored_frame.shape

                # Build game objects and targets once we know the frame dimensions.
                if game is None:
                    objects, targets = create_game_entities(
                        frame_width,
                        frame_height,
                        object_alpha=OBJECT_ALPHA,
                        grab_scale=GRAB_SCALE,
                        shadow_offset=SHADOW_OFFSET,
                        shadow_alpha=SHADOW_ALPHA,
                        target_alpha=TARGET_ALPHA,
                        target_scale=TARGET_SCALE,
                    )
                    game = Game(
                        objects=objects,
                        targets=targets,
                        sound_enabled=SOUND_ENABLED,
                        reset_key=RESET_KEY,
                        quit_key=QUIT_KEY,
                    )

                # Process hand landmarks, update game logic, and render everything.
                hand_state = tracker.process_frame(mirrored_frame)
                game.update(hand_state, frame_width, frame_height)
                game.draw(mirrored_frame)
                tracker.draw(mirrored_frame, hand_state)
                draw_hand_hud(
                    mirrored_frame,
                    hand_state,
                    grabbed=game.grabbed_object is not None,
                    fps=smoothed_fps,
                )

                cv2.imshow(window_name, mirrored_frame)

                # Exit if the user clicked the window's close (X) button.
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break

                key = cv2.waitKey(1) & 0xFF
                if key in (ord(QUIT_KEY.lower()), ord(QUIT_KEY.upper())):
                    break
                if key in (ord(RESET_KEY.lower()), ord(RESET_KEY.upper())):
                    game.reset()
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
