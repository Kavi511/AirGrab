from __future__ import annotations

import argparse
import math
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from virtual_objects import VirtualObject, create_default_objects

# MediaPipe Hand Landmarker model bundle URL and local cache path.
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")

# MediaPipe defines 21 landmarks per hand:
# 0 = wrist, 4 = thumb tip, 8 = index fingertip, 9 = middle finger knuckle (MCP).
WRIST_ID = 0
THUMB_TIP_ID = 4
INDEX_TIP_ID = 8
MIDDLE_MCP_ID = 9

# Pinch happens when thumb-to-index distance is under this fraction of palm size.
PINCH_RATIO_THRESHOLD = 0.35


def ensure_model_downloaded(model_path: Path) -> Path:
    """Download the hand_landmarker.task model file once if it does not exist yet."""
    if model_path.exists():
        return model_path

    print(f"Downloading MediaPipe hand model to {model_path.name}...")
    temp_path = model_path.with_suffix(".task.tmp")
    try:
        urllib.request.urlretrieve(MODEL_URL, temp_path)
        temp_path.replace(model_path)
    except Exception as exc:
        if temp_path.exists():
            temp_path.unlink()
        raise RuntimeError(
            f"Could not download hand_landmarker.task ({exc}).\n"
            f"Download it manually from:\n  {MODEL_URL}\n"
            f"and save it to:\n  {model_path}"
        ) from exc

    print("Download complete.")
    return model_path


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


def to_pixel_coords(landmark: object, frame_width: int, frame_height: int) -> tuple[int, int]:
    """Convert normalized landmark coordinates (0.0 to 1.0) into image pixel (x, y)."""
    x = max(0, min(frame_width - 1, int(landmark.x * frame_width)))
    y = max(0, min(frame_height - 1, int(landmark.y * frame_height)))
    return x, y


def draw_text_with_outline(
    frame: cv2.typing.MatLike,
    text: str,
    position: tuple[int, int],
    color: tuple[int, int, int] = (255, 255, 255),
) -> None:
    """Draw readable text on the video frame by placing a black outline behind it."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.7
    # Thick black outline first, then colored foreground text on top.
    cv2.putText(frame, text, position, font, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, position, font, scale, color, 2, cv2.LINE_AA)


def main() -> None:
    """Open the webcam, mirror video, track one hand with MediaPipe, and quit on 'q'."""
    parser = argparse.ArgumentParser(description="AirGrab webcam hand tracker")
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Optional camera index to open (default: try 0, 1, 2)",
    )
    args = parser.parse_args()

    # 1. Make sure the MediaPipe hand landmark model file is present.
    try:
        model_path = ensure_model_downloaded(MODEL_PATH)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    # 2. Open the laptop webcam.
    try:
        cap, camera_index = open_webcam(args.camera)
    except RuntimeError as exc:
        print(
            f"Error: {exc}\n"
            "Check that your webcam is enabled, allowed in Windows Privacy settings, "
            "and not in use by another app.",
            file=sys.stderr,
        )
        sys.exit(1)

    # 3. Configure MediaPipe HandLandmarker for live video (tracking 1 hand).
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    mp_drawing = vision.drawing_utils
    mp_drawing_styles = vision.drawing_styles
    hand_connections = vision.HandLandmarksConnections.HAND_CONNECTIONS

    window_name = f"AirGrab (Camera {camera_index})"
    last_timestamp_ms = 0
    virtual_objects: list[VirtualObject] | None = None

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Error: Failed to read frame from webcam.", file=sys.stderr)
                    break

                # Mirror the frame horizontally for a natural selfie-style view.
                mirrored_frame = cv2.flip(frame, 1)
                frame_height, frame_width, _ = mirrored_frame.shape

                # Create the 4 floating virtual objects once we know the frame size.
                if virtual_objects is None:
                    virtual_objects = create_default_objects(frame_width, frame_height)

                # Draw all virtual objects first so hand landmarks appear on top.
                for obj in virtual_objects:
                    obj.draw(mirrored_frame)

                # MediaPipe expects RGB images, while OpenCV captures in BGR.
                rgb_frame = cv2.cvtColor(mirrored_frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                # VIDEO mode requires a strictly increasing timestamp in milliseconds.
                now_ms = int(time.monotonic() * 1000)
                timestamp_ms = max(now_ms, last_timestamp_ms + 1)
                last_timestamp_ms = timestamp_ms

                # Detect the hand landmarks in the current mirrored frame.
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                if result.hand_landmarks:
                    # Since num_hands=1, we take the first detected hand.
                    hand_landmarks = result.hand_landmarks[0]

                    # Draw all 21 hand landmarks and the skeleton connections on the video.
                    mp_drawing.draw_landmarks(
                        image=mirrored_frame,
                        landmark_list=hand_landmarks,
                        connections=hand_connections,
                        landmark_drawing_spec=mp_drawing_styles.get_default_hand_landmarks_style(),
                        connection_drawing_spec=mp_drawing_styles.get_default_hand_connections_style(),
                    )

                    # Convert key landmarks to pixel coordinates.
                    thumb_x, thumb_y = to_pixel_coords(
                        hand_landmarks[THUMB_TIP_ID], frame_width, frame_height
                    )
                    index_x, index_y = to_pixel_coords(
                        hand_landmarks[INDEX_TIP_ID], frame_width, frame_height
                    )
                    wrist_x, wrist_y = to_pixel_coords(
                        hand_landmarks[WRIST_ID], frame_width, frame_height
                    )
                    mcp_x, mcp_y = to_pixel_coords(
                        hand_landmarks[MIDDLE_MCP_ID], frame_width, frame_height
                    )

                    # Measure palm size (wrist to middle knuckle) so the threshold scales with distance.
                    hand_size = math.hypot(mcp_x - wrist_x, mcp_y - wrist_y)
                    pinch_threshold = max(18.0, hand_size * PINCH_RATIO_THRESHOLD)
                    pinch_distance = math.hypot(index_x - thumb_x, index_y - thumb_y)
                    is_pinching = pinch_distance < pinch_threshold

                    # Draw a midpoint circle between thumb tip and index fingertip.
                    mid_x = (thumb_x + index_x) // 2
                    mid_y = (thumb_y + index_y) // 2
                    midpoint_color = (0, 255, 0) if is_pinching else (255, 180, 0)
                    cv2.circle(mirrored_frame, (mid_x, mid_y), 12, midpoint_color, -1, cv2.LINE_AA)
                    cv2.circle(mirrored_frame, (mid_x, mid_y), 12, (255, 255, 255), 2, cv2.LINE_AA)

                    # Display coordinates and pinch state on screen.
                    status_text = "PINCH" if is_pinching else "OPEN"
                    status_color = (0, 255, 0) if is_pinching else (255, 255, 255)
                    draw_text_with_outline(
                        mirrored_frame,
                        status_text,
                        (15, 35),
                        color=status_color,
                    )
                    draw_text_with_outline(
                        mirrored_frame,
                        f"Thumb Tip: ({thumb_x}, {thumb_y})",
                        (15, 70),
                        color=(0, 255, 255),
                    )
                    draw_text_with_outline(
                        mirrored_frame,
                        f"Index Tip: ({index_x}, {index_y})",
                        (15, 105),
                        color=(0, 255, 0),
                    )
                else:
                    draw_text_with_outline(
                        mirrored_frame,
                        "No hand detected",
                        (15, 35),
                        color=(0, 200, 255),
                    )

                cv2.imshow(window_name, mirrored_frame)

                # Exit the loop when the user presses 'q'.
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
