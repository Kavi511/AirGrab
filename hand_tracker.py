from __future__ import annotations

import math
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# MediaPipe Hand Landmarker model URL and default local path.
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")

# Key MediaPipe hand landmark indices (out of 21 landmarks).
WRIST_ID = 0
THUMB_TIP_ID = 4
INDEX_TIP_ID = 8
MIDDLE_MCP_ID = 9

# Default pinch detection and smoothing parameters.
DEFAULT_PINCH_START_RATIO = 0.32
DEFAULT_PINCH_RELEASE_RATIO = 0.42
DEFAULT_POSITION_SMOOTHING = 0.40
DEFAULT_RATIO_SMOOTHING = 0.50


@dataclass
class HandState:
    """Processed hand-tracking state for a single video frame."""

    detected: bool = False
    thumb_tip: tuple[int, int] | None = None
    index_tip: tuple[int, int] | None = None
    pinch_point: tuple[float, float] | None = None
    is_pinching: bool = False
    just_pinched: bool = False
    just_released: bool = False
    hand_landmarks: list | None = None


def ensure_model_downloaded(model_path: Path = DEFAULT_MODEL_PATH) -> Path:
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


def _to_pixel_coords(landmark: object, frame_width: int, frame_height: int) -> tuple[int, int]:
    """Convert normalized landmark coordinates (0.0 to 1.0) into pixel (x, y)."""
    x = max(0, min(frame_width - 1, int(landmark.x * frame_width)))
    y = max(0, min(frame_height - 1, int(landmark.y * frame_height)))
    return x, y


def _smooth_value(previous: float | None, current: float, alpha: float) -> float:
    """Apply exponential moving average smoothing to reduce jitter."""
    if previous is None:
        return current
    return alpha * current + (1.0 - alpha) * previous


class HandTracker:
    """Wraps MediaPipe HandLandmarker with smoothing and hysteresis pinch detection."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        pinch_start_ratio: float = DEFAULT_PINCH_START_RATIO,
        pinch_release_ratio: float = DEFAULT_PINCH_RELEASE_RATIO,
        position_smoothing: float = DEFAULT_POSITION_SMOOTHING,
        ratio_smoothing: float = DEFAULT_RATIO_SMOOTHING,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        """Initialize the MediaPipe HandLandmarker in VIDEO mode."""
        resolved_model = ensure_model_downloaded(model_path)
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(resolved_model)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._mp_drawing = vision.drawing_utils
        self._mp_drawing_styles = vision.drawing_styles
        self._hand_connections = vision.HandLandmarksConnections.HAND_CONNECTIONS

        self.pinch_start_ratio = pinch_start_ratio
        self.pinch_release_ratio = pinch_release_ratio
        self.position_smoothing = position_smoothing
        self.ratio_smoothing = ratio_smoothing

        self._last_timestamp_ms = 0
        self._is_pinching = False
        self._smoothed_mid_x: float | None = None
        self._smoothed_mid_y: float | None = None
        self._smoothed_pinch_ratio: float | None = None

    def __enter__(self) -> HandTracker:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the underlying MediaPipe landmarker resources."""
        self._landmarker.close()

    def process_frame(self, bgr_frame: cv2.typing.MatLike) -> HandState:
        """Detect one hand in a BGR frame and compute smoothed pinch state."""
        frame_height, frame_width, _ = bgr_frame.shape

        # MediaPipe expects RGB images, while OpenCV provides BGR.
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # VIDEO mode requires strictly increasing integer millisecond timestamps.
        now_ms = int(time.monotonic() * 1000)
        timestamp_ms = max(now_ms, self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms

        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        was_pinching = self._is_pinching

        if not result.hand_landmarks:
            # Reset smoothing when the hand leaves view and report release if needed.
            self._is_pinching = False
            self._smoothed_mid_x = None
            self._smoothed_mid_y = None
            self._smoothed_pinch_ratio = None
            return HandState(detected=False, just_released=was_pinching)

        hand_landmarks = result.hand_landmarks[0]
        thumb_tip = _to_pixel_coords(hand_landmarks[THUMB_TIP_ID], frame_width, frame_height)
        index_tip = _to_pixel_coords(hand_landmarks[INDEX_TIP_ID], frame_width, frame_height)
        wrist = _to_pixel_coords(hand_landmarks[WRIST_ID], frame_width, frame_height)
        middle_mcp = _to_pixel_coords(hand_landmarks[MIDDLE_MCP_ID], frame_width, frame_height)

        # Smooth the midpoint between thumb tip and index fingertip.
        raw_mid_x = (thumb_tip[0] + index_tip[0]) / 2.0
        raw_mid_y = (thumb_tip[1] + index_tip[1]) / 2.0
        self._smoothed_mid_x = _smooth_value(
            self._smoothed_mid_x, raw_mid_x, self.position_smoothing
        )
        self._smoothed_mid_y = _smooth_value(
            self._smoothed_mid_y, raw_mid_y, self.position_smoothing
        )

        # Normalize pinch distance by palm size (wrist to middle knuckle).
        hand_size = max(25.0, math.hypot(middle_mcp[0] - wrist[0], middle_mcp[1] - wrist[1]))
        pinch_distance = math.hypot(index_tip[0] - thumb_tip[0], index_tip[1] - thumb_tip[1])
        raw_ratio = pinch_distance / hand_size
        self._smoothed_pinch_ratio = _smooth_value(
            self._smoothed_pinch_ratio, raw_ratio, self.ratio_smoothing
        )

        # Hysteresis prevents rapid on/off flickering right at the pinch threshold.
        if self._is_pinching:
            self._is_pinching = self._smoothed_pinch_ratio < self.pinch_release_ratio
        else:
            self._is_pinching = self._smoothed_pinch_ratio < self.pinch_start_ratio

        return HandState(
            detected=True,
            thumb_tip=thumb_tip,
            index_tip=index_tip,
            pinch_point=(self._smoothed_mid_x, self._smoothed_mid_y),
            is_pinching=self._is_pinching,
            just_pinched=self._is_pinching and not was_pinching,
            just_released=not self._is_pinching and was_pinching,
            hand_landmarks=hand_landmarks,
        )

    def draw(self, bgr_frame: cv2.typing.MatLike, state: HandState) -> None:
        """Draw the 21 hand landmarks, skeleton connections, and pinch midpoint circle."""
        if not state.detected or state.hand_landmarks is None or state.pinch_point is None:
            return

        self._mp_drawing.draw_landmarks(
            image=bgr_frame,
            landmark_list=state.hand_landmarks,
            connections=self._hand_connections,
            landmark_drawing_spec=self._mp_drawing_styles.get_default_hand_landmarks_style(),
            connection_drawing_spec=self._mp_drawing_styles.get_default_hand_connections_style(),
        )

        mid_px = (int(round(state.pinch_point[0])), int(round(state.pinch_point[1])))
        midpoint_color = (0, 255, 0) if state.is_pinching else (255, 180, 0)
        cv2.circle(bgr_frame, mid_px, 12, midpoint_color, -1, cv2.LINE_AA)
        cv2.circle(bgr_frame, mid_px, 12, (255, 255, 255), 2, cv2.LINE_AA)
