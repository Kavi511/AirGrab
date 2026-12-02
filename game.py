from __future__ import annotations

import sys
import threading
import time

import cv2

from hand_tracker import HandState
from virtual_objects import TargetZone, VirtualObject

if sys.platform == "win32":
    import winsound
else:
    winsound = None

# Default sound tones (frequency in Hz, duration in ms).
PLACE_CHIME_NOTES = [(880, 75), (1175, 110)]
WIN_CHIME_NOTES = [(784, 90), (988, 90), (1175, 110), (1568, 180)]


def draw_text_with_outline(
    frame: cv2.typing.MatLike,
    text: str,
    position: tuple[int, int],
    color: tuple[int, int, int] = (255, 255, 255),
    scale: float = 0.68,
) -> None:
    """Draw readable text on the video frame by placing a black outline behind it."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, text, position, font, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, position, font, scale, color, 2, cv2.LINE_AA)


def _play_notes_async(notes: list[tuple[int, int]]) -> None:
    """Play a sequence of beep tones in a background thread so video never stutters."""
    if winsound is None:
        return

    def _worker() -> None:
        for freq, duration_ms in notes:
            try:
                winsound.Beep(freq, duration_ms)
            except RuntimeError:
                # Ignore if audio hardware/driver is unavailable.
                break

    threading.Thread(target=_worker, daemon=True).start()


class Game:
    """Manages grab-and-drop gameplay, target matching, score, timer, and win state."""

    def __init__(
        self,
        objects: list[VirtualObject],
        targets: list[TargetZone],
        sound_enabled: bool = True,
        reset_key: str = "r",
        quit_key: str = "q",
    ) -> None:
        """Initialize the game state with draggable objects and target zones."""
        self.objects = objects
        self.targets = targets
        self._targets_by_id = {target.target_id: target for target in targets}
        self.sound_enabled = sound_enabled
        self.reset_key = reset_key
        self.quit_key = quit_key

        self.score = 0
        self.won = False
        self.grabbed_object: VirtualObject | None = None
        self.grab_offset = (0.0, 0.0)
        self._start_time = time.perf_counter()
        self.elapsed_seconds = 0.0

    def reset(self) -> None:
        """Reset all objects, targets, score, and timer for a fresh round."""
        for obj in self.objects:
            obj.reset()
        for target in self.targets:
            target.is_filled = False

        self.score = 0
        self.won = False
        self.grabbed_object = None
        self.grab_offset = (0.0, 0.0)
        self._start_time = time.perf_counter()
        self.elapsed_seconds = 0.0

    def update(self, hand_state: HandState, frame_width: int, frame_height: int) -> None:
        """Update timer and handle grabbing, dragging, dropping, and scoring."""
        if not self.won:
            self.elapsed_seconds = time.perf_counter() - self._start_time

        if not hand_state.detected or hand_state.pinch_point is None:
            # Safely drop any held object if the hand leaves the camera view.
            if self.grabbed_object is not None:
                self._release_object()
            return

        pinch_x, pinch_y = hand_state.pinch_point

        if hand_state.just_pinched and self.grabbed_object is None:
            # Pick the topmost unplaced object containing the pinch point.
            for obj in reversed(self.objects):
                if not obj.is_placed and obj.contains(pinch_x, pinch_y):
                    self.grabbed_object = obj
                    obj.is_grabbed = True
                    # Bring the grabbed object to the front of the draw order.
                    self.objects.remove(obj)
                    self.objects.append(obj)
                    self.grab_offset = (
                        obj.position[0] - pinch_x,
                        obj.position[1] - pinch_y,
                    )
                    break

        elif hand_state.is_pinching and self.grabbed_object is not None:
            # Move the held object smoothly with the hand.
            self.grabbed_object.position[0] = pinch_x + self.grab_offset[0]
            self.grabbed_object.position[1] = pinch_y + self.grab_offset[1]
            self.grabbed_object.clamp_to_frame(frame_width, frame_height)

        elif (hand_state.just_released or not hand_state.is_pinching) and self.grabbed_object is not None:
            self._release_object()

    def _release_object(self) -> None:
        """Release the currently held object and check if it landed in its matching zone."""
        obj = self.grabbed_object
        if obj is None:
            return

        obj.is_grabbed = False
        self.grabbed_object = None

        matching_target = self._targets_by_id.get(obj.object_id)
        if matching_target is not None and not matching_target.is_filled:
            if matching_target.contains_object(obj):
                # Snap neatly to the center of the matching target and score a point.
                obj.position = [matching_target.position[0], matching_target.position[1]]
                obj.is_placed = True
                matching_target.is_filled = True
                self.score += 1

                if self.score >= len(self.targets):
                    self.won = True
                    if self.sound_enabled:
                        _play_notes_async(WIN_CHIME_NOTES)
                elif self.sound_enabled:
                    _play_notes_async(PLACE_CHIME_NOTES)

    def draw(self, frame: cv2.typing.MatLike) -> None:
        """Render target zones, draggable objects, score/timer HUD, and win overlay."""
        frame_height, frame_width, _ = frame.shape

        for target in self.targets:
            target.draw(frame)

        for obj in self.objects:
            obj.draw(frame)

        # Draw Score and Timer on the right side under the FPS readout.
        right_x = frame_width - 175
        draw_text_with_outline(
            frame,
            f"Score: {self.score}/{len(self.targets)}",
            (right_x, 65),
            color=(80, 255, 120),
        )
        draw_text_with_outline(
            frame,
            f"Time: {self.elapsed_seconds:.1f}s",
            (right_x, 95),
            color=(255, 220, 100),
        )

        # Draw keyboard controls hint at the bottom.
        hint = f"Press '{self.reset_key.upper()}' to reset  |  '{self.quit_key.upper()}' to quit"
        hint_size, _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
        hint_x = max(15, (frame_width - hint_size[0]) // 2)
        draw_text_with_outline(
            frame,
            hint,
            (hint_x, frame_height - 16),
            color=(230, 230, 230),
            scale=0.58,
        )

        if self.won:
            self._draw_win_banner(frame, frame_width, frame_height)

    def _draw_win_banner(
        self, frame: cv2.typing.MatLike, frame_width: int, frame_height: int
    ) -> None:
        """Draw a centered 'You win!' banner over a translucent dark card."""
        card_w = min(460, frame_width - 40)
        card_h = 150
        x1 = (frame_width - card_w) // 2
        y1 = (frame_height - card_h) // 2
        x2 = x1 + card_w
        y2 = y1 + card_h

        roi = frame[y1:y2, x1:x2]
        overlay = roi.copy()
        cv2.rectangle(overlay, (0, 0), (card_w, card_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.72, roi, 0.28, 0, dst=roi)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 255, 120), 3, cv2.LINE_AA)

        title = "You win!"
        title_size, _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 1.3, 3)
        cv2.putText(
            frame,
            title,
            ((frame_width - title_size[0]) // 2, y1 + 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.3,
            (80, 255, 120),
            3,
            cv2.LINE_AA,
        )

        sub = f"Completed in {self.elapsed_seconds:.1f}s"
        sub_size, _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
        cv2.putText(
            frame,
            sub,
            ((frame_width - sub_size[0]) // 2, y1 + 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        restart_msg = (
            f"Press '{self.reset_key.upper()}' to restart or '{self.quit_key.upper()}' to quit"
        )
        msg_size, _ = cv2.getTextSize(restart_msg, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 1)
        cv2.putText(
            frame,
            restart_msg,
            ((frame_width - msg_size[0]) // 2, y1 + 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (210, 210, 210),
            1,
            cv2.LINE_AA,
        )
