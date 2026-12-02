from __future__ import annotations

import cv2


class VirtualObject:
    """A colorful floating shape (square or circle) rendered over the video feed."""

    def __init__(
        self,
        position: tuple[int, int],
        size: int,
        color: tuple[int, int, int],
        shape: str = "square",
        alpha: float = 0.45,
    ) -> None:
        """
        Initialize a virtual object.

        Args:
            position: Center (x, y) coordinates in pixels.
            size: Side length (for a square) or diameter (for a circle) in pixels.
            color: BGR color tuple, e.g. (255, 120, 50).
            shape: Either "square" or "circle".
            alpha: Transparency of the fill from 0.0 (invisible) to 1.0 (solid).
        """
        if shape not in ("square", "circle"):
            raise ValueError(f"Unsupported shape '{shape}'. Expected 'square' or 'circle'.")

        self.position = list(position)
        self.size = size
        self.color = color
        self.shape = shape
        self.alpha = alpha

    def draw(self, frame: cv2.typing.MatLike) -> None:
        """Draw the object onto `frame` using a semi-transparent fill and crisp border."""
        cx, cy = int(self.position[0]), int(self.position[1])
        half = self.size // 2

        # Draw the filled shape onto a copy of the frame, then blend it back in.
        overlay = frame.copy()

        if self.shape == "square":
            top_left = (cx - half, cy - half)
            bottom_right = (cx + half, cy + half)
            cv2.rectangle(overlay, top_left, bottom_right, self.color, thickness=-1)
        else:
            cv2.circle(overlay, (cx, cy), half, self.color, thickness=-1)

        # Blend the overlay onto the original frame in-place for a floating glass effect.
        cv2.addWeighted(overlay, self.alpha, frame, 1.0 - self.alpha, 0, dst=frame)

        # Draw a solid outline on top so the edges remain sharp.
        if self.shape == "square":
            cv2.rectangle(
                frame,
                (cx - half, cy - half),
                (cx + half, cy + half),
                self.color,
                thickness=2,
                lineType=cv2.LINE_AA,
            )
        else:
            cv2.circle(
                frame,
                (cx, cy),
                half,
                self.color,
                thickness=2,
                lineType=cv2.LINE_AA,
            )


def create_default_objects(frame_width: int, frame_height: int) -> list[VirtualObject]:
    """Create 4 colorful squares and circles positioned nicely inside the video frame."""
    size = max(70, min(frame_width, frame_height) // 6)

    return [
        VirtualObject(
            position=(int(frame_width * 0.22), int(frame_height * 0.30)),
            size=size,
            color=(255, 140, 60),  # Bright blue (BGR)
            shape="square",
        ),
        VirtualObject(
            position=(int(frame_width * 0.78), int(frame_height * 0.30)),
            size=size,
            color=(80, 210, 80),  # Vivid green (BGR)
            shape="circle",
        ),
        VirtualObject(
            position=(int(frame_width * 0.25), int(frame_height * 0.72)),
            size=size,
            color=(90, 90, 255),  # Coral red (BGR)
            shape="circle",
        ),
        VirtualObject(
            position=(int(frame_width * 0.75), int(frame_height * 0.72)),
            size=size,
            color=(0, 215, 255),  # Gold yellow (BGR)
            shape="square",
        ),
    ]
