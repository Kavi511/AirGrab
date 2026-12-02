from __future__ import annotations

import math
import cv2

# Default appearance and polish constants for virtual objects and target zones.
DEFAULT_OBJECT_ALPHA = 0.50
DEFAULT_GRAB_SCALE = 1.15
DEFAULT_SHADOW_OFFSET = (8, 10)
DEFAULT_SHADOW_ALPHA = 0.35
DEFAULT_TARGET_ALPHA = 0.18
DEFAULT_TARGET_SCALE = 1.25


def _draw_shape(
    image: cv2.typing.MatLike,
    cx: int,
    cy: int,
    half: int,
    shape: str,
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    """Draw a square or circle centered at (cx, cy) onto `image`."""
    line_type = cv2.LINE_AA if thickness > 0 else cv2.LINE_8
    if shape == "square":
        cv2.rectangle(
            image,
            (cx - half, cy - half),
            (cx + half, cy + half),
            color,
            thickness=thickness,
            lineType=line_type,
        )
    else:
        cv2.circle(
            image,
            (cx, cy),
            half,
            color,
            thickness=thickness,
            lineType=line_type,
        )


def _blend_filled_shape(
    frame: cv2.typing.MatLike,
    cx: int,
    cy: int,
    half: int,
    shape: str,
    color: tuple[int, int, int],
    alpha: float,
) -> None:
    """Blend a filled shape onto `frame` using only its bounding-box ROI for speed."""
    if half <= 0 or alpha <= 0.0:
        return

    frame_h, frame_w, _ = frame.shape
    x1 = max(0, cx - half)
    y1 = max(0, cy - half)
    x2 = min(frame_w, cx + half + 1)
    y2 = min(frame_h, cy + half + 1)
    if x1 >= x2 or y1 >= y2:
        return

    roi = frame[y1:y2, x1:x2]
    overlay = roi.copy()
    _draw_shape(overlay, cx - x1, cy - y1, half, shape, color, thickness=-1)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, dst=roi)


class VirtualObject:
    """A colorful draggable shape (square or circle) rendered over the video feed."""

    def __init__(
        self,
        object_id: str,
        position: tuple[float, float],
        size: int,
        color: tuple[int, int, int],
        shape: str = "square",
        alpha: float = DEFAULT_OBJECT_ALPHA,
        grab_scale: float = DEFAULT_GRAB_SCALE,
        shadow_offset: tuple[int, int] = DEFAULT_SHADOW_OFFSET,
        shadow_alpha: float = DEFAULT_SHADOW_ALPHA,
    ) -> None:
        """
        Initialize a virtual object.

        Args:
            object_id: Unique identifier used to match this object with a TargetZone.
            position: Initial center (x, y) coordinates in pixels.
            size: Base side length (square) or diameter (circle) in pixels.
            color: BGR color tuple, e.g. (255, 140, 60).
            shape: Either "square" or "circle".
            alpha: Transparency of the fill from 0.0 to 1.0.
            grab_scale: Scale multiplier applied while grabbed.
            shadow_offset: (dx, dy) pixel offset for the drop shadow.
            shadow_alpha: Opacity of the drop shadow.
        """
        if shape not in ("square", "circle"):
            raise ValueError(f"Unsupported shape '{shape}'. Expected 'square' or 'circle'.")

        self.object_id = object_id
        self.initial_position = (float(position[0]), float(position[1]))
        self.position = [float(position[0]), float(position[1])]
        self.size = size
        self.color = color
        self.shape = shape
        self.alpha = alpha
        self.grab_scale = grab_scale
        self.shadow_offset = shadow_offset
        self.shadow_alpha = shadow_alpha

        self.is_grabbed = False
        self.is_placed = False

    def effective_size(self) -> float:
        """Return the current display size, scaled up when grabbed."""
        return self.size * self.grab_scale if self.is_grabbed else float(self.size)

    def contains(self, x: float, y: float) -> bool:
        """Return True if the point (x, y) is inside this object."""
        cx, cy = self.position
        half = self.effective_size() / 2.0

        if self.shape == "square":
            return abs(x - cx) <= half and abs(y - cy) <= half
        return math.hypot(x - cx, y - cy) <= half

    def clamp_to_frame(self, frame_width: int, frame_height: int) -> None:
        """Keep the object's center inside the visible video area."""
        half = self.effective_size() / 2.0
        self.position[0] = max(half, min(frame_width - half, self.position[0]))
        self.position[1] = max(half, min(frame_height - half, self.position[1]))

    def reset(self) -> None:
        """Return the object to its starting position and ungrabbed/unplaced state."""
        self.position = [self.initial_position[0], self.initial_position[1]]
        self.is_grabbed = False
        self.is_placed = False

    def draw(self, frame: cv2.typing.MatLike) -> None:
        """Draw the drop shadow, semi-transparent fill, and highlight border."""
        cx = int(round(self.position[0]))
        cy = int(round(self.position[1]))
        half = int(round(self.effective_size() / 2.0))

        # Lift the shadow slightly further away while the object is grabbed.
        extra_lift = 6 if self.is_grabbed else 0
        shadow_cx = cx + self.shadow_offset[0] + extra_lift
        shadow_cy = cy + self.shadow_offset[1] + extra_lift
        _blend_filled_shape(
            frame,
            shadow_cx,
            shadow_cy,
            half,
            self.shape,
            color=(0, 0, 0),
            alpha=self.shadow_alpha,
        )

        # Draw the semi-transparent colored fill.
        fill_alpha = min(0.80, self.alpha + 0.22) if (self.is_grabbed or self.is_placed) else self.alpha
        _blend_filled_shape(frame, cx, cy, half, self.shape, self.color, fill_alpha)

        # Draw border: thick white + colored halo when grabbed, bright gold/white when placed.
        if self.is_grabbed:
            _draw_shape(frame, cx, cy, half, self.shape, (255, 255, 255), thickness=4)
            _draw_shape(frame, cx, cy, half + 5, self.shape, self.color, thickness=2)
        elif self.is_placed:
            _draw_shape(frame, cx, cy, half, self.shape, (255, 255, 255), thickness=3)
        else:
            _draw_shape(frame, cx, cy, half, self.shape, self.color, thickness=2)


class TargetZone:
    """A color-matched drop zone for one VirtualObject."""

    def __init__(
        self,
        target_id: str,
        position: tuple[float, float],
        size: int,
        color: tuple[int, int, int],
        shape: str = "square",
        alpha: float = DEFAULT_TARGET_ALPHA,
    ) -> None:
        """Initialize a target drop zone matching `target_id`."""
        self.target_id = target_id
        self.position = (float(position[0]), float(position[1]))
        self.size = size
        self.color = color
        self.shape = shape
        self.alpha = alpha
        self.is_filled = False

    def contains_object(self, obj: VirtualObject) -> bool:
        """Return True if `obj`'s center is inside this target zone."""
        tx, ty = self.position
        ox, oy = obj.position
        half = self.size / 2.0

        if self.shape == "square":
            return abs(ox - tx) <= half and abs(oy - ty) <= half
        return math.hypot(ox - tx, oy - ty) <= half

    def draw(self, frame: cv2.typing.MatLike) -> None:
        """Draw the target zone outline, faint fill, and DROP/OK label."""
        cx = int(round(self.position[0]))
        cy = int(round(self.position[1]))
        half = self.size // 2

        zone_alpha = min(0.35, self.alpha + 0.14) if self.is_filled else self.alpha
        _blend_filled_shape(frame, cx, cy, half, self.shape, self.color, zone_alpha)

        # Outer border + inner frame give target zones a distinct "slot" look.
        border_color = (255, 255, 255) if self.is_filled else self.color
        _draw_shape(frame, cx, cy, half, self.shape, border_color, thickness=3)
        _draw_shape(frame, cx, cy, max(4, half - 6), self.shape, self.color, thickness=1)

        if not self.is_filled:
            label = "DROP"
            text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            text_x = cx - text_size[0] // 2
            text_y = cy + text_size[1] // 2
            cv2.putText(
                frame,
                label,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )


def create_game_entities(
    frame_width: int,
    frame_height: int,
    object_alpha: float = DEFAULT_OBJECT_ALPHA,
    grab_scale: float = DEFAULT_GRAB_SCALE,
    shadow_offset: tuple[int, int] = DEFAULT_SHADOW_OFFSET,
    shadow_alpha: float = DEFAULT_SHADOW_ALPHA,
    target_alpha: float = DEFAULT_TARGET_ALPHA,
    target_scale: float = DEFAULT_TARGET_SCALE,
) -> tuple[list[VirtualObject], list[TargetZone]]:
    """Create 4 colorful objects across the upper area and 4 shuffled target zones below."""
    obj_size = max(56, min(frame_width, frame_height) // 8)
    target_size = int(round(obj_size * target_scale))

    specs = [
        ("blue_square", (255, 140, 60), "square"),    # Bright blue (BGR)
        ("green_circle", (80, 210, 80), "circle"),    # Vivid green (BGR)
        ("red_circle", (90, 90, 255), "circle"),      # Coral red (BGR)
        ("yellow_square", (0, 215, 255), "square"),   # Gold yellow (BGR)
    ]

    x_fractions = [0.18, 0.39, 0.61, 0.82]
    obj_y = int(frame_height * 0.34)
    target_y = int(frame_height * 0.76)

    objects = [
        VirtualObject(
            object_id=obj_id,
            position=(int(frame_width * x_frac), obj_y),
            size=obj_size,
            color=color,
            shape=shape,
            alpha=object_alpha,
            grab_scale=grab_scale,
            shadow_offset=shadow_offset,
            shadow_alpha=shadow_alpha,
        )
        for (obj_id, color, shape), x_frac in zip(specs, x_fractions)
    ]

    # Place target zones in a shuffled order so the player drags each shape across.
    target_order = [specs[3], specs[2], specs[0], specs[1]]
    targets = [
        TargetZone(
            target_id=obj_id,
            position=(int(frame_width * x_frac), target_y),
            size=target_size,
            color=color,
            shape=shape,
            alpha=target_alpha,
        )
        for (obj_id, color, shape), x_frac in zip(target_order, x_fractions)
    ]

    return objects, targets
