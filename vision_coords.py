"""Deterministic native Vision coordinate conversion.

The validated model returns normalized values in ``[0, 1000]`` and may label
them as pixels. Conversion always uses the captured image size. Offsets are
applied only from explicit transform metadata.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


NORM_MAX = 1000.0


class CoordinateError(ValueError):
    """Raised when a coordinate cannot be converted or validated."""


@dataclass(frozen=True)
class ImageTransform:
    """Maps normalized model coordinates onto desktop-global pixels."""

    image_width: int
    image_height: int
    origin_x: int
    origin_y: int
    scale_x: float
    scale_y: float
    crop_x: int = 0
    crop_y: int = 0
    crop_width: int | None = None
    crop_height: int | None = None
    monitor_name: str = ""
    monitor_x: int = 0
    monitor_y: int = 0
    monitor_width: int = 0
    monitor_height: int = 0
    coordinate_space: str = "normalized_1000"
    desktop_space: str = "desktop_global"
    reliable: bool = True
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "image_width": self.image_width,
            "image_height": self.image_height,
            "origin_x": self.origin_x,
            "origin_y": self.origin_y,
            "scale_x": self.scale_x,
            "scale_y": self.scale_y,
            "crop_x": self.crop_x,
            "crop_y": self.crop_y,
            "crop_width": self.crop_width if self.crop_width is not None else self.image_width,
            "crop_height": self.crop_height if self.crop_height is not None else self.image_height,
            "monitor_name": self.monitor_name,
            "monitor": {
                "x": self.monitor_x,
                "y": self.monitor_y,
                "width": self.monitor_width,
                "height": self.monitor_height,
            },
            "source_space": self.coordinate_space,
            "desktop_space": self.desktop_space,
            "reliable": self.reliable,
            "reason": self.reason,
        }


def normalized_to_pixel(value: float, size: int) -> int:
    """``pixel = round(normalized * size / 1000)``."""
    if size <= 0:
        raise CoordinateError("Bildgröße fehlt.")
    number = float(value)
    if number < 0 or number > NORM_MAX:
        raise CoordinateError(f"Normalisierte Koordinate außerhalb von 0..1000: {number}")
    return int(round(number * float(size) / NORM_MAX))


def convert_point(nx: float, ny: float, transform: ImageTransform) -> dict[str, int]:
    crop_w = transform.crop_width if transform.crop_width is not None else transform.image_width
    crop_h = transform.crop_height if transform.crop_height is not None else transform.image_height
    local_x = min(crop_w - 1, normalized_to_pixel(nx, crop_w))
    local_y = min(crop_h - 1, normalized_to_pixel(ny, crop_h))
    image_x = transform.crop_x + local_x
    image_y = transform.crop_y + local_y
    if image_x < 0 or image_y < 0 or image_x >= transform.image_width or image_y >= transform.image_height:
        raise CoordinateError("Punkt liegt außerhalb des Screenshots.")
    desktop_x = int(round(transform.origin_x + image_x * transform.scale_x))
    desktop_y = int(round(transform.origin_y + image_y * transform.scale_y))
    _assert_desktop_bounds(desktop_x, desktop_y, transform)
    return {
        "image_x": image_x,
        "image_y": image_y,
        "desktop_x": desktop_x,
        "desktop_y": desktop_y,
    }


def convert_box(box: list[float] | tuple[float, ...], transform: ImageTransform) -> dict[str, Any]:
    if len(box) != 4:
        raise CoordinateError("Bounding Box braucht vier Werte.")
    x1, y1, x2, y2 = (float(item) for item in box)
    if x2 < x1 or y2 < y1:
        raise CoordinateError("Bounding Box ist invertiert.")
    start = convert_point(x1, y1, transform)
    end = convert_point(x2, y2, transform)
    center_x = int(round((start["desktop_x"] + end["desktop_x"]) / 2))
    center_y = int(round((start["desktop_y"] + end["desktop_y"]) / 2))
    _assert_desktop_bounds(center_x, center_y, transform)
    return {
        "normalized": [x1, y1, x2, y2],
        "image": [start["image_x"], start["image_y"], end["image_x"], end["image_y"]],
        "desktop": [start["desktop_x"], start["desktop_y"], end["desktop_x"], end["desktop_y"]],
        "center": {"x": center_x, "y": center_y},
    }


def point_in_box(x: float, y: float, box: list[float] | tuple[float, ...], *, margin: float = 0) -> bool:
    x1, y1, x2, y2 = (float(item) for item in box)
    return (x1 - margin) <= x <= (x2 + margin) and (y1 - margin) <= y <= (y2 + margin)


def build_transform(
    *,
    image_width: int,
    image_height: int,
    monitors: list[dict[str, Any]],
    crop: dict[str, int] | None = None,
    capture_width: int | None = None,
    capture_height: int | None = None,
    origin_x: int | None = None,
    origin_y: int | None = None,
    monitor_name: str = "",
) -> ImageTransform:
    """Build an explicit transform. Unknown offsets stay unreliable."""
    if image_width <= 0 or image_height <= 0:
        raise CoordinateError("Screenshot-Größe fehlt.")
    crop_x = int((crop or {}).get("x") or 0)
    crop_y = int((crop or {}).get("y") or 0)
    crop_w = int((crop or {}).get("width") or image_width)
    crop_h = int((crop or {}).get("height") or image_height)
    if crop_x < 0 or crop_y < 0 or crop_w <= 0 or crop_h <= 0:
        raise CoordinateError("Ungültiger Bildausschnitt.")
    if crop_x + crop_w > image_width or crop_y + crop_h > image_height:
        raise CoordinateError("Bildausschnitt liegt außerhalb des Screenshots.")

    matched = _match_monitor(
        monitors,
        capture_width or image_width,
        capture_height or image_height,
        monitor_name=monitor_name,
        origin_x=origin_x,
        origin_y=origin_y,
    )
    if matched is None:
        return ImageTransform(
            image_width=image_width,
            image_height=image_height,
            origin_x=0,
            origin_y=0,
            scale_x=1.0,
            scale_y=1.0,
            crop_x=crop_x,
            crop_y=crop_y,
            crop_width=crop_w,
            crop_height=crop_h,
            reliable=False,
            reason="Monitor-Ursprung ist nicht eindeutig. Es wird kein Klickpunkt abgeleitet.",
        )

    cap_w = int(capture_width or image_width)
    cap_h = int(capture_height or image_height)
    mon_w = int(matched["width"])
    mon_h = int(matched["height"])
    # Screenshot pixels map onto the captured monitor rectangle. A size mismatch
    # is scaling, not a guessed offset.
    scale_x = float(mon_w) / float(cap_w)
    scale_y = float(mon_h) / float(cap_h)
    reliable = True
    reason = ""
    if abs(scale_x - 1.0) > 0.02 or abs(scale_y - 1.0) > 0.02:
        reason = "Screenshot ist gegenüber dem Monitor skaliert."
    return ImageTransform(
        image_width=image_width,
        image_height=image_height,
        origin_x=int(matched["x"]),
        origin_y=int(matched["y"]),
        scale_x=scale_x,
        scale_y=scale_y,
        crop_x=crop_x,
        crop_y=crop_y,
        crop_width=crop_w,
        crop_height=crop_h,
        monitor_name=str(matched.get("name") or ""),
        monitor_x=int(matched["x"]),
        monitor_y=int(matched["y"]),
        monitor_width=mon_w,
        monitor_height=mon_h,
        reliable=reliable,
        reason=reason,
    )


def _match_monitor(
    monitors: list[dict[str, Any]],
    width: int,
    height: int,
    *,
    monitor_name: str,
    origin_x: int | None,
    origin_y: int | None,
) -> dict[str, Any] | None:
    if origin_x is not None and origin_y is not None:
        for monitor in monitors:
            if int(monitor.get("x", -1)) == int(origin_x) and int(monitor.get("y", -1)) == int(origin_y):
                return monitor
        return None
    named = [item for item in monitors if monitor_name and str(item.get("name") or "") == monitor_name]
    pool = named or list(monitors)
    exact = [
        item
        for item in pool
        if int(item.get("width") or 0) == width and int(item.get("height") or 0) == height
    ]
    if len(exact) == 1:
        return exact[0]
    if len(monitors) == 1 and not exact:
        # One monitor, but the capture size differs: scaling is explicit only when
        # the caller already identified that monitor.
        if monitor_name or origin_x is not None:
            return monitors[0]
    return None


def _assert_desktop_bounds(x: int, y: int, transform: ImageTransform) -> None:
    if not transform.reliable:
        raise CoordinateError(transform.reason or "Koordinaten sind nicht zuverlässig.")
    if transform.monitor_width <= 0 or transform.monitor_height <= 0:
        raise CoordinateError("Monitorgrenzen fehlen.")
    left = transform.monitor_x
    top = transform.monitor_y
    right = transform.monitor_x + transform.monitor_width
    bottom = transform.monitor_y + transform.monitor_height
    if x < left or y < top or x > right or y > bottom:
        raise CoordinateError(f"Punkt {x},{y} liegt außerhalb des Monitors.")
