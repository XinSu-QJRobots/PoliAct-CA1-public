"""Canonical RGB annotation and contact-sheet rendering helpers for offline diagnostics."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw

_PALETTE: tuple[tuple[int, int, int], ...] = (
    (230, 57, 70),
    (29, 132, 240),
    (42, 157, 143),
    (233, 196, 106),
    (155, 93, 229),
    (244, 162, 97),
    (0, 180, 216),
    (241, 91, 181),
)


def to_pil(image: Image.Image | np.ndarray) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr).convert("RGB")


def annotate_candidates(
    rgb: Image.Image | np.ndarray,
    items: Sequence[dict[str, Any]],
    *,
    width: int = 2,
) -> Image.Image:
    """Draw indexed candidate bounding boxes and points onto a copy of an RGB frame."""
    canvas = to_pil(rgb).copy()
    draw = ImageDraw.Draw(canvas)
    img_w, img_h = canvas.size
    for idx, item in enumerate(items or ()):
        color = _PALETTE[idx % len(_PALETTE)]
        tag = str(item.get("label", f"#{idx}"))
        box = item.get("bbox")
        anchor_x, anchor_y = 2, 2
        if box is not None and len(box) == 4:
            x0, y0, x1, y1 = [int(round(float(v))) for v in box]
            x0, x1 = max(0, min(img_w - 1, x0)), max(0, min(img_w - 1, x1))
            y0, y1 = max(0, min(img_h - 1, y0)), max(0, min(img_h - 1, y1))
            if x1 > x0 and y1 > y0:
                draw.rectangle([x0, y0, x1, y1], outline=color, width=max(1, int(width)))
                anchor_x, anchor_y = x0, max(0, y0 - 14)
        point = item.get("point")
        if point is not None and len(point) == 2:
            u, v = int(round(float(point[0]))), int(round(float(point[1])))
            r = 4
            draw.ellipse([u - r, v - r, u + r, v + r], outline=color, width=max(1, int(width)))
            if box is None:
                anchor_x, anchor_y = max(0, u + 5), max(0, v - 12)
        badge_w = max(18, 6 * len(tag) + 6)
        badge_h = 13
        bx0 = max(0, min(img_w - badge_w - 1, anchor_x))
        by0 = max(0, min(img_h - badge_h - 1, anchor_y))
        draw.rectangle([bx0, by0, bx0 + badge_w, by0 + badge_h], fill=color)
        draw.text((bx0 + 3, by0 + 1), tag, fill=(255, 255, 255))
    return canvas


def build_filmstrip(
    frames: Sequence[Any],
    *,
    view: str = "front",
    columns: int = 4,
    tile: int = 320,
    crop_box: tuple[int, int, int, int] | None = None,
    overlays_by_frame: dict[int, list[dict[str, Any]]] | None = None,
) -> Image.Image:
    """Build an indexed RGB contact sheet from Observation frames for temporal inspection."""
    if not frames:
        raise ValueError("Filmstrip requires at least one frame")
    cols = max(1, int(columns))
    tile = max(64, int(tile))
    rows = (len(frames) + cols - 1) // cols
    header_h = 22
    sheet = Image.new("RGB", (cols * tile, rows * (tile + header_h)), (238, 238, 238))
    draw = ImageDraw.Draw(sheet)
    overlays = overlays_by_frame or {}
    for i, obs in enumerate(frames):
        if view not in obs.cameras:
            raise ValueError(f"Camera view {view!r} unavailable in frame {obs.ref.index}")
        img = to_pil(obs.cameras[view].rgb)
        if obs.ref.index in overlays:
            img = annotate_candidates(img, overlays[obs.ref.index])
        if crop_box is not None:
            x0, y0, x1, y1 = [int(v) for v in crop_box]
            img = img.crop((x0, y0, x1, y1))
        img = img.resize((tile, tile), Image.Resampling.BILINEAR)
        x = (i % cols) * tile
        y = (i // cols) * (tile + header_h)
        sheet.paste(img, (x, y + header_h))
        caption = f"{obs.ref.phase[:4]} f{obs.ref.index} s{obs.ref.step} t={obs.ref.time_s:.2f}s"
        draw.text((x + 4, y + 4), caption, fill=(15, 15, 15))
    return sheet
