"""Stateless visual overlay and filmstrip renderer for single- and multi-tracker entities."""
from __future__ import annotations

from typing import Any, Sequence
import numpy as np
from PIL import Image, ImageDraw

OVERLAY_PALETTE = (
    (230, 57, 70),
    (42, 157, 143),
    (233, 196, 106),
    (69, 123, 157),
    (244, 162, 97),
    (155, 93, 229),
    (0, 187, 249),
    (138, 201, 38),
)
BOX_OUTLINE_PX = 2
CHAR_WIDTH_PX = 6
TAG_HEIGHT_PX = 12
TITLE_PAD_PX = 10
TITLE_HEIGHT_PX = 14
STRIP_HEADER_PX = 18
CAPTION_MAX_CHARS = 40
DEFAULT_TILE_PX = 256
TITLE_BG_RGB = (20, 20, 20)
SHEET_BG_RGB = (24, 24, 24)
HEADER_BG_RGB = (36, 36, 36)
CAPTION_FG_RGB = (240, 240, 240)
WHITE_RGB = (255, 255, 255)


def _to_pil(image: Any) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB").copy()
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr).convert("RGB")


def render_tracks(rgb: Any, items: Sequence[Any], *, title: str | None = None) -> Image.Image:
    """Draw deterministic track_id/label overlays onto an RGB frame."""
    img = _to_pil(rgb)
    draw = ImageDraw.Draw(img)
    w, h = img.size
    for idx, item in enumerate(items):
        if isinstance(item, dict):
            box = item.get("bbox")
            tid = str(item.get("track_id", idx))
            lbl = str(item.get("label", item.get("track_id", idx)))
        else:
            box = next(iter(getattr(item, "views", {}).values()), None)
            tid = str(getattr(item, "qualified_id", getattr(item, "track_id", idx)))
            lbl = str(getattr(item, "label", idx))
        if not box or len(box) != 4:
            continue
        x0, y0, x1, y1 = [int(v) for v in box]
        x0, x1 = max(0, min(w - 1, x0)), max(0, min(w - 1, x1))
        y0, y1 = max(0, min(h - 1, y0)), max(0, min(h - 1, y1))
        color = OVERLAY_PALETTE[idx % len(OVERLAY_PALETTE)]
        draw.rectangle((x0, y0, x1, y1), outline=color, width=BOX_OUTLINE_PX)
        tag = tid if lbl == tid else f"{tid}:{lbl}"
        ty = max(0, y0 - TAG_HEIGHT_PX)
        draw.rectangle(
            (x0, ty, min(w - 1, x0 + CHAR_WIDTH_PX * len(tag) + CHAR_WIDTH_PX), min(h - 1, ty + TAG_HEIGHT_PX)),
            fill=color,
        )
        draw.text((x0 + 3, ty + 1), tag, fill=WHITE_RGB)
    if title:
        draw.rectangle((0, 0, min(w, CHAR_WIDTH_PX * len(title) + TITLE_PAD_PX), TITLE_HEIGHT_PX), fill=TITLE_BG_RGB)
        draw.text((4, 2), title, fill=WHITE_RGB)
    return img


def compose_strip(frames: Sequence[tuple[str, Any]], *, tile_size: int = DEFAULT_TILE_PX, cols: int | None = None) -> Image.Image:
    """Compose labeled frames into a clean horizontal or grid contact sheet."""
    if not frames:
        raise ValueError("compose_strip requires at least one frame")
    columns = max(1, min(len(frames), cols if cols is not None else len(frames)))
    rows = (len(frames) + columns - 1) // columns
    tiles, max_h = [], 1
    for caption, raw in frames:
        im = _to_pil(raw)
        new_h = max(1, int(round(im.height * (tile_size / max(1, im.width)))))
        tiles.append((str(caption), im.resize((tile_size, new_h), Image.Resampling.BILINEAR)))
        max_h = max(max_h, new_h)
    sheet = Image.new("RGB", (columns * tile_size, rows * (max_h + STRIP_HEADER_PX)), SHEET_BG_RGB)
    draw = ImageDraw.Draw(sheet)
    for i, (caption, tile) in enumerate(tiles):
        r, c = divmod(i, columns)
        ox, oy = c * tile_size, r * (max_h + STRIP_HEADER_PX)
        draw.rectangle((ox, oy, ox + tile_size, oy + STRIP_HEADER_PX), fill=HEADER_BG_RGB)
        draw.text((ox + 4, oy + 3), caption[:CAPTION_MAX_CHARS], fill=CAPTION_FG_RGB)
        sheet.paste(tile, (ox, oy + STRIP_HEADER_PX))
    return sheet
