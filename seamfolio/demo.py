"""Procedural sample photos and independent acquisition footprints."""

from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image, ImageDraw

from .frame import Frame, Scene
from .seam_receipt import default_sites


WIDTH, HEIGHT = 466, 288
BOUNDS = [70, 53, 406, 224]
TRAINING_SOURCE = "seamfolio-panel-m24-v2"
TRAINING_LABEL = "M-24 · Photo panels and mounted seam observations"

STENCIL_CELL = 14
STENCIL_LEFT, STENCIL_TOP = 42, 36
STENCIL_COLS, STENCIL_ROWS = 12, 10
INK_TONE = np.array([28, 30, 31], dtype=float)
PAPER_TONE = np.array([236, 233, 225], dtype=float)
MID_TONE = np.array([126, 128, 127], dtype=float)
# Rows read top to bottom. "#" prints ink and "." stays paper on the original
# artwork; "?" is reserved for between-threshold, never-read renderings.
STENCIL_GRID = [
    "############",
    "#..........#",
    "#.######...#",
    "#.#....#...#",
    "#.#....#...#",
    "#.######...#",
    "######.#####",
    "#.###..#.###",
    "#.....#..###",
    "##.##.##.###",
]
STENCIL_REGISTRATION = [(3, 3), (4, 4)]
STENCIL_WINDOW = [
    STENCIL_LEFT, STENCIL_TOP,
    STENCIL_LEFT + STENCIL_COLS * STENCIL_CELL - 1,
    STENCIL_TOP + STENCIL_ROWS * STENCIL_CELL - 1,
]
# Cell where the pending spray's support mask leaves a gap (the original
# artwork itself has a complete measured footprint).
STENCIL_UNREAD_CELL = (4, 9)


def raster_stencil(spray_shift=0, spray=None, unread_gaps=()):
    """Render the corner-mark stencil window on a panel-stock sized frame."""
    panel = np.full((HEIGHT, WIDTH, 3), [150, 158, 155], dtype=float)
    x0, y0 = STENCIL_LEFT, STENCIL_TOP
    for row in range(STENCIL_ROWS):
        for col in range(STENCIL_COLS):
            source_col = col - spray_shift
            if spray is not None:
                # A registration shift slides the whole plate inside the same
                # window, so every window cell still carries a sprayed read.
                glyph = spray[row][source_col % STENCIL_COLS]
            else:
                glyph = STENCIL_GRID[row][col]
            tone = INK_TONE if glyph == "#" else MID_TONE if glyph == "?" else PAPER_TONE
            yy = slice(y0 + row * STENCIL_CELL, y0 + (row + 1) * STENCIL_CELL)
            xx = slice(x0 + col * STENCIL_CELL, x0 + (col + 1) * STENCIL_CELL)
            panel[yy, xx] = tone
    support = np.ones((HEIGHT, WIDTH), dtype=bool)
    for row, col in unread_gaps:
        yy = slice(y0 + row * STENCIL_CELL, y0 + (row + 1) * STENCIL_CELL)
        xx = slice(x0 + col * STENCIL_CELL, x0 + (col + 1) * STENCIL_CELL)
        support[yy, xx] = False
        panel[yy, xx] = MID_TONE
    return np.rint(panel.clip(0, 255)).astype(np.uint8), support


def template_grid(guidance):
    """Adopted cut grid, expressed in the same glyph language as the artwork."""
    rows = [["."] * STENCIL_COLS for _ in range(STENCIL_ROWS)]
    for row, col, state in guidance["template_cells"]:
        rows[row][col] = {"ink": "#", "paper": ".", "unread": "?"}[state]
    return ["".join(line) for line in rows]


def sprayed_grid(template, invert=None):
    rows = [list(line) for line in template]
    if invert is not None:
        row, col = invert
        rows[row][col] = "." if rows[row][col] == "#" else "#"
    return ["".join(line) for line in rows]


def stencil_frames():
    from .stencil import plan_stencil

    stamp = datetime(2026, 11, 28, 10, 0, tzinfo=timezone.utc)
    scenes = (
        ("M-24 · Corner-mark stencil original", "Original lightbox black and white artwork.", 0),
        ("M-24 · Spray sample aligned in place", "Adopted stencil sprayed with zero horizontal registration shift.", 5),
        ("M-24 · Spray sample shifted one cell left", "Same plate, registered one stencil cell to the left.", 10),
        ("M-24 · Spray sample with an unread cell", "Same spray; one support gap leaves a pending read.", 15),
        ("M-24 · Spray sample misregistered", "An inverted cell contradicts every accepted horizontal position.", 20),
    )
    original, original_support = raster_stencil()
    scene_for_grid = Scene.read({
        "name": "stencil grid plan", "captured_at": stamp.isoformat(),
        "orientation": "upright", "light_mode": "reflected",
        "instrument": "M-24 stencil bench camera", "specimen_kind": "panel-stock",
        "specimen_part": "paper-patch", "mm_per_pixel": .1, "notes": "",
    }, synthetic=True)
    left, top, right, bottom = STENCIL_WINDOW
    markers = [[left + col * STENCIL_CELL + 2, top + row * STENCIL_CELL + 2]
               for row, col in STENCIL_REGISTRATION]
    planned, _ = plan_stencil(
        Frame(original, original_support, scene_for_grid),
        {"points": [[left, top], [right, bottom]], "markers": markers, "cell_px": STENCIL_CELL},
    )
    adopted = template_grid(planned["guidance"])
    aligned, aligned_support = raster_stencil(spray=adopted)
    shifted, shifted_support = raster_stencil(spray_shift=-1, spray=adopted)
    pending, pending_support = raster_stencil(spray=adopted, unread_gaps=(STENCIL_UNREAD_CELL,))
    mismatch, mismatch_support = raster_stencil(spray=sprayed_grid(adopted, invert=(3, 6)))
    rasters = ((original, original_support), (aligned, aligned_support), (shifted, shifted_support),
               (pending, pending_support), (mismatch, mismatch_support))
    frames = []
    for index, ((rgb, support), (name, notes, minutes)) in enumerate(zip(rasters, scenes, strict=True)):
        scene = Scene.read({
            "name": name, "captured_at": (stamp + timedelta(minutes=minutes)).isoformat(),
            "orientation": "upright", "light_mode": "reflected",
            "instrument": "M-24 stencil bench camera", "specimen_kind": "panel-stock",
            "specimen_part": "paper-patch", "mm_per_pixel": .1, "notes": notes,
        }, synthetic=True)
        frames.append(Frame(rgb, support, scene))
    return frames


def mock_panel(index):
    y, x = np.indices((HEIGHT, WIDTH))
    pattern = np.full((HEIGHT, WIDTH, 3), [50, 54, 53], dtype=float)
    panels = (
        ((x > 45) & (x <= 226) & (y > 35) & (y < 255), [183, 177, 164]),
        ((x > 226) & (x < 424) & (y > 35) & (y <= 142), [160, 172, 172]),
        ((x > 226) & (x < 424) & (y > 142) & (y < 255), [149, 161, 159]),
    )
    grain = 4 * np.sin((x + y) / 21) + 2 * np.cos(x / 8) + 3 * np.cos(y / 13)
    for location, color in panels:
        pattern[location] = color + grain[location, None]
    border = ((x == 226) & (y >= 35) & (y <= 255)) | ((x >= 226) & (x <= 424) & (y == 142))
    pattern[border] = [98, 102, 98]
    dark = (x - 80) ** 2 + (y - 204) ** 2 < 80
    pattern[dark] = [64, 65, 58]
    for col, color in ((76, [53, 101, 152]), (388, [163, 91, 61]), (411, [101, 140, 114])):
        pattern[(abs(x - col) < 8) & (y >= 51) & (y <= 61)] = color

    deltas = ((3, 1, -2), (2, -2, 2), (2, 2, -2), (0, 0, 0))[index]
    sites, signoff = default_sites(BOUNDS)
    for delta, swatches in zip(deltas, sites.values()):
        for tick, (cx, cy) in zip((2, 2 + delta), swatches):
            roi = (abs(x - cx) <= 4) & (abs(y - cy) <= 4)
            pattern[roi] = 128 + 8 * tick
    px, py = signoff
    pattern[(abs(x - px) <= 4) & (abs(y - py) <= 4)] = 160
    result = Image.fromarray(np.rint(pattern.clip(0, 255)).astype(np.uint8))
    draw = ImageDraw.Draw(result)
    draw.text((94, 50), "M-24  /  SEAM REFERENCE", fill=(64, 69, 66))
    draw.text((92, 235), "MATTE SWATCH   /   ORIGINAL SUPPORT", fill=(64, 69, 66))
    return np.asarray(result)


def survey_frames():
    when = datetime(2026, 11, 28, 9, 0, tzinfo=timezone.utc)
    labels = ("M-24 · Original seam swatches", "M-24 · Mounted reference photo",
              "M-24 · Alternate mount photo", "M-24 · Panel stock reference")
    frames = []
    for index, name in enumerate(labels):
        native = np.ones((HEIGHT, WIDTH), dtype=bool)
        if index in (1, 2):
            native[225:230, 58 + index * 12:70 + index * 12] = False
        scene = Scene.read({
            "name": name, "captured_at": (when + timedelta(minutes=index * 5)).isoformat(),
            "orientation": "upright", "light_mode": "reflected",
            "instrument": "M-24 reference swatch reader",
            "specimen_kind": "seam-reference" if index == 0 else "mounted-receipt" if index < 3 else "panel-stock",
            "specimen_part": "panel-field", "mm_per_pixel": .1,
            "notes": "Procedural mosaic swatches with independently marked valid detector support.",
        }, synthetic=True)
        frames.append(Frame(mock_panel(index), native, scene))
    frames.extend(stencil_frames())
    return frames
