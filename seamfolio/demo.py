"""Procedural sample photos and independent acquisition footprints."""

from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image, ImageDraw

from .frame import Frame, Scene
from .seam_receipt import default_sites


WIDTH, HEIGHT = 466, 288
BOUNDS = [70, 53, 406, 224]
TRAINING_SOURCE = "seamfolio-panel-m24-v1"
TRAINING_LABEL = "M-24 · Photo panels and mounted seam observations"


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

    deltas = ((3, 1, -2), (2, -2, 2), (2, 2, -2), (0, 0, 0), (1, -3, 1))[index]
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
              "M-24 · Alternate mount photo", "M-24 · Panel stock reference",
              "M-24 · Mount photo with missing swatches")
    frames = []
    for index, name in enumerate(labels):
        native = np.ones((HEIGHT, WIDTH), dtype=bool)
        if index in (1, 2):
            native[225:230, 58 + index * 12:70 + index * 12] = False
        if index == 4:
            # Independent detector gaps cover the C swatch at the B–C seam and
            # the separately signed panel B swatch, leaving two seams readable.
            sites, signed_site = default_sites(BOUNDS)
            for cx, cy in (sites["B_to_C"][1], signed_site):
                top, left = max(0, cy - 5), max(0, cx - 5)
                native[top:min(HEIGHT, cy + 6), left:min(WIDTH, cx + 6)] = False
        scene = Scene.read({
            "name": name, "captured_at": (when + timedelta(minutes=index * 5)).isoformat(),
            "orientation": "upright", "light_mode": "reflected",
            "instrument": "M-24 reference swatch reader",
            "specimen_kind": "seam-reference" if index == 0 else "mounted-receipt" if index != 3 else "panel-stock",
            "specimen_part": "panel-field", "mm_per_pixel": .1,
            "notes": "Procedural mosaic swatches with independently marked valid detector support.",
        }, synthetic=True)
        frames.append(Frame(mock_panel(index), native, scene))
    return frames
