"""Original neutral swatch observations for a panel mosaic and its mount receipt."""

import numpy as np

from .colour import luminance_from_frame
from .cover import share
from .spatial import image_points, rectangle
from .values import InputError, integer, mapping, sequence, text_value


SEAMS = ("A_to_B", "B_to_C", "C_to_A")
SITE_LABELS = {
    "A_to_B": ("Panel A at A–B", "Panel B at A–B"),
    "B_to_C": ("Panel B at B–C", "Panel C at B–C"),
    "C_to_A": ("Panel C at C–A", "Panel A at C–A"),
}


def box_for(frame, options):
    height, width = frame.shape
    bounds = options.get("points") or [[width * .17, height * .18], [width * .83, height * .82]]
    ys, xs = rectangle(bounds, frame.shape)
    return [int(xs.start), int(ys.start), int(xs.stop) - 1, int(ys.stop) - 1]


def box_members(shape, bounds):
    left, top, right, bottom = bounds
    mask = np.zeros(shape, dtype=bool)
    mask[top:bottom + 1, left:right + 1] = True
    polygon = [[left, top], [right, top], [right, bottom], [left, bottom]]
    return mask, polygon


def checked_box(frame, raw):
    left, top, right, bottom = sequence(raw, "Saved detector bounds", 4, 4)
    height, width = frame.shape
    left = integer(left, "Original left", 0, width - 1)
    top = integer(top, "Original top", 0, height - 1)
    right = integer(right, "Original right", left, width - 1)
    bottom = integer(bottom, "Original bottom", top, height - 1)
    return [left, top, right, bottom]


def same_grid(current, reference):
    if current.shape != reference.shape or current.metadata.orientation != reference.metadata.orientation:
        raise InputError("Use the same panel detector raster and orientation.")
    if abs(current.metadata.mm_per_pixel / reference.metadata.mm_per_pixel - 1) > .005:
        raise InputError("Use the same calibrated detector spacing in both panel captures.")


def scope_planes(frame, bounds):
    scope, outline = box_members(frame.shape, bounds)
    light, valid = luminance_from_frame(frame)
    return scope, outline, light, scope & valid


def coverage(scope, observed):
    return {
        "window_pixels": int(scope.sum()),
        "observed_pixels": int(observed.sum()),
        "original_coverage": share(observed.sum(), scope.sum()),
    }


def native_pixel(frame, light, x, y):
    valid = bool(frame.valid[y, x])
    return {
        "x": x,
        "y": y,
        "original": valid,
        "rgb": frame.rgb[y, x].astype(int).tolist() if valid else None,
        "linear_light": float(light[y, x]) if valid else None,
    }


def default_sites(bounds):
    left, top, right, bottom = bounds

    def at(x, y):
        return [round(left + (right - left) * x), round(top + (bottom - top) * y)]

    return {
        "A_to_B": [at(.18, .22), at(.65, .22)],
        "B_to_C": [at(.77, .42), at(.77, .62)],
        "C_to_A": [at(.69, .73), at(.21, .73)],
    }, at(.82, .15)


def checked_sites(frame, bounds, raw, requested_signoff):
    pairs, builtin_signoff = default_sites(bounds)
    plan = mapping(raw if raw is not None else pairs, "Original seam swatch pairs")
    if set(plan) != set(SEAMS):
        raise InputError("Provide all three named seam swatch pairs.")
    sites = {}
    for seam in SEAMS:
        points = image_points(plan[seam], frame.shape, f"{seam} swatches", 2, 2)
        sites[seam] = np.rint(points).astype(int).tolist()
    signoff = image_points([requested_signoff if requested_signoff is not None else builtin_signoff],
                           frame.shape, "Panel B sign-off swatch", 1, 1)
    signed_site = np.rint(signoff[0]).astype(int).tolist()
    all_points = [point for pair in sites.values() for point in pair] + [signed_site]
    if len({tuple(point) for point in all_points}) != len(all_points):
        raise InputError("Choose distinct original swatch locations.")
    left, top, right, bottom = bounds
    if not all(left <= x <= right and top <= y <= bottom for x, y in all_points):
        raise InputError("Keep each original swatch in the registered window.")
    return sites, signed_site


def calibration(options):
    return {
        "gray_zero": integer(options.get("gray_zero", 128), "Gray zero code", 1, 254),
        "gray_step": integer(options.get("gray_step", 8), "Codes per gray tick", 2, 64),
        "neutral_spread": integer(options.get("neutral_spread", 4), "Gray swatch channel spread", 0, 20),
    }


def sample(frame, light, point, label, scale):
    reading = native_pixel(frame, light, *point)
    reading["site"] = label
    color = reading["rgb"]
    if color is None:
        return {**reading, "status": "unobserved", "gray_tick": None}
    if min(color) == 0 or max(color) == 255 or max(color) - min(color) > scale["neutral_spread"]:
        return {**reading, "status": "not a neutral swatch", "gray_tick": None}
    exact = (sum(color) / 3 - scale["gray_zero"]) / scale["gray_step"]
    tick = round(exact)
    if abs(exact - tick) > .25:
        return {**reading, "status": "between scale ticks", "gray_tick": None}
    return {**reading, "status": "measured", "gray_tick": tick}


def seam_readings(frame, light, sites, signoff, scale):
    rows = []
    for seam in SEAMS:
        first, second = [sample(frame, light, point, label, scale)
                         for point, label in zip(sites[seam], SITE_LABELS[seam])]
        signed = None
        if first["gray_tick"] is not None and second["gray_tick"] is not None:
            signed = second["gray_tick"] - first["gray_tick"]
        rows.append({
            "seam": seam, "from_swatch": first, "to_swatch": second,
            "signed_gray_ticks": signed, "absolute_gray_ticks": None if signed is None else abs(signed),
        })
    return rows, sample(frame, light, signoff, "Panel B sign-off", scale)


def report_parts(scope, measured, rows, signoff):
    complete = [row["signed_gray_ticks"] for row in rows if row["signed_gray_ticks"] is not None]
    return {
        **coverage(scope, measured),
        "seams_read": len(complete),
        "absolute_seam_ticks": sum(abs(delta) for delta in complete),
        "largest_seam_ticks": max(map(abs, complete), default=None),
        "signed_loop_ticks": sum(complete) if len(complete) == len(SEAMS) else None,
        "signoff_swatch_read": signoff["gray_tick"] is not None,
    }


def measurement_planes(measured, light, scope, rows, signoff):
    selection = np.zeros(scope.shape, dtype=bool)
    readings = [row[side] for row in rows for side in ("from_swatch", "to_swatch")] + [signoff]
    for reading in readings:
        if reading["gray_tick"] is not None:
            selection[reading["y"], reading["x"]] = True
    return {
        "main": np.where(measured, light, np.nan),
        "support": measured,
        "selection": selection,
        "uncertain": scope & ~measured,
    }


def seam_ledger(frame, options):
    bounds = box_for(frame, options)
    scope, outline, light, measured = scope_planes(frame, bounds)
    sites, signoff = checked_sites(frame, bounds, options.get("seam_sites"), options.get("signoff_site"))
    scale = calibration(options)
    rows, signed_swatch = seam_readings(frame, light, sites, signoff, scale)
    label = text_value(options.get("worksheet_label", "Mosaic reference"), "Mount note", 60)
    guide = {
        "worksheet_label": label, "bounds_xyxy": bounds, "grid": list(frame.shape),
        "orientation": frame.metadata.orientation, "source_scale_mm": frame.metadata.mm_per_pixel,
        "seam_sites": sites, "signoff_site": signoff, **scale,
        "original_seam_ticks": {row["seam"]: row["signed_gray_ticks"] for row in rows},
        "original_signoff_tick": signed_swatch["gray_tick"],
    }
    return {
        "title": "Mosaic seam ledger", "annotation": outline, "guidance": guide,
        "native_seam_readings": rows, "signoff_swatch": signed_swatch,
        "statistics": report_parts(scope, measured, rows, signed_swatch),
        "legend": "Measures both original swatches of each seam and preserves the separately signed panel swatch.",
    }, measurement_planes(measured, light, scope, rows, signed_swatch)


def mounted_receipt(frame, options):
    guide = options.get("seam_finding")
    if guide:
        if guide.get("grid") != list(frame.shape) or guide.get("orientation") != frame.metadata.orientation:
            raise InputError("Use the same original detector grid as this saved mosaic.")
        if abs(float(guide.get("source_scale_mm", 0)) / frame.metadata.mm_per_pixel - 1) > .005:
            raise InputError("Use the gray chart's recorded detector spacing.")
    bounds = checked_box(frame, guide["bounds_xyxy"]) if guide else box_for(frame, options)
    scope, outline, light, measured = scope_planes(frame, bounds)
    config = guide or options
    sites, signoff = checked_sites(frame, bounds, config.get("seam_sites"), config.get("signoff_site"))
    rows, signed_swatch = seam_readings(frame, light, sites, signoff, calibration(config))
    return {
        "title": "Mounted seam receipt", "annotation": outline,
        "native_seam_readings": rows, "signoff_swatch": signed_swatch,
        "original_reference_ticks": (guide or {}).get("original_seam_ticks"),
        "statistics": report_parts(scope, measured, rows, signed_swatch),
        "legend": "Reopens the saved mosaic geometry and measures the seam swatches on this separate mount photo.",
    }, measurement_planes(measured, light, scope, rows, signed_swatch)


def native_gray_row(frame, options):
    left, top, right, bottom = box_for(frame, options)
    y = integer(options.get("row", (top + bottom) // 2), "Original gray row", top, bottom)
    scope, outline, light, measured = scope_planes(frame, [left, y, right, y])
    scale = calibration(options)
    return {
        "title": "Native gray sample row",
        "annotation": outline,
        "statistics": coverage(scope, measured),
        "profile": [sample(frame, light, [x, y], "Row pixel", scale) for x in range(left, right + 1)],
        "legend": "Shows true detector values, calibrated neutral readings and original missing support along one row.",
    }, {"main": np.where(measured, light, np.nan),
        "support": measured, "selection": measured, "uncertain": scope & ~measured}
