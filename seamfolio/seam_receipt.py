"""Original neutral swatch observations for a panel mosaic and its mount receipt."""

import numpy as np

from .colour import luminance_from_frame
from .cover import share
from .spatial import image_points, rectangle
from .values import InputError, integer, mapping, member, sequence, text_value


SEAMS = ("A_to_B", "B_to_C", "C_to_A")
PANELS = ("A", "B", "C")
CALIBRATION_MODES = ("flat", "signoff")
CALIBRATION_LIMIT = 4
TRIM_LIMIT = 1
SITE_LABELS = {
    "A_to_B": ("Panel A at A–B", "Panel B at A–B"),
    "B_to_C": ("Panel B at B–C", "Panel C at B–C"),
    "C_to_A": ("Panel C at C–A", "Panel A at C–A"),
}
MODE_TITLES = {"flat": "Flat seam", "signoff": "Signed B preserved"}
# Each seam joins (from_panel, to_panel); a panel calibration shifts the to side
# relative to the from side, so corrected = original + c_to - c_from.
SEAM_PANELS = {"A_to_B": ("A", "B"), "B_to_C": ("B", "C"), "C_to_A": ("C", "A")}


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


def seam_after_correction(seam, original, corrections):
    """Signed seam ticks after shifting each panel by its shared gray correction."""
    if original is None:
        return None
    from_panel, to_panel = SEAM_PANELS[seam]
    return int(original) + int(corrections[to_panel]) - int(corrections[from_panel])


def plan_calibration(original_ticks, mode):
    """Pick deterministic whole-tick panel corrections minimizing the largest seam.

    Panel A is fixed at zero. The signoff mode additionally forces panel B to
    zero so its signed gray level is preserved exactly.
    """
    mode = member(mode, CALIBRATION_MODES, "Calibration mode")
    b_values = (0,) if mode == "signoff" else range(-CALIBRATION_LIMIT, CALIBRATION_LIMIT + 1)
    candidates = []
    for correction_b in b_values:
        for correction_c in range(-CALIBRATION_LIMIT, CALIBRATION_LIMIT + 1):
            corrections = {"A": 0, "B": int(correction_b), "C": int(correction_c)}
            corrected = {
                seam: seam_after_correction(seam, original_ticks.get(seam), corrections)
                for seam in SEAMS
            }
            measured = [value for value in corrected.values() if value is not None]
            if not measured:
                continue
            largest = max(abs(value) for value in measured)
            # Deterministic tie-break: smallest maximum, then the smallest total
            # panel correction (the most conservative plan), then signed order.
            ranking = (largest, abs(correction_b) + abs(correction_c),
                       sum(abs(value) for value in measured), correction_b, correction_c)
            candidates.append((ranking, corrections, corrected))
    if not candidates:
        raise InputError("At least one seam needs original gray readings before a calibration can be planned.")
    ranking, corrections, corrected = min(candidates, key=lambda item: item[0])
    details = [{
        "seam": seam, "original_signed_ticks": original_ticks.get(seam),
        "corrected_signed_ticks": corrected[seam],
        "corrected_absolute_ticks": None if corrected[seam] is None else abs(corrected[seam]),
        "measured": corrected[seam] is not None,
    } for seam in SEAMS]
    return {
        "mode": mode, "mode_title": MODE_TITLES[mode], "panel_corrections": corrections,
        "correction_limits": {"min": -CALIBRATION_LIMIT, "max": CALIBRATION_LIMIT},
        "calibrated_seams": details, "largest_calibrated_seam_ticks": ranking[0],
        "measured_seams": sum(item["measured"] for item in details),
    }


def _trim_domain(plan):
    """Allowed shared trim values per panel for a mounted photo of this plan."""
    domain = {"A": (0,)}
    for panel in ("B", "C"):
        if plan["mode"] == "signoff" and panel == "B":
            domain[panel] = (0,)
        else:
            domain[panel] = tuple(range(-TRIM_LIMIT, TRIM_LIMIT + 1))
    return domain


def evaluate_mount(plan, mounted_ticks, signoff_tick, original_signoff_tick):
    """Check whether one shared per-panel trim keeps every measured seam in limit.

    The mounted photo is the already-mounted state before field adjustment.
    Panel A cannot move; every other panel moves at most one tick; the signed
    plan also freezes panel B. Missing original readings only exclude the trim
    combinations they actually disprove.
    """
    if not isinstance(plan, dict) or "panel_corrections" not in plan:
        raise InputError("Choose a saved seam finding that carries a calibration plan.")
    domain = _trim_domain(plan)
    limit = integer(plan.get("largest_calibrated_seam_ticks"), "Saved maximum seam difference", 0, 64)
    rejected, pending, feasible = [], [], []
    for trim_b in domain["B"]:
        for trim_c in domain["C"]:
            trims = {"A": 0, "B": int(trim_b), "C": int(trim_c)}
            seam_rows, disproved, unobserved = [], False, False
            for seam in SEAMS:
                residual = seam_after_correction(seam, mounted_ticks.get(seam), trims)
                observed = residual is not None
                within = observed and abs(residual) <= limit
                disproved |= observed and not within
                unobserved |= not observed
                seam_rows.append({
                    "seam": seam, "mounted_signed_ticks": mounted_ticks.get(seam),
                    "panel_trim_ticks": {panel: trims[panel] for panel in PANELS},
                    "trimmed_signed_ticks": residual,
                    "trimmed_absolute_ticks": None if residual is None else abs(residual),
                    "observed": observed, "within_saved_limit": within,
                })
            entry = {"trims": trims, "seams": seam_rows}
            (rejected if disproved else pending if unobserved else feasible).append(entry)

    if feasible:
        status, reason = "verified", "A shared trim keeps every measured seam at or below the saved maximum seam difference."
        chosen = min(feasible, key=lambda item: (
            sum(row["trimmed_absolute_ticks"] for row in item["seams"]),
            abs(item["trims"]["B"]) + abs(item["trims"]["C"]), item["trims"]["B"], item["trims"]["C"]))
    elif pending:
        status, reason = "pending", "The available original readings do not exclude every allowed trim; more mount photo evidence is required."
        chosen = min(pending, key=lambda item: (
            abs(item["trims"]["B"]) + abs(item["trims"]["C"]), item["trims"]["B"], item["trims"]["C"]))
    else:
        status, reason = "rejected", "Every allowed shared trim leaves a measured seam beyond the saved maximum seam difference."
        chosen = min(rejected, key=lambda item: (
            max(row["trimmed_absolute_ticks"] for row in item["seams"] if row["observed"]),
            abs(item["trims"]["B"]) + abs(item["trims"]["C"]), item["trims"]["B"], item["trims"]["C"]))

    # The signed-B check uses the independent mounted photo's own sign-off site.
    signoff = {
        "required": plan["mode"] == "signoff", "mounted_signoff_tick": signoff_tick,
        "original_signoff_tick": original_signoff_tick,
        "observed": signoff_tick is not None, "preserved": None,
    }
    if plan["mode"] == "signoff":
        if signoff_tick is None:
            signoff.update(preserved=False,
                           reason="The panel B sign-off swatch is unobserved on this mounted photo.")
            if status != "rejected":
                status, reason = "pending", signoff["reason"]
        else:
            preserved = signoff_tick == original_signoff_tick
            signoff.update(preserved=bool(preserved), reason=(
                "The mounted panel B sign-off still matches its signed gray tick." if preserved
                else "The mounted panel B sign-off no longer matches its signed gray tick."))
            if not preserved and status != "rejected":
                status, reason = "rejected", signoff["reason"]

    return {
        "status": status, "reason": reason, "saved_maximum_seam_ticks": limit,
        "trim_limits": {"min": -TRIM_LIMIT, "max": TRIM_LIMIT},
        "allowed_trims": {panel: list(domain[panel]) for panel in PANELS},
        "candidate_count": len(feasible) + len(pending) + len(rejected),
        "feasible_trim_count": len(feasible), "excluded_trim_count": len(rejected),
        "selected_trims": chosen["trims"], "mounted_seams": chosen["seams"], "b_signoff": signoff,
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
    mode = member(options.get("calibration_mode", "flat"), CALIBRATION_MODES, "Calibration mode")
    original_ticks = {row["seam"]: row["signed_gray_ticks"] for row in rows}
    statistics = report_parts(scope, measured, rows, signed_swatch)
    plan = None
    plan_error = None
    if mode == "signoff" and signed_swatch["gray_tick"] is None:
        plan_error = "The signed panel B swatch needs an original gray reading before the sign-off preserving plan can be used."
    if not any(value is not None for value in original_ticks.values()):
        plan_error = plan_error or "At least one seam needs original gray readings before a calibration can be planned."
    if plan_error is None:
        plan = plan_calibration(original_ticks, mode)
        statistics.update({
            "calibration_mode": plan["mode_title"],
            "panel_a_correction": plan["panel_corrections"]["A"],
            "panel_b_correction": plan["panel_corrections"]["B"],
            "panel_c_correction": plan["panel_corrections"]["C"],
            "planned_maximum_seam_ticks": plan["largest_calibrated_seam_ticks"],
        })
    else:
        statistics.update(calibration_mode=MODE_TITLES[mode], planned_maximum_seam_ticks=None)
    guide = {
        "worksheet_label": label, "bounds_xyxy": bounds, "grid": list(frame.shape),
        "orientation": frame.metadata.orientation, "source_scale_mm": frame.metadata.mm_per_pixel,
        "seam_sites": sites, "signoff_site": signoff, **scale,
        "original_seam_ticks": original_ticks, "original_signoff_tick": signed_swatch["gray_tick"],
        "calibration_mode": mode, "calibration_plan": plan, "plan_error": plan_error,
    }
    return {
        "title": "Mosaic seam ledger", "annotation": outline, "guidance": guide,
        "native_seam_readings": rows, "signoff_swatch": signed_swatch,
        "calibration_plan": plan, "plan_error": plan_error, "statistics": statistics,
        "legend": "Measures both original swatches of each seam, keeps the signed panel B swatch and plans the shared panel gray corrections.",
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
    statistics = report_parts(scope, measured, rows, signed_swatch)
    mounted_ticks = {row["seam"]: row["signed_gray_ticks"] for row in rows}
    assessment = None
    decision = None
    plan = (guide or {}).get("calibration_plan")
    if plan is not None:
        assessment = evaluate_mount(plan, mounted_ticks, signed_swatch["gray_tick"],
                                    guide.get("original_signoff_tick"))
        statistics.update(
            calibration_mode=plan["mode_title"],
            saved_maximum_seam_ticks=assessment["saved_maximum_seam_ticks"],
            feasible_shared_trims=assessment["feasible_trim_count"],
            mount_decision=assessment["status"])
        decision = {"usable": assessment["status"] == "verified",
                    "status": assessment["status"], "reason": assessment["reason"]}
    elif guide:
        decision = {"usable": False, "status": "rejected",
                    "reason": guide.get("plan_error") or "The saved seam finding carries no calibration plan for this mounted photo."}
    return {
        "title": "Mounted seam receipt", "annotation": outline,
        "native_seam_readings": rows, "signoff_swatch": signed_swatch,
        "original_reference_ticks": (guide or {}).get("original_seam_ticks"),
        "mount_assessment": assessment, "decision": decision, "statistics": statistics,
        "legend": "Reopens the saved mosaic geometry and checks shared one-tick trims against the saved maximum seam difference on this separate mount photo.",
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
