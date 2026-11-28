"""Cuttable paper stencil planning and same-grid spray registration checks.

The original lightbox artwork is read on a cell grid inside the framed panel
stock window: measured dark cells are openings that pass ink, measured light
cells are paper that stays on the sheet, and cells without enough measured
support are never treated as real readings. A physical stencil only holds
together when every kept-paper cell reaches the frame border through
up/down/left/right paper neighbours; diagonal corner contact is not enough.
"""

from heapq import heappop, heappush

import numpy as np

from .colour import luminance_from_frame
from .seam_receipt import box_for, checked_box
from .spatial import image_points
from .values import InputError, integer, rounded, value_range

INK = 1
PAPER = 0
UNREAD = -1
_STATE_NAMES = {INK: "ink", PAPER: "paper", UNREAD: "unread"}
_SHIFTS = (0, -1, 1)
_MAX_GRID_CELLS = 3200


def _step(options):
    return integer(options.get("cell_px", 14), "Width of each stencil cell", 3, 120)


def _thresholds(options):
    dark = value_range(options.get("dark_floor", .23), "Original black-cell light ceiling", 0., 1.)
    light = value_range(options.get("paper_light_floor", .48), "Original white-cell light floor", 0., 1.)
    if dark >= light:
        raise InputError("The black-cell ceiling must stay below the white-cell floor.")
    minimum = value_range(options.get("cell_min_support", .75), "Minimum measured cell support", .02, 1.)
    return dark, light, minimum


def _window_bounds(frame, options, guide=None):
    if guide is not None:
        return checked_box(frame, guide["bounds_xyxy"])
    return box_for(frame, options)


def build_cell_grid(frame, bounds, step, dark_floor, light_floor, min_support):
    """Read each window cell from actual supported pixels; never invent reads."""
    left, top, right, bottom = bounds
    lux, valid = luminance_from_frame(frame)
    width = right - left + 1
    height = bottom - top + 1
    ncols = int(np.ceil(width / step))
    nrows = int(np.ceil(height / step))
    cells = {}
    for row in range(nrows):
        y0 = top + row * step
        y1 = min(y0 + step, bottom + 1)
        for col in range(ncols):
            x0 = left + col * step
            x1 = min(x0 + step, right + 1)
            patch = np.s_[y0:y1, x0:x1]
            requested = int((y1 - y0) * (x1 - x0))
            measured = int(valid[patch].sum())
            coverage = measured / requested if requested else 0.0
            record = {
                "row": row, "col": col, "x0": x0, "y0": y0, "x1": x1 - 1, "y1": y1 - 1,
                "pixel_x": x0, "pixel_y": y0, "measured_pixels": measured,
                "coverage": rounded(coverage, 5), "state": UNREAD, "median_light": None,
                "unread_reason": None,
            }
            if coverage < min_support:
                record["unread_reason"] = "insufficient measured support"
            else:
                median = float(np.median(lux[patch][valid[patch]]))
                record["median_light"] = rounded(median, 5)
                if median <= dark_floor:
                    record["state"] = INK
                elif median >= light_floor:
                    record["state"] = PAPER
                else:
                    record["unread_reason"] = "between the black and white thresholds"
            cells[(row, col)] = record
    return cells, nrows, ncols


def _marker_cell(mark, bounds, step, nrows, ncols):
    x, y = int(round(mark[0])), int(round(mark[1]))
    left, top, right, bottom = bounds
    if not (left <= x <= right and top <= y <= bottom):
        raise InputError("Keep each registration white dot inside the framed stencil window.")
    row = min((y - top) // step, nrows - 1)
    col = min((x - left) // step, ncols - 1)
    return int(row), int(col)


def _neighbours(row, col, nrows, ncols):
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        yy, xx = row + dy, col + dx
        if 0 <= yy < nrows and 0 <= xx < ncols:
            yield yy, xx


def _flood(state, seeds, nrows, ncols, cross_ink=False):
    walkable = (lambda value: True) if cross_ink else (lambda value: value != INK)
    seen = set(seeds)
    queue = list(seeds)
    reaches_border = False
    while queue:
        row, col = queue.pop()
        if row in (0, nrows - 1) or col in (0, ncols - 1):
            reaches_border = True
        for nxt in _neighbours(row, col, nrows, ncols):
            if nxt not in seen and walkable(state[nxt]):
                seen.add(nxt)
                queue.append(nxt)
    return seen, reaches_border


def _paper_components(state, nrows, ncols):
    """4-connected non-ink components; diagonal corner contact never joins them."""
    unseen = {position for position, value in state.items() if value != INK}
    components = []
    while unseen:
        seed = unseen.pop()
        seen, reaches_border = _flood(state, [seed], nrows, ncols)
        unseen -= seen
        components.append((seen, reaches_border))
    return components


def _enclosed_paper_islands(state, nrows, ncols):
    islands = []
    for component, reaches_border in _paper_components(state, nrows, ncols):
        observed_paper = sorted(position for position in component if state[position] == PAPER)
        if observed_paper and not reaches_border:
            islands.append((component, observed_paper))
    return islands


def _shortest_bridge(state, island, nrows, ncols):
    """Cheapest 4-neighbour route from an island to the border.

    Crossing an original ink cell costs one edit; paper and unread cells cost
    nothing. Lexicographic heap ordering makes the route reproducible.
    """
    distances = {position: 0 for position in island}
    previous = {}
    heap = [(0, row, col) for row, col in island]
    heap.sort()
    goal = None
    while heap:
        cost, row, col = heappop(heap)
        if cost != distances.get((row, col)):
            continue
        if row in (0, nrows - 1) or col in (0, ncols - 1):
            goal = (row, col)
            break
        for nxt in _neighbours(row, col, nrows, ncols):
            step_cost = 1 if state[nxt] == INK else 0
            offered = cost + step_cost
            if offered < distances.get(nxt, np.inf):
                distances[nxt] = offered
                previous[nxt] = (row, col)
                heappush(heap, (offered, nxt[0], nxt[1]))
    if goal is None:
        return [], []
    route = [goal]
    while route[-1] in previous:
        route.append(previous[route[-1]])
    route.reverse()
    edits = [position for position in route if state[position] == INK]
    return route, edits


def _is_enclosed(state, seed, nrows, ncols):
    _, reaches_border = _flood(state, [seed], nrows, ncols)
    return not reaches_border


def _paint(shape, records, positions):
    plane = np.zeros(shape, dtype=bool)
    for position in positions:
        record = records[position]
        plane[record["y0"]:record["y1"] + 1, record["x0"]:record["x1"] + 1] = True
    return plane


def plan_stencil(frame, options):
    bounds = _window_bounds(frame, options)
    step = _step(options)
    dark_floor, light_floor, min_support = _thresholds(options)
    cells, nrows, ncols = build_cell_grid(frame, bounds, step, dark_floor, light_floor, min_support)
    if nrows * ncols > _MAX_GRID_CELLS:
        raise InputError("Use larger stencil cells to keep the cut grid within 3200 cells.")

    markers = image_points(options.get("markers"), frame.shape, "Registration white dots", 2, 2)
    registration = []
    for mark in markers:
        position = _marker_cell(mark, bounds, step, nrows, ncols)
        if cells[position]["state"] != PAPER:
            raise InputError("Each registration white dot must land on a measured white (paper) cell.")
        if position in registration:
            raise InputError("Choose two different registration white dots.")
        registration.append(position)
    registration_set = set(registration)

    original_state = {position: record["state"] for position, record in cells.items()}
    state = dict(original_state)
    changes = []

    def apply_edit(position, kind, reason):
        if kind == "ink_to_paper_bridge":
            state[position] = PAPER
        else:
            state[position] = INK
        record = cells[position]
        changes.append({
            "cell_row": position[0], "cell_col": position[1],
            "pixel_x": record["pixel_x"], "pixel_y": record["pixel_y"],
            "bounds_xyxy": [record["x0"], record["y0"], record["x1"], record["y1"]],
            "original_read": _STATE_NAMES[original_state[position]],
            "template_state": _STATE_NAMES[state[position]], "change": kind, "reason": reason,
        })

    # Snapshot the originally enclosed eyes and their paper cells before edits.
    original_eyes = [
        {"paper": list(observed), "registration": bool(registration_set & set(observed))}
        for _, observed in _enclosed_paper_islands(original_state, nrows, ncols)
    ]

    def resolve_once():
        islands = _enclosed_paper_islands(state, nrows, ncols)
        if not islands:
            return False
        guarded = [item for item in islands if registration_set & set(item[1])]
        guarded.sort(key=lambda item: item[1][0])
        chosen_component, chosen_paper = guarded[0] if guarded else sorted(islands, key=lambda item: item[1][0])[0]
        has_guard = bool(registration_set & set(chosen_paper))
        route, bridge_edits = _shortest_bridge(state, chosen_component, nrows, ncols)
        if not route:
            raise InputError("No four-neighbour paper route can reach the frame border from this sheet.")
        bridge_state = dict(state)
        for position in bridge_edits:
            bridge_state[position] = PAPER
        seed = next(iter(chosen_paper))
        bridge_opens_ring = not _is_enclosed(bridge_state, seed, nrows, ncols)
        cut_edits = [position for position in chosen_paper if state[position] == PAPER]

        # Primary key: total harm to the two protected features (one opened ink
        # ring plus zero inked eyes for a bridge, versus zero rings and one
        # inked white eye for a cut). The option that does not add more harm to
        # the other feature wins regardless of cell count. Secondary key is the
        # number of changed cells, so one-cell bridges beat many-cell cuts. The
        # final key prefers keeping the ring when the two plans tie on both.
        bridge_harm = (1 if bridge_opens_ring else 0) + 0
        cut_harm = 0 + 1
        bridge_score = (bridge_harm, len(bridge_edits), 1 if bridge_opens_ring else 0)
        cut_score = (cut_harm, len(cut_edits), 0)
        use_bridge = has_guard or bridge_score < cut_score
        if use_bridge:
            reason = "paper bridge to the frame border"
            if has_guard:
                reason = "paper bridge holding a registration white dot to the frame border"
            for position in bridge_edits:
                apply_edit(position, "ink_to_paper_bridge", reason)
        else:
            for position in cut_edits:
                apply_edit(position, "paper_to_ink_cut", "cut loose enclosed white eye so the ink ring stays coherent")
        return True

    while resolve_once():
        pass

    # Final physical audit against the adopted template.
    _, all_reach_border = _flood(
        state, [position for position, value in state.items() if value == PAPER], nrows, ncols
    )
    detached_paper = [
        sorted(component) for component, reaches in _paper_components(state, nrows, ncols)
        if not reaches and any(state[position] == PAPER for position in component)
    ]
    unread_enclosed = [
        sorted(component) for component, reaches in _paper_components(state, nrows, ncols)
        if not reaches and all(state[position] != PAPER for position in component)
    ]

    bridge_changes = [change for change in changes if change["change"] == "ink_to_paper_bridge"]
    cut_changes = [change for change in changes if change["change"] == "paper_to_ink_cut"]
    for change in changes:
        change["registration_dot"] = (change["cell_row"], change["cell_col"]) in registration_set

    eye_audit = []
    rings_broken = 0
    eyes_inked = 0
    bridge_positions = {(change["cell_row"], change["cell_col"]) for change in bridge_changes}
    cut_positions = {(change["cell_row"], change["cell_col"]) for change in cut_changes}
    for index, eye in enumerate(original_eyes, start=1):
        paper_cells = eye["paper"]
        inked = [position for position in paper_cells if state[position] == INK]
        if len(inked) == len(paper_cells):
            outcome = "white eye inked"
            eyes_inked += 1
            gaps = sorted(cut_positions & set(paper_cells))
        elif _is_enclosed(state, paper_cells[0], nrows, ncols):
            outcome = "white eye retained and ink ring closed"
            gaps = []
        else:
            outcome = "white eye retained and ink ring opened by a paper bridge"
            rings_broken += 1
            # Attribute only the bridge cell whose removal re-closes this eye.
            gaps = []
            for bridge in sorted(bridge_positions):
                trial = dict(state)
                trial[bridge] = INK
                if _is_enclosed(trial, paper_cells[0], nrows, ncols):
                    gaps.append(bridge)
        eye_audit.append({
            "eye": index, "registration_eye": eye["registration"],
            "cells": [list(position) for position in paper_cells],
            "outcome": outcome, "gap_cells": [list(position) for position in gaps],
        })

    cell_table = []
    for position in sorted(cells):
        record = cells[position]
        matching = next((change for change in changes
                         if change["cell_row"] == position[0] and change["cell_col"] == position[1]), None)
        cell_table.append({
            "cell_row": position[0], "cell_col": position[1],
            "pixel_x": record["pixel_x"], "pixel_y": record["pixel_y"],
            "original_read": _STATE_NAMES[original_state[position]],
            "template_state": _STATE_NAMES[state[position]],
            "median_light": record["median_light"], "measured_pixels": record["measured_pixels"],
            "coverage": record["coverage"], "unread_reason": record["unread_reason"],
            "registration_dot": position in registration_set,
            "changed": matching is not None, "change": matching["change"] if matching else None,
        })

    statistics = {
        "grid_rows": nrows, "grid_columns": ncols,
        "observed_cells": sum(1 for value in original_state.values() if value != UNREAD),
        "original_ink_cells": sum(1 for value in original_state.values() if value == INK),
        "original_paper_cells": sum(1 for value in original_state.values() if value == PAPER),
        "unread_cells": sum(1 for value in original_state.values() if value == UNREAD),
        "detached_white_eyes_planned": len(original_eyes),
        "bridge_cells_changed": len(bridge_changes),
        "ink_cut_cells_changed": len(cut_changes),
        "total_cells_changed": len(changes),
        "registration_dots_held": sum(1 for position in registration if state[position] == PAPER),
        "ink_rings_opened": rings_broken,
        "white_eyes_inked": eyes_inked,
        "enclosed_unread_components": len(unread_enclosed),
        "detached_observed_paper_components": len(detached_paper),
        "all_kept_paper_reaches_border": all_reach_border and not detached_paper,
    }
    caveats = []
    if detached_paper:
        caveats.append("An observed paper component still cannot reach the frame border; recheck the cut plan.")
    if unread_enclosed:
        caveats.append("Enclosed cells the support mask never captured are kept as paper but are not real readings.")
    guidance = {
        "bounds_xyxy": bounds, "grid": list(frame.shape),
        "orientation": frame.metadata.orientation, "source_scale_mm": frame.metadata.mm_per_pixel,
        "cell_px": step, "dark_floor": dark_floor, "paper_light_floor": light_floor,
        "cell_min_support": min_support, "grid_rows": nrows, "grid_columns": ncols,
        "registration_cells": [list(position) for position in registration],
        "template_cells": [[position[0], position[1], _STATE_NAMES[state[position]]]
                           for position in sorted(state)],
    }
    report = {
        "title": "Panel stock cuttable stencil",
        "annotation": [[bounds[0], bounds[1]], [bounds[2], bounds[1]],
                       [bounds[2], bounds[3]], [bounds[0], bounds[3]]],
        "guidance": guidance, "statistics": statistics,
        "registration_dots": [
            {"cell_row": row, "cell_col": col, "pixel": [cells[(row, col)]["pixel_x"], cells[(row, col)]["pixel_y"]],
             "template_state": "paper", "ink_received": False}
            for row, col in registration
        ],
        "cell_changes": changes, "white_eye_audit": eye_audit, "cut_grid": cell_table,
        "caveats": caveats,
        "legend": ("Black cells are cut openings that print ink; white cells stay as paper. Every kept paper cell "
                   "has a four-neighbour route to the frame border, and cells the support mask never captured are "
                   "reported as unread rather than read."),
    }

    main = np.full(frame.shape, np.nan)
    support = np.zeros(frame.shape, dtype=bool)
    for position, record in cells.items():
        view = np.s_[record["y0"]:record["y1"] + 1, record["x0"]:record["x1"] + 1]
        if state[position] != UNREAD:
            main[view] = 1.0 if state[position] == INK else 0.0
            support[view] = True
    changed_positions = {(change["cell_row"], change["cell_col"]) for change in changes}
    unread_positions = {position for position, record in cells.items() if record["state"] == UNREAD}
    arrays = {
        "main": main, "support": support,
        "selection": _paint(frame.shape, cells, changed_positions),
        "unusual": _paint(frame.shape, cells, cut_positions),
        "path": _paint(frame.shape, cells, bridge_positions),
        "uncertain": _paint(frame.shape, cells, unread_positions),
        "cold": _paint(frame.shape, cells, registration_set),
    }
    return report, arrays


def cuttable_stencil(frame, options):
    return plan_stencil(frame, options)


def _spray_state(frame, guide):
    if guide.get("grid") != list(frame.shape) or guide.get("orientation") != frame.metadata.orientation:
        raise InputError("Measure the spray photo on the same original panel stock grid and orientation.")
    if abs(float(guide.get("source_scale_mm", 0)) / frame.metadata.mm_per_pixel - 1) > .005:
        raise InputError("Use the stencil's recorded detector spacing for the spray photo.")
    bounds = guide["bounds_xyxy"]
    cells, nrows, ncols = build_cell_grid(
        frame, bounds, int(guide["cell_px"]), float(guide["dark_floor"]),
        float(guide["paper_light_floor"]), float(guide["cell_min_support"]),
    )
    state = {position: record["state"] for position, record in cells.items()}
    return cells, state, nrows, ncols, bounds


def _evaluate_shift(template, spray, registration, nrows, ncols, shift):
    contradictions, missing, matches, out_of_window = [], [], [], []
    ink_checked = paper_checked = 0
    for row, col, name in template:
        if name == "unread":
            continue
        target_col = col + shift
        target = (row, target_col)
        if not (0 <= target_col < ncols):
            # The window edge hides this template cell at this shift; this is
            # not a missing spray read inside the photographed window.
            out_of_window.append({"cell_row": row, "cell_col": col, "expected": name,
                                  "registration": (row, col) in registration})
            continue
        if spray[target] == UNREAD:
            missing.append({"cell_row": row, "cell_col": col, "target_cell": [row, target_col],
                            "expected": name, "registration": (row, col) in registration})
            continue
        read = _STATE_NAMES[spray[target]]
        if read == name:
            matches.append(target)
            if name == "ink":
                ink_checked += 1
            else:
                paper_checked += 1
        else:
            contradictions.append({"cell_row": row, "cell_col": col, "target_cell": [row, target_col],
                                   "expected": name, "read": read,
                                   "registration": (row, col) in registration})
    dot_results = []
    for row, col in registration:
        target_col = col + shift
        target = (row, target_col)
        if not (0 <= target_col < ncols):
            status = "outside window at this shift"
        elif spray[target] == UNREAD:
            status = "missing read"
        elif spray[target] == PAPER:
            status = "white dot preserved"
        else:
            status = "dot received ink"
        dot_results.append({"registration_cell": [row, col], "target_cell": [row, target_col], "status": status})
    if contradictions:
        status = "excluded"
    elif missing:
        status = "pending"
    else:
        status = "confirmed"
    return {
        "shift_cells": shift, "status": status, "checked_cells": len(matches),
        "ink_cells_checked": ink_checked, "paper_cells_checked": paper_checked,
        "missing_reads": missing, "out_of_window_cells": out_of_window,
        "contradictions": contradictions,
        "registration_dot_checks": dot_results,
    }


def spray_repeat(frame, options):
    guide = options.get("paper_finding")
    if not guide:
        raise InputError("Choose the saved cuttable stencil finding for the spray check.")
    cells, spray, nrows, ncols, bounds = _spray_state(frame, guide)
    template = guide["template_cells"]
    registration = {tuple(position) for position in guide["registration_cells"]}
    shift_reports = [_evaluate_shift(template, spray, registration, nrows, ncols, shift) for shift in _SHIFTS]

    confirmed = [report["shift_cells"] for report in shift_reports if report["status"] == "confirmed"]
    excluded = [report["shift_cells"] for report in shift_reports if report["status"] == "excluded"]
    pending = [report["shift_cells"] for report in shift_reports if report["status"] == "pending"]
    accepted = next((shift for shift in _SHIFTS if shift in confirmed), None)
    if accepted is not None:
        usable, reason = True, f"The full plate matches with one shared horizontal shift of {accepted:+d} cell(s)."
    elif len(excluded) == len(_SHIFTS):
        usable, reason = False, "All three accepted positions are contradicted by actual spray readings."
    else:
        usable = False
        reason = "No position is contradicted, but the plate still has missing reads so the check is pending."
    display_shift = accepted if accepted is not None else next(
        (shift for shift in _SHIFTS if shift not in excluded), 0
    )
    display = next(report for report in shift_reports if report["shift_cells"] == display_shift)

    statistics = {
        "grid_rows": nrows, "grid_columns": ncols,
        "observed_spray_cells": sum(1 for value in spray.values() if value != UNREAD),
        "unread_spray_cells": sum(1 for value in spray.values() if value == UNREAD),
        "positions_evaluated": len(_SHIFTS), "confirmed_positions": len(confirmed),
        "excluded_positions": len(excluded), "pending_positions": len(pending),
        "accepted_shift_cells": accepted,
        "display_shift_cells": display_shift,
        "checked_cells_at_display_shift": display["checked_cells"],
        "missing_reads_at_display_shift": len(display["missing_reads"]),
        "out_of_window_at_display_shift": len(display["out_of_window_cells"]),
        "contradictions_at_display_shift": len(display["contradictions"]),
    }
    report = {
        "title": "Panel stock repeat spray check",
        "annotation": [[bounds[0], bounds[1]], [bounds[2], bounds[1]],
                       [bounds[2], bounds[3]], [bounds[0], bounds[3]]],
        "statistics": statistics,
        "decision": {"usable": usable, "reason": reason, "accepted_shift_cells": accepted},
        "shift_checks": shift_reports,
        "legend": ("One shared horizontal shift (in place, one cell left, or one cell right) is tested against the "
                   "registration white dots, every ink opening and every kept-paper cell. Missing support is a "
                   "pending read, never a pass, and per-cell local shifts are never combined."),
    }

    target_of = {(row, col): (row, col + display_shift) for row, col, _ in template}
    contradiction_targets = {tuple(item["target_cell"]) for item in display["contradictions"]}
    missing_targets = {tuple(item["target_cell"]) for item in display["missing_reads"]
                       if 0 <= item["target_cell"][1] < ncols}
    matched_targets = set()
    for row, col, name in template:
        if name == "unread":
            continue
        target = target_of[(row, col)]
        if 0 <= target[1] < ncols and spray[target] != UNREAD and _STATE_NAMES[spray[target]] == name:
            matched_targets.add(target)
    registration_targets = {(row, col + display_shift) for row, col in registration
                            if 0 <= col + display_shift < ncols}

    def plane_for(positions):
        plane = np.zeros(frame.shape, dtype=bool)
        for row, col in positions:
            if (row, col) not in cells:
                continue
            record = cells[(row, col)]
            plane[record["y0"]:record["y1"] + 1, record["x0"]:record["x1"] + 1] = True
        return plane

    main = np.full(frame.shape, np.nan)
    support = np.zeros(frame.shape, dtype=bool)
    for position, record in cells.items():
        view = np.s_[record["y0"]:record["y1"] + 1, record["x0"]:record["x1"] + 1]
        if spray[position] != UNREAD:
            main[view] = 1.0 if spray[position] == INK else 0.0
            support[view] = True
    arrays = {
        "main": main, "support": support,
        "selection": plane_for(matched_targets),
        "unusual": plane_for(contradiction_targets),
        "uncertain": plane_for(missing_targets | {position for position, value in spray.items() if value == UNREAD}),
        "path": plane_for(registration_targets),
    }
    return report, arrays
