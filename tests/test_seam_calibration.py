"""Calibration planning and mounted seam receipt rules for the M-24 workbench.

Run with: python -I tests/test_seam_calibration.py -v
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, "/opt/pointwise-env/site-packages"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import numpy as np  # noqa: E402

from seamfolio.demo import BOUNDS, survey_frames  # noqa: E402
from seamfolio.frame import Frame, Scene  # noqa: E402
from seamfolio.seam_receipt import (  # noqa: E402
    CALIBRATION_LIMIT,
    TRIM_LIMIT,
    default_sites,
    evaluate_mount,
    mounted_receipt,
    plan_calibration,
    seam_ledger,
)

DEMO_POINTS = {"points": [[70, 53], [406, 224]]}


class CalibrationPlanningTests(unittest.TestCase):
    def setUp(self):
        self.frames = survey_frames()
        report, _ = seam_ledger(self.frames[0], DEMO_POINTS)
        self.original = report["guidance"]["original_seam_ticks"]

    def test_panel_a_is_always_zero_and_corrections_are_whole_ticks_in_range(self):
        for mode in ("flat", "signoff"):
            plan = plan_calibration(self.original, mode)
            corrections = plan["panel_corrections"]
            self.assertEqual(corrections["A"], 0)
            for panel in ("A", "B", "C"):
                value = corrections[panel]
                self.assertIsInstance(value, int)
                self.assertGreaterEqual(value, -CALIBRATION_LIMIT)
                self.assertLessEqual(value, CALIBRATION_LIMIT)
            if mode == "signoff":
                self.assertEqual(corrections["B"], 0)

    def test_corrected_seam_math_is_back_minus_front(self):
        plan = plan_calibration(self.original, "flat")
        c = plan["panel_corrections"]
        expected = {
            "A_to_B": self.original["A_to_B"] + c["B"] - c["A"],
            "B_to_C": self.original["B_to_C"] + c["C"] - c["B"],
            "C_to_A": self.original["C_to_A"] + c["A"] - c["C"],
        }
        for row in plan["calibrated_seams"]:
            self.assertEqual(row["corrected_signed_ticks"], expected[row["seam"]])
            self.assertEqual(row["corrected_absolute_ticks"], abs(expected[row["seam"]]))
        self.assertEqual(plan["largest_calibrated_seam_ticks"],
                         max(abs(value) for value in expected.values()))

    def test_flat_plan_is_optimal_by_exhaustive_search(self):
        plan = plan_calibration(self.original, "flat")
        best = min(
            max(abs(self.original[s] + cc[to] - cc[frm])
                for s, (frm, to) in
                {"A_to_B": ("A", "B"), "B_to_C": ("B", "C"), "C_to_A": ("C", "A")}.items())
            for b in range(-4, 5) for c in range(-4, 5)
            for cc in [{"A": 0, "B": b, "C": c}]
        )
        self.assertEqual(plan["largest_calibrated_seam_ticks"], best)

    def test_signoff_plan_keeps_b_zero_and_is_optimal_over_c(self):
        plan = plan_calibration(self.original, "signoff")
        self.assertEqual(plan["panel_corrections"]["B"], 0)
        c_star = plan["panel_corrections"]["C"]
        optimum = min(
            max(abs(self.original["A_to_B"]),
                abs(self.original["B_to_C"] + c),
                abs(self.original["C_to_A"] - c))
            for c in range(-4, 5)
        )
        self.assertEqual(plan["largest_calibrated_seam_ticks"], optimum)
        # Ties resolve toward the smallest total correction.
        tied = [c for c in range(-4, 5)
                if max(abs(self.original["A_to_B"]),
                       abs(self.original["B_to_C"] + c),
                       abs(self.original["C_to_A"] - c)) == optimum]
        self.assertEqual(c_star, min(tied, key=abs))

    def test_missing_seam_readings_still_plan_from_available_evidence(self):
        partial = dict(self.original)
        partial["C_to_A"] = None
        plan = plan_calibration(partial, "flat")
        rows = {row["seam"]: row for row in plan["calibrated_seams"]}
        self.assertFalse(rows["C_to_A"]["measured"])
        self.assertIsNone(rows["C_to_A"]["corrected_signed_ticks"])
        self.assertTrue(rows["A_to_B"]["measured"])

    def test_no_readings_at_all_is_rejected(self):
        from seamfolio.values import InputError
        with self.assertRaises(InputError):
            plan_calibration({s: None for s in self.original}, "flat")


class MountedReceiptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = survey_frames()
        cls.ledger, _ = seam_ledger(cls.frames[0], {**DEMO_POINTS, "calibration_mode": "flat"})
        cls.guide = cls.ledger["guidance"]
        cls.signoff_ledger, _ = seam_ledger(
            cls.frames[0], {**DEMO_POINTS, "calibration_mode": "signoff"})

    def _receipt(self, frame, guide=None):
        report, _ = mounted_receipt(frame, {"seam_finding": guide or self.guide})
        return report

    def test_verified_mount_photo_has_a_shared_trim_within_saved_limit(self):
        report = self._receipt(self.frames[1])
        assessment = report["mount_assessment"]
        self.assertEqual(assessment["status"], "verified")
        self.assertTrue(report["decision"]["usable"])
        self.assertGreaterEqual(assessment["feasible_trim_count"], 1)
        trims = assessment["selected_trims"]
        self.assertEqual(trims["A"], 0)
        for panel in ("B", "C"):
            self.assertLessEqual(abs(trims[panel]), TRIM_LIMIT)
        for row in assessment["mounted_seams"]:
            self.assertTrue(row["observed"])
            self.assertTrue(row["within_saved_limit"])
            self.assertLessEqual(row["trimmed_absolute_ticks"],
                                 assessment["saved_maximum_seam_ticks"])

    def test_mount_photo_excluding_every_trim_is_rejected(self):
        report = self._receipt(self.frames[2])
        assessment = report["mount_assessment"]
        self.assertEqual(assessment["status"], "rejected")
        self.assertFalse(report["decision"]["usable"])
        self.assertEqual(assessment["feasible_trim_count"], 0)
        self.assertEqual(assessment["excluded_trim_count"], assessment["candidate_count"])

    def test_missing_reading_that_cannot_clear_all_trims_is_pending(self):
        report = self._receipt(self.frames[4])
        assessment = report["mount_assessment"]
        self.assertEqual(assessment["status"], "pending")
        self.assertFalse(report["decision"]["usable"])
        observed = [row for row in assessment["mounted_seams"] if row["observed"]]
        missing = [row for row in assessment["mounted_seams"] if not row["observed"]]
        self.assertTrue(observed and missing)

    def test_missing_reading_is_rejected_when_available_readings_exclude_all_trims(self):
        base = self.frames[1]
        sites, _ = default_sites(BOUNDS)
        rgb = base.rgb.copy()
        valid = base.valid.copy()
        height, width = base.shape
        # Drive the A-B seam to a reading no one-tick trim can bring back to limit 1.
        cx, cy = sites["A_to_B"][1]
        yy, xx = np.ogrid[:height, :width]
        rgb[(np.abs(xx - cx) <= 4) & (np.abs(yy - cy) <= 4)] = 128 + 8 * 6
        # Remove the B-C seam entirely; A-B and C-A must still exclude every trim.
        for point in sites["B_to_C"]:
            px, py = point
            valid[max(0, py - 5):py + 6, max(0, px - 5):px + 6] = False
        scene = Scene.read({**base.metadata.payload(), "name": "Exclusion with a gap"}, synthetic=True)
        gapped = Frame(rgb, valid, scene)
        assessment = self._receipt(gapped)["mount_assessment"]
        self.assertEqual(assessment["status"], "rejected")
        self.assertEqual(assessment["feasible_trim_count"], 0)
        self.assertFalse(any(row["observed"] for row in assessment["mounted_seams"]
                             if row["seam"] == "B_to_C"))

    def test_signed_plan_freezes_b_and_checks_independent_signoff_swatch(self):
        guide = self.signoff_ledger["guidance"]
        good = self._receipt(self.frames[1], guide)["mount_assessment"]
        self.assertEqual(good["status"], "verified")
        self.assertTrue(good["b_signoff"]["required"])
        self.assertTrue(good["b_signoff"]["preserved"])
        self.assertEqual(good["b_signoff"]["mounted_signoff_tick"],
                         good["b_signoff"]["original_signoff_tick"])
        self.assertEqual(good["selected_trims"]["B"], 0)
        # The gapped frame loses the B sign-off swatch on its own detector raster.
        pending = self._receipt(self.frames[4], guide)["mount_assessment"]
        self.assertIn(pending["status"], ("pending", "rejected"))
        self.assertFalse(pending["b_signoff"]["preserved"])
        self.assertFalse(pending["b_signoff"]["observed"])

    def test_signed_plan_rejects_when_mounted_signoff_tick_changes(self):
        base = self.frames[1]
        _, signoff_site = default_sites(BOUNDS)
        rgb = base.rgb.copy()
        height, width = base.shape
        yy, xx = np.ogrid[:height, :width]
        cx, cy = signoff_site
        rgb[(np.abs(xx - cx) <= 4) & (np.abs(yy - cy) <= 4)] = 128 + 8 * 7  # tick 7 vs signed 4
        scene = Scene.read({**base.metadata.payload(), "name": "Drifted sign-off"}, synthetic=True)
        drifted = Frame(rgb, base.valid, scene)
        assessment = self._receipt(drifted, self.signoff_ledger["guidance"])["mount_assessment"]
        self.assertEqual(assessment["status"], "rejected")
        self.assertFalse(assessment["b_signoff"]["preserved"])

    def test_evaluate_mount_trim_domain_respects_panel_constraints(self):
        plan = self.guide["calibration_plan"]
        ticks = {row["seam"]: row["mounted_signed_ticks"] for row in
                 self._receipt(self.frames[1])["mount_assessment"]["mounted_seams"]}
        assessment = evaluate_mount(plan, ticks, 4, 4)
        self.assertEqual(assessment["allowed_trims"]["A"], [0])
        self.assertEqual(sorted(assessment["allowed_trims"]["B"]), [-1, 0, 1])
        signed_plan = self.signoff_ledger["guidance"]["calibration_plan"]
        signed = evaluate_mount(signed_plan, ticks, 4, 4)
        self.assertEqual(signed["allowed_trims"]["B"], [0])
        self.assertEqual(sorted(signed["allowed_trims"]["C"]), [-1, 0, 1])


class LedgerReportTests(unittest.TestCase):
    def setUp(self):
        self.frames = survey_frames()

    def test_report_keeps_original_signed_readings_coverage_and_plan_summary(self):
        report, arrays = seam_ledger(
            self.frames[0], {**DEMO_POINTS, "calibration_mode": "flat"})
        self.assertEqual(len(report["native_seam_readings"]), 3)
        for row in report["native_seam_readings"]:
            self.assertIsNotNone(row["signed_gray_ticks"])
            self.assertEqual(
                row["signed_gray_ticks"],
                row["to_swatch"]["gray_tick"] - row["from_swatch"]["gray_tick"])
        stats = report["statistics"]
        self.assertEqual(stats["original_coverage"], 1.0)
        self.assertEqual(stats["seams_read"], 3)
        self.assertIn("planned_maximum_seam_ticks", stats)
        self.assertEqual(set(arrays), {"main", "support", "selection", "uncertain"})

    def test_signoff_mode_without_signed_swatch_records_plan_error(self):
        frame = self.frames[0]
        sites, signoff = default_sites(BOUNDS)
        valid = frame.valid.copy()
        cx, cy = signoff
        valid[max(0, cy - 5):cy + 6, max(0, cx - 5):cx + 6] = False
        scene = Scene.read({**frame.metadata.payload()}, synthetic=True)
        gapped = Frame(frame.rgb, valid, scene)
        report, _ = seam_ledger(gapped, {**DEMO_POINTS, "calibration_mode": "signoff"})
        self.assertIsNone(report["calibration_plan"])
        self.assertIn("sign-off", report["plan_error"])
        # The guidance still carries the geometry so the receipt can reopen it.
        self.assertEqual(report["guidance"]["bounds_xyxy"], BOUNDS)


if __name__ == "__main__":
    unittest.main(verbosity=2)
