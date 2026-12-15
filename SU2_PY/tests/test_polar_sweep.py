#!/usr/bin/env python3

import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SU2_PY_DIR = Path(__file__).resolve().parents[1]
if str(SU2_PY_DIR) not in sys.path:
    sys.path.insert(0, str(SU2_PY_DIR))
os.environ.setdefault("SU2_RUN", str(SU2_PY_DIR))

from SU2.util import polarSweepLib as psl

SAMPLE_CTRL = [
    "% header",
    "# commentedKey: 99",
    "polarSweepType: 1 # alpha sweep",
    "angles: -2.0, 0.0, 2.0, 4.0",
    "machList: 0.6, 0.8",
    "betaAngle: 1.5",
    "computeMoments: YES",
    "velDirOption: 2",
    "pitchAxis: z",
]


class PolarSweepLibTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_par_locator_ignores_comments_and_excluded_line(self):
        idx = psl.parLocator("polarSweepType", SAMPLE_CTRL, len(SAMPLE_CTRL), -1, False)
        self.assertEqual(idx, 2)

        commented = psl.parLocator(
            "commentedKey", SAMPLE_CTRL, len(SAMPLE_CTRL), -1, False
        )
        self.assertEqual(commented, -1)

        excluded = psl.parLocator(
            "polarSweepType", SAMPLE_CTRL, len(SAMPLE_CTRL), 2, False
        )
        self.assertEqual(excluded, -1)

    def test_string_locator_and_read_list(self):
        idx = psl.stringLocator("machList", SAMPLE_CTRL, len(SAMPLE_CTRL), False)
        self.assertEqual(idx, 4)
        self.assertEqual(
            psl.stringLocator("nonexistent", SAMPLE_CTRL, len(SAMPLE_CTRL), False), -1
        )

        vals, count = psl.readList(SAMPLE_CTRL, 3, False)
        self.assertEqual(count, 4)
        self.assertEqual(vals, [-2.0, 0.0, 2.0, 4.0])

    def test_read_parameter_handles_inline_comments_and_defaults(self):
        val, idx = psl.readParameter(
            SAMPLE_CTRL, len(SAMPLE_CTRL), "polarSweepType", -1, False
        )
        self.assertEqual(val.strip(), "1")
        self.assertEqual(idx, 2)

        fallback, fb_idx = psl.readParameter(
            SAMPLE_CTRL, len(SAMPLE_CTRL), "missingParam", -1, False
        )
        self.assertEqual(fallback, 1)
        self.assertEqual(fb_idx, -1)

    def test_set_vel_dir_option_1_and_2(self):
        betar = math.radians(5.0)
        dv1, dv2, dv3 = psl.setVelDir(2, "z", np.array([math.radians(5.0)]), 0.0, betar)
        self.assertAlmostEqual(dv1[0], math.cos(betar))
        self.assertAlmostEqual(dv3[0], math.sin(betar))

        alphar = math.radians(10.0)
        dv1_opt1, dv2_opt1, dv3_opt1 = psl.setVelDir(
            1, "z", alphar, np.array([0.0, 0.0]), 0.0
        )
        self.assertEqual(list(dv1_opt1), [1.0, 1.0])
        np.testing.assert_allclose(dv2_opt1, [math.tan(alphar), math.tan(alphar)])
        np.testing.assert_allclose(dv3_opt1, [0.0, 0.0])

    def test_f_mach_isentropic_and_find_index(self):
        self.assertAlmostEqual(psl.fMachIsentropic(1.0, 1.4), 1.2, places=6)
        self.assertAlmostEqual(psl.fMachIsentropic(0.0, 1.4), 1.0, places=6)

        self.assertEqual(psl.find_index([0.001, 0.2, 0.05, 0.5], 0.1), [1, 3])

    def test_load_array_and_load_data(self):
        data_file = self.root / "polar.dat"
        data_file.write_text(
            "% comment\n0.0 0.1 0.01\n2.0 0.3 0.02\n4.0 0.5 0.03\n",
            encoding="utf-8",
        )
        arr, n_rows = psl.loadArray(str(data_file), 3)
        self.assertEqual(n_rows, 3)
        self.assertEqual(len(arr), 3)
        self.assertAlmostEqual(list(arr[1])[1], 0.3)

    def test_retreive_num_par_parses_int_and_float(self):
        ctrl = ["% header", "polarSweepType: 1", "betaAngle: 1.5"]
        self.assertEqual(
            psl.retreiveNumPar(ctrl, len(ctrl), "polarSweepType", 1, False),
            1,
        )
        self.assertAlmostEqual(
            psl.retreiveNumPar(ctrl, len(ctrl), "betaAngle", 2, False),
            1.5,
        )


if __name__ == "__main__":
    unittest.main()
