#!/usr/bin/env python3

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SU2_PY_DIR = Path(__file__).resolve().parents[1]
SET_FFD_SCRIPT = SU2_PY_DIR / "set_ffd_design_var.py"
UPDATE_HIST_SCRIPT = SU2_PY_DIR / "updateHistoryMap.py"

CPP_FILES = [
    "CFlowOutput.cpp",
    "CFlowIncOutput.cpp",
    "CFlowCompOutput.cpp",
    "CHeatOutput.cpp",
    "CFlowCompFEMOutput.cpp",
    "CElasticityOutput.cpp",
    "CAdjFlowOutput.cpp",
    "CAdjHeatOutput.cpp",
    "CAdjFlowIncOutput.cpp",
    "CAdjFlowCompOutput.cpp",
    "CAdjElasticityOutput.cpp",
]


class Su2ScriptsTests(unittest.TestCase):
    def test_set_ffd_design_var_3d_generates_expected_count(self):
        proc = subprocess.run(
            [
                sys.executable,
                str(SET_FFD_SCRIPT),
                "-i",
                "1",
                "-j",
                "1",
                "-k",
                "1",
                "-b",
                "BOX0",
                "-m",
                "wing",
                "-a",
                "0,0,0,0,1,0",
                "-s",
                "1.0",
                "-d",
                "3",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        out = proc.stdout
        self.assertIn("% FFD_CONTROL_POINT (X)", out)
        self.assertIn("% FFD_CAMBER, FFD_TWIST, FFD_THICKNESS", out)
        self.assertIn("( 11, 1.0 | wing | BOX0, 1, 1, 1, 1.0, 0.0, 0.0 )", out)

    def test_set_ffd_design_var_2d_generates_2d_tags(self):
        proc = subprocess.run(
            [
                sys.executable,
                str(SET_FFD_SCRIPT),
                "-i",
                "2",
                "-j",
                "1",
                "-b",
                "AIRFOIL_BOX",
                "-m",
                "airfoil",
                "-s",
                "0.5",
                "-d",
                "2",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        out = proc.stdout
        self.assertIn("% FFD_CONTROL_POINT_2D (X)", out)
        self.assertIn("FFD_CAMBER_2D & FFD_THICKNESS_2D", out)
        self.assertIn("( 19, 0.5 | airfoil | AIRFOIL_BOX, 2, 1, 1.0, 0.0 )", out)

    def test_update_history_map_parses_coefficients_and_derivatives(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "SU2_CFD" / "src" / "output"
            io_dir = root / "SU2_PY" / "SU2" / "io"
            out_dir.mkdir(parents=True)
            io_dir.mkdir(parents=True)

            for fname in CPP_FILES:
                (out_dir / fname).write_text("", encoding="utf-8")

            (out_dir / "CFlowCompOutput.cpp").write_text(
                '  AddHistoryOutput("DRAG", "CD", ScreenOutputFormat::FIXED, "AERO_COEFF", "Total drag", HistoryFieldType::COEFFICIENT);\n'
                '  AddHistoryOutput("RMS_DENSITY", "rms[Rho]", ScreenOutputFormat::FIXED, "RMS_RES", "Root mean square residual");\n',
                encoding="utf-8",
            )

            env = os.environ.copy()
            env["SU2_HOME"] = str(root)
            subprocess.run(
                [sys.executable, str(UPDATE_HIST_SCRIPT)],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )

            hist_map_path = io_dir / "historyMap.py"
            self.assertTrue(hist_map_path.exists())

            spec = importlib.util.spec_from_file_location(
                "test_hist_map", hist_map_path
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            hmap = mod.history_header_map

            self.assertEqual(hmap["DRAG"]["HEADER"], "CD")
            self.assertEqual(hmap["DRAG"]["TYPE"], "COEFFICIENT")
            self.assertEqual(hmap["D_DRAG"]["HEADER"], "d[CD]")
            self.assertEqual(hmap["TAVG_DRAG"]["HEADER"], "tavg[CD]")
            self.assertEqual(hmap["TAVG_D_DRAG"]["HEADER"], "dtavg[CD]")
            self.assertEqual(hmap["RMS_DENSITY"]["TYPE"], "DEFAULT")


if __name__ == "__main__":
    unittest.main()
