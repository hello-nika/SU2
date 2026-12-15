#!/usr/bin/env python3

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

MODULE_PATH = Path(__file__).parents[1] / "FSI_tools" / "FSI_config.py"
SPEC = importlib.util.spec_from_file_location("fsi_config", MODULE_PATH)
FSI_CONFIG_MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FSI_CONFIG_MOD)
FSIConfig = FSI_CONFIG_MOD.FSIConfig

BASE_FSI_CFG = """\
% FSI configuration
NDIM = 2
RESTART_SOL = NO
RESTART_ITER = 0
TIME_TRESHOLD = 5
NB_FSI_ITER = 15
RBF_RADIUS = 0.25
AITKEN_PARAM = 0.5
UNST_TIMESTEP = 0.001
UNST_TIME = 1.0
FSI_TOLERANCE = 1e-6
CFD_CONFIG_FILE_NAME = fluid.cfg
CSD_SOLVER = NATIVE
CSD_CONFIG_FILE_NAME = solid.cfg
MATCHING_MESH = NO
MESH_INTERP_METHOD = RBF
DISP_PRED = SECOND_ORDER
AITKEN_RELAX = DYNAMIC
TIME_MARCHING = YES
"""


class FsiToolsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write_cfg(self, text, name="fsi.cfg"):
        path = self.root / name
        path.write_text(text, encoding="utf-8")
        return str(path)

    def test_fsi_config_parses_types_and_applies_defaults(self):
        cfg = FSIConfig(self.write_cfg(BASE_FSI_CFG), comm=None)

        self.assertEqual(cfg["NDIM"], 2)
        self.assertEqual(cfg["NB_FSI_ITER"], 15)
        self.assertAlmostEqual(cfg["RBF_RADIUS"], 0.25)
        self.assertAlmostEqual(cfg["FSI_TOLERANCE"], 1e-6)
        self.assertEqual(cfg["CFD_CONFIG_FILE_NAME"], "fluid.cfg")
        self.assertEqual(cfg["MAPPING_MODES"], "NO")
        self.assertEqual(cfg["IMPOSED_MOTION"], "NO")

        cfg["AITKEN_PARAM"] = 0.75
        self.assertAlmostEqual(cfg["AITKEN_PARAM"], 0.75)
        self.assertIn("NDIM = 2", str(cfg))

    def test_fsi_config_rejects_invalid_imposed_motion_aitken(self):
        bad = BASE_FSI_CFG + "IMPOSED_MOTION = YES\n"
        with self.assertRaisesRegex(Exception, "Aitken parameter"):
            FSIConfig(self.write_cfg(bad, "bad_motion.cfg"), comm=None)

        good = (
            BASE_FSI_CFG.replace(
                "AITKEN_RELAX = DYNAMIC", "AITKEN_RELAX = STATIC"
            ).replace("AITKEN_PARAM = 0.5", "AITKEN_PARAM = 1.0")
            + "IMPOSED_MOTION = YES\n"
        )
        cfg = FSIConfig(self.write_cfg(good, "good_motion.cfg"), comm=None)
        self.assertEqual(cfg["IMPOSED_MOTION"], "YES")

    def test_fsi_config_rejects_invalid_restart_threshold(self):
        bad = BASE_FSI_CFG.replace("RESTART_SOL = NO", "RESTART_SOL = YES")
        with self.assertRaisesRegex(Exception, "time threshold must be -1"):
            FSIConfig(self.write_cfg(bad, "bad_restart.cfg"), comm=None)

    def test_fsi_config_rejects_mapping_modes_without_native_solver(self):
        bad = BASE_FSI_CFG.replace("CSD_SOLVER = NATIVE", "CSD_SOLVER = GETDP")
        bad += "MAPPING_MODES = YES\n"
        with self.assertRaisesRegex(Exception, "native solver"):
            FSIConfig(self.write_cfg(bad, "bad_modes.cfg"), comm=None)

    def test_mpi_print_only_raises_on_rank_zero(self):
        cfg_rank0 = FSIConfig(
            self.write_cfg(BASE_FSI_CFG), comm=SimpleNamespace(Get_rank=lambda: 0)
        )
        with self.assertRaisesRegex(Exception, "boom"):
            cfg_rank0.MPIPrint("boom", True)

        cfg_rank1 = FSIConfig(
            self.write_cfg(BASE_FSI_CFG), comm=SimpleNamespace(Get_rank=lambda: 1)
        )
        # Non-root ranks do not raise or print
        cfg_rank1.MPIPrint("ignored", True)


if __name__ == "__main__":
    unittest.main()
