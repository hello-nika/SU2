#!/usr/bin/env python3

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SU2_PY_DIR = Path(__file__).resolve().parents[1]
if str(SU2_PY_DIR) not in sys.path:
    sys.path.insert(0, str(SU2_PY_DIR))
os.environ.setdefault("SU2_RUN", str(SU2_PY_DIR))

from SU2.io.config import Config
from SU2.opt.project import Project
from SU2.opt.scipy_tools import (
    con_ceq,
    con_cieq,
    con_dceq,
    con_dcieq,
    obj_df,
    obj_f,
    scipy_slsqp,
)


class _DummyProject:
    def __init__(self, n_dv=2):
        self.n_dv = n_dv
        self.config = {
            "GRADIENT_METHOD": "CONTINUOUS_ADJOINT",
            "DEFINITION_DV": {"SIZE": [1, 1], "SCALE": [1.0, 2.0]},
            "OPT_OBJECTIVE": {"DRAG": {"SCALE": 1.0}},
        }

    def obj_f(self, x):
        return [(x[0] - 1.0) ** 2 + (x[1] + 1.0) ** 2]

    def obj_df(self, x):
        return [[2.0 * (x[0] - 1.0), 2.0 * (x[1] + 1.0)]]

    def con_ceq(self, x):
        return []

    def con_dceq(self, x):
        return []

    def con_cieq(self, x):
        return [0.5 - x[0]]  # x[0] >= 0.5  =>  0.5 - x[0] <= 0

    def con_dcieq(self, x):
        return [[-1.0, 0.0]]


class Su2OptEvalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_scipy_tools_wrappers_sum_and_flip_signs(self):
        proj = _DummyProject(n_dv=2)
        proj_multi = SimpleNamespace(
            n_dv=2,
            obj_f=lambda x: [1.5, 2.5],
            obj_df=lambda x: [[1.0, 2.0], [3.0, -1.0]],
            con_ceq=lambda x: [0.25],
            con_dceq=lambda x: [[0.5, 0.5]],
            con_cieq=lambda x: [-0.4, 0.1],
            con_dcieq=lambda x: [[1.0, -2.0], [0.0, 3.0]],
        )

        self.assertAlmostEqual(obj_f([0.0, 0.0], proj_multi), 4.0)
        np.testing.assert_allclose(obj_df([0.0, 0.0], proj_multi), [4.0, 1.0])
        np.testing.assert_allclose(con_ceq([0.0, 0.0], proj_multi), [0.25])
        np.testing.assert_allclose(con_dceq([0.0, 0.0], proj_multi), [[0.5, 0.5]])
        np.testing.assert_allclose(con_cieq([0.0, 0.0], proj_multi), [0.4, -0.1])
        np.testing.assert_allclose(
            con_dcieq([0.0, 0.0], proj_multi), [[-1.0, 2.0], [0.0, -3.0]]
        )

        # Empty constraints return properly shaped zero arrays
        self.assertEqual(con_ceq([0.0, 0.0], proj).shape, (0,))
        self.assertEqual(con_dceq([0.0, 0.0], proj).shape, (0, 2))

    def test_scipy_slsqp_converges_on_quadratic_problem(self):
        proj = _DummyProject(n_dv=2)
        res = scipy_slsqp(proj, x0=[0.0, 0.0], xb=[(-5.0, 5.0), (-5.0, 5.0)], its=20)
        x_opt = res[0]
        np.testing.assert_allclose(x_opt, [1.0, -1.0], atol=1e-4)

    def test_project_init_multi_objective_and_missing_mesh(self):
        mesh = self.root / "wing.su2"
        mesh.write_text("NDIME= 3\n", encoding="utf-8")

        cfg_file = self.root / "opt.cfg"
        cfg_file.write_text(
            "MESH_FILENAME= wing.su2\n"
            "SOLUTION_FILENAME= solution.dat\n"
            "SOLUTION_ADJ_FILENAME= solution_adj.dat\n"
            "RESTART_FILENAME= restart.dat\n"
            "RESTART_SOL= NO\n"
            "TIME_ITER= 1\n"
            "UNST_ADJOINT_ITER= 1\n"
            "ITER_AVERAGE_OBJ= 0\n"
            "MARKER_MONITORING= ( wing, flap )\n"
            "OPT_OBJECTIVE= DRAG * 0.7; LIFT * 0.3\n"
            "HISTORY_OUTPUT= ( ITER )\n",
            encoding="utf-8",
        )

        cwd = os.getcwd()
        try:
            os.chdir(self.root)
            cfg = Config(str(cfg_file))
            proj = Project(cfg, folder=str(self.root / "proj"))
        finally:
            os.chdir(cwd)

        self.assertEqual(proj.config["MARKER_MONITORING"], ["wing", "flap"])
        self.assertEqual(proj.config["OBJECTIVE_WEIGHT"], "0.7,0.3")
        self.assertEqual(proj.config["OBJECTIVE_FUNCTION"], "DRAG,LIFT")
        self.assertIn("AERO_COEFF", proj.config.HISTORY_OUTPUT)

        bad_cfg = Config(str(cfg_file))
        bad_cfg["MESH_FILENAME"] = str(self.root / "missing.su2")
        with self.assertRaisesRegex(Exception, "Could not find mesh file"):
            Project(bad_cfg, folder=str(self.root / "bad_proj"))


if __name__ == "__main__":
    unittest.main()
