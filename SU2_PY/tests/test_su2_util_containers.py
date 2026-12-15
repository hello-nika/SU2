#!/usr/bin/env python3

import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np

SU2_PY_DIR = Path(__file__).resolve().parents[1]
if str(SU2_PY_DIR) not in sys.path:
    sys.path.insert(0, str(SU2_PY_DIR))
os.environ.setdefault("SU2_RUN", str(SU2_PY_DIR))

from SU2.util.bunch import Bunch, bunchify, unbunchify
from SU2.util.lhc_unif import lhc_unif, vec_dist
from SU2.util.ordered_bunch import (
    OrderedBunch,
    ordered_bunchify,
    ordered_unbunchify,
)
from SU2.util.ordered_dict import OrderedDict
from SU2.util.switch import switch


class Su2UtilContainersTests(unittest.TestCase):
    def test_ordered_bunch_attribute_and_dict_access(self):
        ob = OrderedBunch([("alpha", 1.5), ("beta", 2.5)])
        self.assertEqual(ob.alpha, 1.5)
        self.assertEqual(ob["beta"], 2.5)
        self.assertIn("alpha", ob)

        ob.gamma = 3.5
        self.assertEqual(ob["gamma"], 3.5)
        self.assertEqual(list(ob.keys()), ["alpha", "beta", "gamma"])

        del ob.beta
        self.assertNotIn("beta", ob)
        with self.assertRaises(AttributeError):
            _ = ob.missing_key
        with self.assertRaises(AttributeError):
            del ob.missing_key

    def test_ordered_bunchify_unbunchify_and_json(self):
        raw = {
            "solver": "RANS",
            "nested": {"mach": 0.8, "entries": [{"id": 1}, {"id": 2}]},
        }
        ob = ordered_bunchify(raw)
        self.assertIsInstance(ob, OrderedBunch)
        self.assertIsInstance(ob.nested, OrderedBunch)
        self.assertIsInstance(ob.nested.entries[0], OrderedBunch)
        self.assertEqual(ob.nested.entries[1].id, 2)

        plain = ordered_unbunchify(ob)
        self.assertIsInstance(plain, OrderedDict)
        self.assertIsInstance(plain["nested"], OrderedDict)

        as_json = json.loads(ob.toJSON())
        self.assertEqual(as_json["solver"], "RANS")
        self.assertEqual(as_json["nested"]["mach"], 0.8)

    def test_bunch_conversion_and_attribute_access(self):
        b = bunchify({"x": 10, "inner": {"y": 20}})
        self.assertIsInstance(b, Bunch)
        self.assertIsInstance(b.inner, Bunch)
        self.assertEqual(b.inner.y, 20)

        b.z = 30
        self.assertEqual(b["z"], 30)
        del b.x
        self.assertNotIn("x", b)

        d = unbunchify(b)
        self.assertEqual(type(d), dict)
        self.assertEqual(d["inner"], {"y": 20})

    def test_ordered_dict_ordering_popitem_and_equality(self):
        od = OrderedDict([("a", 1), ("b", 2), ("c", 3)])
        self.assertEqual(list(od), ["a", "b", "c"])
        self.assertEqual(list(reversed(od)), ["c", "b", "a"])

        self.assertEqual(od.popitem(last=True), ("c", 3))
        self.assertEqual(od.popitem(last=False), ("a", 1))
        self.assertEqual(list(od), ["b"])

        od.update([("d", 4), ("e", 5)])
        self.assertEqual(od.pop("d"), 4)
        self.assertEqual(od.pop("missing", -1), -1)
        self.assertEqual(od.setdefault("f", 6), 6)

        od_same = OrderedDict([("b", 2), ("e", 5), ("f", 6)])
        od_reordered = OrderedDict([("e", 5), ("b", 2), ("f", 6)])
        self.assertEqual(od, od_same)
        self.assertNotEqual(od, od_reordered)
        self.assertEqual(od, {"b": 2, "e": 5, "f": 6})

        copied = od.copy()
        self.assertEqual(copied, od)
        from_k = OrderedDict.fromkeys(["k1", "k2"], 0)
        self.assertEqual(list(from_k.items()), [("k1", 0), ("k2", 0)])

    def test_switch_match_fallthrough_and_default(self):
        def classify(val):
            for case in switch(val):
                if case("a"):
                    pass
                if case("b"):
                    return "ab"
                if case("c", "d"):
                    return "cd"
                if case():
                    return "other"
            return "none"

        self.assertEqual(classify("a"), "ab")
        self.assertEqual(classify("b"), "ab")
        self.assertEqual(classify("c"), "cd")
        self.assertEqual(classify("z"), "other")

    def test_lhc_unif_respects_bounds_and_initial_points(self):
        np.random.seed(42)
        bounds = np.array([[0.0, 2.0], [-1.0, 1.0]])
        samples = lhc_unif(bounds, NS=8, maxits=5)
        self.assertEqual(samples.shape, (8, 2))
        self.assertTrue(np.all(samples[:, 0] >= 0.0) and np.all(samples[:, 0] <= 2.0))
        self.assertTrue(np.all(samples[:, 1] >= -1.0) and np.all(samples[:, 1] <= 1.0))

        xi = np.array([[1.0, 0.0], [0.5, -0.5]])
        combined = lhc_unif(bounds, NS=4, XI=xi, maxits=5)
        self.assertEqual(combined.shape, (6, 2))
        np.testing.assert_allclose(combined[:2], xi)

    def test_vec_dist_pairwise_and_to_point(self):
        pts = np.array([[0.0, 0.0], [3.0, 4.0], [6.0, 0.0]])
        dmin, dmax, mat = vec_dist(pts)
        self.assertAlmostEqual(dmin, 5.0)
        self.assertAlmostEqual(dmax, 6.0)
        self.assertEqual(mat.shape, (3, 3))

        target = np.array([[0.0, 0.0]])
        pmin, pmax, vec = vec_dist(pts, P=target)
        self.assertAlmostEqual(pmin, 0.0)
        self.assertAlmostEqual(pmax, 6.0)
        self.assertEqual(vec.shape, (3, 1))


if __name__ == "__main__":
    unittest.main()
