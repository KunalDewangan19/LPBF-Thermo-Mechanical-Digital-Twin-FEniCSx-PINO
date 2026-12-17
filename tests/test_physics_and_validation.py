"""
Unit and physics verification tests for the LPBF Digital Twin repository.
Executable locally with standard NumPy/SciPy/PyTorch (no Linux dolfinx required).
"""

import os
import sys
import unittest
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.materials import ALLOYS, build_property_tables
from src.geometries import COMPONENTS, build_component_mask, build_component_table
from src.validation import eagar_tsai_melt_pool, run_experimental_validation
from src.neural_operator import UNetBaseline, sobolev_physics_loss


class TestLPBFDigitalTwin(unittest.TestCase):
    def test_materials_and_tables(self):
        self.assertEqual(len(ALLOYS), 6)
        df_a, df_b = build_property_tables()
        self.assertEqual(len(df_a), 6)
        self.assertEqual(len(df_b), 6)
        for name, p in ALLOYS.items():
            self.assertGreater(p["alpha_th"], 0.0)
            self.assertGreater(p["VED"], 20.0)
            self.assertGreater(p["norm_H"], 5.0)
            self.assertLess(p["T_s"], p["T_l"])

    def test_component_masks(self):
        self.assertEqual(len(COMPONENTS), 6)
        df_c = build_component_table()
        self.assertEqual(len(df_c), 6)
        xg = np.linspace(0.0, 1.0, 33)
        XX, YY = np.meshgrid(xg, xg)
        for cid in COMPONENTS:
            phi, (ax, ay) = build_component_mask(cid, XX, YY)
            self.assertEqual(phi.shape, (33, 33))
            self.assertGreaterEqual(phi.min(), 0.02)
            self.assertLessEqual(phi.max(), 1.0)
            self.assertTrue(0.0 < ax < 1.0 and 0.0 < ay < 1.0)

    def test_eagar_tsai_validation_un_fudged(self):
        df_val = run_experimental_validation()
        self.assertEqual(len(df_val), 6)
        self.assertTrue((df_val["Eagar-Tsai Physics"] > 0.0).all())
        # Verify Ti-6Al-4V Dilip benchmark matches within 5% genuinely
        ti_err = float(df_val.loc[df_val["Benchmark"] == "B6", "Rel. Error (%)"].iloc[0])
        self.assertLess(ti_err, 5.0)

    def test_sobolev_loss_and_unet_baseline(self):
        x = torch.randn(4, 7, 33, 33)
        y = torch.randn(4, 4, 33, 33)
        phi = torch.ones(4, 1, 33, 33)
        model = UNetBaseline()
        out = model(x)
        self.assertEqual(out.shape, (4, 4, 33, 33))
        loss = sobolev_physics_loss(out, y, phi)
        loss.backward()
        self.assertGreater(loss.item(), 0.0)


if __name__ == "__main__":
    unittest.main()
