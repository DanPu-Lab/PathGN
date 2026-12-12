import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from evaluation.ablations import design
from evaluation.metrics import metrics
from models.bundle import member
from models.pathgn import (SSLModel, SUPERVISED_PARAMETER_COUNT, SupervisedFusionModel,
                           set_towers_trainable, transfer_backbone)
from models.routing import probabilities
from pathgn_io import CALIBRATION, ROUTES, read_json
from training.calibrate import fit_recipe, operating_threshold
from training.objectives import augment_pair, vicreg_loss
from training.randomness import epoch_batches
from training.runtime import input_batch


class ModelTests(unittest.TestCase):
    def test_architecture_transfer_and_freeze(self):
        torch.manual_seed(11)
        m = SupervisedFusionModel(0)
        self.assertEqual(sum(p.numel() for p in m.parameters()), SUPERVISED_PARAMETER_COUNT)
        ssl = SSLModel(.25)
        head = m.head.weight.clone()
        transfer_backbone(m, ssl.state_dict())
        torch.testing.assert_close(head, m.head.weight)
        torch.testing.assert_close(m.gpn_tower.net[0].weight, ssl.backbone.gpn_tower.net[0].weight)
        set_towers_trainable(m, False)
        self.assertTrue(all((not p.requires_grad) == k.startswith(("gpn_tower.", "ntv3_tower."))
                            for k, p in m.named_parameters()))
        set_towers_trainable(m, True)
        self.assertTrue(all(p.requires_grad for p in m.parameters()))
        self.assertEqual(tuple(m(torch.zeros(2, 768), torch.zeros(2, 1536)).shape), (2,))

    def test_overlap_and_global_fallback(self):
        m = {r: np.array([True, False]) if r in ("utr", "promoter") else np.zeros(2, bool) for r in ROUTES}
        cfg = read_json(CALIBRATION)
        fit = {"slope": 1., "intercept": 0.}
        g = np.array([-.3, .8])
        ex = {r: np.array([1., 2.]) * (3 if r == "utr" else 1) for r in ROUTES}
        recipe = {"global": fit, "regions": dict.fromkeys(ROUTES, fit), "weights": cfg["routing_weights"]}
        y = probabilities(g, ex, m, recipe)
        expected = (expit(.25 * g[0] + .75 * 1.) + expit(.45 * g[0] + .55 * 3.)) / 2
        np.testing.assert_allclose(y, [expected, expit(.8)])
        self.assertNotAlmostEqual(expected, expit((.25*g[0]+.75+.45*g[0]+1.65)/2))

    def test_threshold_ties_and_validation_class_guard(self):
        y = np.array([0, 0, 1, 1])
        self.assertEqual(operating_threshold(y, [.6, .2, .6, .8]), .8)
        self.assertGreater(operating_threshold(y, [.9, .9, .9, .9]), .9)
        m = {r: np.array([1, 1, 0, 0], bool) for r in ROUTES}
        with self.assertRaisesRegex(ValueError, "promoter calibration"):
            fit_recipe(np.arange(4.), None, m, y, read_json(CALIBRATION))

    def test_vicreg_and_tail(self):
        torch.manual_seed(1)
        a, b = torch.randn(4, 6), torch.randn(4, 8)
        g = torch.Generator().manual_seed(10)
        opts = dict(feature_dropout=.4, noise_std=.02, view_dropout=.15, generator=g)
        x1, _ = augment_pair(a, b, **opts)
        x2, _ = augment_pair(a, b, **opts)
        self.assertFalse(torch.equal(x1, x2))
        loss, terms = vicreg_loss(x1, x2, [25, 10, 1], 1e-4, 1.)
        self.assertTrue(torch.isfinite(loss))
        torch.testing.assert_close(loss, 25*terms["invariance"] + 10*terms["variance"] + terms["covariance"])
        self.assertEqual([len(k) for k in epoch_batches(np.arange(33), 16, 4)], [16, 17])

    def test_single_input_controls(self):
        self.assertEqual(design("sup")["freeze"], None)
        self.assertEqual(design("ntv3-only")["freeze"], 0)
        self.assertFalse(design("pathgn")["ssl_global"])
        self.assertTrue(design("pathgn")["ssl_experts"])
        stats = {"gpn_mean": np.zeros(768, np.float32), "gpn_std": np.ones(768, np.float32)}
        g, n = input_batch({"gpn": np.ones((2, 768), np.float32)}, stats, [1], "cpu", "gpn")
        self.assertTrue(g.eq(1).all() and n.eq(0).all())

    def test_ap_and_trapezoidal_auprc(self):
        row = metrics(np.array([1, 0, 1, 0]), np.array([.6, .7, .3, .1]), .5)
        self.assertNotEqual(row["AP"], row["AUPRC"])
        self.assertEqual([row[k] for k in ("TP", "FP", "TN", "FN")], [1, 1, 1, 1])

    def test_bundle_containment(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "bundle"
            folder.mkdir()
            (Path(tmp) / "outside").touch()
            with self.assertRaises(ValueError):
                member(folder, "../outside")
            with self.assertRaises(ValueError):
                member(folder, str((Path(tmp) / "outside").resolve()))
            (folder / "inside").touch()
            self.assertEqual(member(folder, "inside"), folder.resolve() / "inside")

    def test_random_fusion_prefers_paper_weight_on_ties(self):
        cfg = read_json(CALIBRATION)
        y = np.array([0, 1, 0, 1])
        g = np.array([-.8, .2, -.7, .5])
        member = {r: np.ones(len(g), dtype=bool) for r in ROUTES}
        experts = {r: g.copy() for r in ROUTES}
        recipe, _ = fit_recipe(g, experts, member, y, cfg, random_control=True)
        self.assertEqual(recipe["weights"], cfg["routing_weights"])
