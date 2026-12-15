"""Unit tests for exploratory_v2 capacity matching, masking, DINO compatibility, and evaluation."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from exp1_capacity import (
    MatchedBackbone,
    MatchedClassifier,
    finetune_one_cfg,
    select_classic_on_val,
    ssl_train_v1_recipe,
)
from exp2_centering import SeparatedCenterDINO
from exp3_ssl import ConfigurableDINO, spectral_augment
from exp4_de_features import DEBackbone, extract_de_ecg, extract_de_eeg
from exp5_raw_patch import RawPatchBackbone, RawWaveformDINO
from exp_eval import evaluate_clean_oof
from robodino_training import ResearchConfig


class ExploratoryV2Tests(unittest.TestCase):
    def test_capacity_is_matched_across_modalities(self):
        counts = {
            m: sum(p.numel() for p in MatchedClassifier(MatchedBackbone([112, 18], m)).parameters())
            for m in ("eeg", "ecg", "joint")
        }
        ratio = max(counts.values()) / min(counts.values())
        self.assertLessEqual(ratio, 1.02, f"Parameter counts not matched: {counts}")

    def test_post_projection_modality_mask_completely_ignores_dropped_sensor(self):
        torch.manual_seed(0)
        bb = MatchedBackbone([112, 18], "joint", dropout=0.0).eval()
        e1 = torch.randn(4, 112, 10)
        e2 = torch.randn(4, 112, 10) * 50.0 + 7.0
        c1 = torch.randn(4, 18, 10)
        c2 = torch.randn(4, 18, 10) * 50.0 - 9.0

        m_zero = torch.zeros(4, 1)
        m_one = torch.ones(4, 1)
        out_drop_eeg_1 = bb(e1, c1, mask_eeg=m_zero, mask_ecg=m_one)["joint"]
        out_drop_eeg_2 = bb(e2, c1, mask_eeg=m_zero, mask_ecg=m_one)["joint"]
        torch.testing.assert_close(out_drop_eeg_1, out_drop_eeg_2)

        out_drop_ecg_1 = bb(e1, c1, mask_eeg=m_one, mask_ecg=m_zero)["joint"]
        out_drop_ecg_2 = bb(e1, c2, mask_eeg=m_one, mask_ecg=m_zero)["joint"]
        torch.testing.assert_close(out_drop_ecg_1, out_drop_ecg_2)

    def test_ssl_and_finetune_update_encoder_weights(self):
        torch.manual_seed(7)
        X = [torch.randn(16, 112, 10), torch.randn(16, 18, 10)]
        y = np.arange(16) % 3
        train_idx = np.arange(10)
        val_idx = np.arange(10, 16)
        init = MatchedBackbone([112, 18], "joint", dropout=0.0)
        teacher, hist = ssl_train_v1_recipe(init, [a[train_idx] for a in X], weight=1.0, seed=42)
        self.assertEqual(len(hist), 16)
        self.assertGreater(hist[-1]["cross_modal"], 0.0)
        state, val_z, info = finetune_one_cfg(
            teacher.state_dict(), [112, 18], "joint", X, y, train_idx, val_idx,
            dict(lr=1e-3, wd=0.01, drop=0.1), seed=11,
        )
        self.assertGreater(info["update_l2"], 0.0)
        self.assertEqual(val_z.shape, (6, 3))
        self.assertTrue(np.isfinite(val_z).all())

    def test_classic_val_selection_returns_valid_logits(self):
        rng = np.random.default_rng(5)
        a = rng.normal(size=(30, 12))
        y = np.arange(30) % 3
        pipe, val_z, info = select_classic_on_val("svm", a, y, np.arange(20), np.arange(20, 30), seed=42)
        self.assertEqual(val_z.shape, (10, 3))
        self.assertIn("C", info["cfg"])

    def test_eval_oof_computes_all_required_metrics(self):
        rng = np.random.default_rng(9)
        keys = np.array([(s, t) for s in range(6) for t in range(6)])
        y = np.arange(36) % 3
        splits = {"0": {"test": [0, 1, 2]}, "1": {"test": [3, 4, 5]}}
        models = ("m1", "m2")
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp) / "pred"
            odir = Path(tmp) / "out"
            pdir.mkdir()
            for s in (42, 43):
                for f in (0, 1):
                    idx = np.flatnonzero(np.isin(keys[:, 0], splits[str(f)]["test"]))
                    z = rng.normal(size=(2, len(idx), 3)).astype(np.float32)
                    np.savez(pdir / f"seed{s}_fold{f}.npz", logits=z, temperature=np.ones(2), keys=keys[idx], idx=idx, y=y[idx])
            sdf, cdf, _ = evaluate_clean_oof(pdir, odir, models, (42, 43), (0, 1), keys, y, splits, compare_v1=False)
            for col in ("accuracy", "macro_f1", "balanced_accuracy", "specificity", "low_recall", "mid_recall", "high_recall"):
                self.assertIn(col, sdf.columns)
                self.assertIn(f"{col}_lo", sdf.columns)
                self.assertIn(f"{col}_hi", sdf.columns)
                self.assertIn(f"{col}_seed_sd", sdf.columns)
            self.assertEqual(len(cdf), 6)

    def test_separated_centering_modes_are_isolated(self):
        torch.manual_seed(12)
        e = torch.randn(4, 112, 10)
        c = torch.randn(4, 18, 10)
        cfg_none = ResearchConfig(ssl_local_views=1, ssl_local_patches=5, cross_modal_weight=0.0)
        cfg_sym = ResearchConfig(ssl_local_views=1, ssl_local_patches=5, cross_modal_weight=1.0)

        m_own = SeparatedCenterDINO(MatchedBackbone([112, 18], "joint"), cfg_none, prototypes=16, center_mode="own", cross_mode="none")
        m_own(e, c)
        self.assertEqual(float(m_own.pooled_center.abs().sum()), 0.0)
        self.assertEqual(float(m_own.branch_centers[:2].abs().sum()), 0.0)
        self.assertGreater(float(m_own.branch_centers[2].abs().sum()), 0.0)

        m_pool = SeparatedCenterDINO(MatchedBackbone([112, 18], "joint"), cfg_none, prototypes=16, center_mode="pooled", cross_mode="none")
        m_pool(e, c)
        self.assertGreater(float(m_pool.pooled_center.abs().sum()), 0.0)
        self.assertEqual(float(m_pool.branch_centers.abs().sum()), 0.0)

        m_branch = SeparatedCenterDINO(MatchedBackbone([112, 18], "joint"), cfg_sym, prototypes=16, center_mode="per_branch", cross_mode="sym")
        loss, _ = m_branch(e, c)
        loss.backward()
        self.assertEqual(float(m_branch.pooled_center.abs().sum()), 0.0)
        for bi in range(3):
            self.assertGreater(float(m_branch.branch_centers[bi].abs().sum()), 0.0)
        self.assertFalse(torch.allclose(m_branch.branch_centers[0], m_branch.branch_centers[1]))

    def test_spectral_augment_and_configurable_dino(self):
        torch.manual_seed(3)
        e = torch.randn(6, 112, 10) + 1.0
        c = torch.randn(6, 18, 10) - 0.5
        ea = spectral_augment(e, 8, 14, strong=True)
        ca = spectral_augment(c, 9, 2, strong=True)
        self.assertEqual(ea.shape, e.shape)
        self.assertEqual(ca.shape, c.shape)
        self.assertTrue(torch.isfinite(ea).all() and torch.isfinite(ca).all())
        self.assertTrue((ea.abs().sum(dim=(1, 2)) > 0).all())

        arm_cfg = dict(
            epochs=4, cosine_lr=True, teacher_temp=(0.04, 0.06), ema=(0.96, 0.996),
            prototypes=32, bottleneck=32, aug_mode="spectral", local_views=2, local_patches=4,
            cross_mode="eeg_to_ecg", cross_weight=0.5,
        )
        for stream in ("eeg", "ecg", "joint"):
            m = ConfigurableDINO(MatchedBackbone([112, 18], stream), arm_cfg)
            loss, stats = m(e, c, progress=0.5)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertEqual(m.student_head.prototypes.shape, (32, 32))

    def test_de_features_and_capacity_matching(self):
        rng = np.random.default_rng(11)
        eeg = rng.normal(size=(2, 10, 14, 128 * 6)).astype(np.float32)
        ecg = rng.normal(size=(2, 10, 2, 256 * 6)).astype(np.float32)
        fe = extract_de_eeg(eeg)
        fc = extract_de_ecg(ecg)
        self.assertEqual(fe.shape, (2, 10, 126))
        self.assertEqual(fc.shape, (2, 10, 16))
        self.assertTrue(np.isfinite(fe).all() and np.isfinite(fc).all())
        # Verify independence across participants
        eeg_mod = eeg.copy()
        eeg_mod[1] *= 50.0
        np.testing.assert_allclose(extract_de_eeg(eeg_mod)[0], fe[0])

        counts = {
            m: sum(p.numel() for p in MatchedClassifier(DEBackbone([126, 16], m)).parameters())
            for m in ("eeg", "ecg", "joint")
        }
        self.assertLessEqual(max(counts.values()) / min(counts.values()), 1.02, f"Unmatched DE params: {counts}")

    def test_raw_patch_capacity_and_dino(self):
        counts = {
            m: sum(p.numel() for p in MatchedClassifier(RawPatchBackbone(m)).parameters())
            for m in ("eeg", "ecg", "joint")
        }
        self.assertLessEqual(max(counts.values()) / min(counts.values()), 1.02, f"Unmatched raw params: {counts}")
        e = torch.randn(4, 14, 60 * 128)
        c = torch.randn(4, 2, 60 * 256)
        for stream in ("eeg", "ecg", "joint"):
            m = RawWaveformDINO(RawPatchBackbone(stream), cross_weight=0.5 if stream == "joint" else 0.0, prototypes=32)
            loss, _ = m(e, c, progress=0.5)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))


if __name__ == "__main__":
    unittest.main()
