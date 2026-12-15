"""Experiment 2 (Exploratory): Separate teacher centering from cross-modal loss."""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from exp1_capacity import (
    D_OUT,
    EXP_ROOT,
    MatchedBackbone,
    MatchedClassifier,
    SSL_EPOCHS,
    load_clean_cache,
    select_classic_on_val,
    select_neural_on_val,
)
from exp_eval import evaluate_clean_oof
from joint_train import FOLDS, MODS, SEEDS, classical_x, decision, normalized, splits, tensor
from research_integrity import runtime_versions, write_integrity_manifest
from robodino_benchmark import fit_temperature, stable_seed
from robodino_training import ResearchConfig, SharedPrototypeHead, research_seed

OUT_ROOT = EXP_ROOT / "exp2"
PRED_DIR = OUT_ROOT / "predictions"
ANALYSIS_DIR = OUT_ROOT / "analysis"

# 2x2 factorial separation of centering vs cross-modal loss + asymmetric EEG->ECG control.
EXP2_ARMS = (
    ("joint_scratch", dict(ssl=False)),
    ("joint_dino", dict(ssl=True, center_mode="own", cross_mode="none", cross_weight=0.0)),
    ("joint_dino_pooled_center", dict(ssl=True, center_mode="pooled", cross_mode="none", cross_weight=0.0)),
    ("joint_cross_pooled_center", dict(ssl=True, center_mode="pooled", cross_mode="sym", cross_weight=1.0)),
    ("joint_cross_branch_center", dict(ssl=True, center_mode="per_branch", cross_mode="sym", cross_weight=1.0)),
    ("joint_cross_eeg_to_ecg", dict(ssl=True, center_mode="per_branch", cross_mode="eeg_to_ecg", cross_weight=0.5)),
)
NEURAL_MODELS = tuple(name for name, _ in EXP2_ARMS)
ALL_MODELS = (*NEURAL_MODELS, "eeg_svm", "joint_rf")
BRANCHES = ("eeg", "ecg", "joint")


class SeparatedCenterDINO(nn.Module):
    """CrossModalDINO with explicit separation of centering strategy and cross-modal direction."""

    def __init__(
        self,
        backbone: MatchedBackbone,
        config: ResearchConfig,
        prototypes: int = 128,
        center_mode: str = "per_branch",
        cross_mode: str = "sym",
    ):
        super().__init__()
        if center_mode not in ("own", "pooled", "per_branch"):
            raise ValueError(center_mode)
        if cross_mode not in ("none", "sym", "eeg_to_ecg"):
            raise ValueError(cross_mode)
        self.config = config
        self.center_mode = center_mode
        self.cross_mode = cross_mode
        self.student = backbone
        self.teacher = copy.deepcopy(backbone)
        self.student_head = SharedPrototypeHead(backbone.dim, prototypes)
        self.teacher_head = copy.deepcopy(self.student_head)
        # Per-branch centers (eeg, ecg, joint) and a pooled center buffer for v1 reproduction.
        self.register_buffer("branch_centers", torch.zeros(len(BRANCHES), 1, prototypes))
        self.register_buffer("pooled_center", torch.zeros(1, prototypes))
        for p in list(self.teacher.parameters()) + list(self.teacher_head.parameters()):
            p.requires_grad_(False)
        self.teacher.eval()
        self.teacher_head.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()
        self.teacher_head.eval()
        return self

    def student_parameters(self):
        return list(self.student.parameters()) + list(self.student_head.parameters())

    @staticmethod
    def augment(x: torch.Tensor | None):
        if x is None:
            return None
        amplitude = torch.empty((len(x), 1, 1), device=x.device).uniform_(0.8, 1.2)
        return x * amplitude + 0.05 * torch.randn_like(x)

    def _center_for(self, key: str) -> torch.Tensor:
        if self.center_mode == "pooled":
            return self.pooled_center
        return self.branch_centers[BRANCHES.index(key)]

    def forward(self, eeg: torch.Tensor, ecg: torch.Tensor, progress: float = 0.0):
        cfg = self.config
        views = [(self.augment(eeg), self.augment(ecg), 0) for _ in range(2)]
        token_encoder = self.student.eeg
        patches = min(cfg.ssl_local_patches, token_encoder.tok.n_patches)
        for _ in range(cfg.ssl_local_views):
            offset = int(torch.randint(0, token_encoder.tok.n_patches - patches + 1, (1,)))
            e = eeg[..., offset : offset + patches]
            c = ecg[..., offset : offset + patches]
            views.append((self.augment(e), self.augment(c), offset))

        students = [
            {k: self.student_head(v) for k, v in self.student(v0, v1, t_off=off).items()}
            for v0, v1, off in views
        ]
        with torch.no_grad():
            teacher_features = [self.teacher(v0, v1) for v0, v1, _ in views[:2]]
            teachers = [{k: self.teacher_head(v) for k, v in feat.items()} for feat in teacher_features]
            temperature = cfg.teacher_temperature_start + min(progress / 0.3, 1.0) * (
                cfg.teacher_temperature_end - cfg.teacher_temperature_start
            )
            distributions = [
                {k: F.softmax((val.float() - self._center_for(k)) / temperature, dim=-1) for k, val in view.items()}
                for view in teachers
            ]

        def ce(student_logits, teacher_probs):
            return -(teacher_probs * F.log_softmax(student_logits.float() / cfg.student_temperature, dim=-1)).sum(-1).mean()

        dino = torch.stack(
            [
                ce(s_view["joint"], distributions[t_idx]["joint"])
                for t_idx in (0, 1)
                for s_idx, s_view in enumerate(students)
                if t_idx != s_idx
            ]
        ).mean()

        if self.cross_mode == "eeg_to_ecg":
            pairs = (("ecg", "eeg"),)  # student ecg matches teacher eeg
        else:
            pairs = (("eeg", "ecg"), ("ecg", "eeg"))
        cross_terms = [
            ce(s_view[s_mod], distributions[t_idx][t_mod])
            for t_idx in (0, 1)
            for s_idx, s_view in enumerate(students)
            if t_idx != s_idx
            for s_mod, t_mod in pairs
        ]
        cross = torch.stack(cross_terms).mean()
        loss = dino + (cfg.cross_modal_weight * cross if self.cross_mode != "none" else 0.0)

        with torch.no_grad():
            m = cfg.center_momentum
            if self.center_mode == "pooled":
                pooled = torch.cat([view[k] for view in teachers for k in BRANCHES])
                self.pooled_center.mul_(m).add_(pooled.mean(0, keepdim=True), alpha=1.0 - m)
            elif self.center_mode == "own":
                j_logits = torch.cat([view["joint"] for view in teachers])
                self.branch_centers[2].mul_(m).add_(j_logits.mean(0, keepdim=True), alpha=1.0 - m)
            else:
                for bi, k in enumerate(BRANCHES):
                    k_logits = torch.cat([view[k] for view in teachers])
                    self.branch_centers[bi].mul_(m).add_(k_logits.mean(0, keepdim=True), alpha=1.0 - m)

            p = distributions[0]["joint"]
            entropy = -(p * p.clamp_min(1e-9).log()).sum(-1).mean()
            feature_std = F.normalize(teacher_features[0]["joint"], dim=-1).std(0, unbiased=False).mean()
            marginal = p.mean(0)
            marginal_entropy = -(marginal * marginal.clamp_min(1e-9).log()).sum()

        return loss, dict(
            dino=float(dino.detach()),
            cross_modal=float(cross.detach()),
            teacher_entropy=float(entropy),
            teacher_feature_std=float(feature_std),
            teacher_marginal_entropy=float(marginal_entropy),
            teacher_information_gap=float(marginal_entropy - entropy),
        )

    @torch.no_grad()
    def ema_update(self, momentum: float):
        for student, teacher in ((self.student, self.teacher), (self.student_head, self.teacher_head)):
            for src, dst in zip(student.parameters(), teacher.parameters()):
                dst.mul_(momentum).add_(src, alpha=1.0 - momentum)
            for src, dst in zip(student.buffers(), teacher.buffers()):
                dst.copy_(src)


def ssl_train_exp2(initial: MatchedBackbone, X_train: list[torch.Tensor], arm_cfg: dict, seed: int):
    research_seed(seed)
    cfg = ResearchConfig(
        ssl_local_views=1,
        ssl_local_patches=5,
        cross_modal_weight=arm_cfg["cross_weight"],
        teacher_temperature_end=0.04,
    )
    dino = SeparatedCenterDINO(
        copy.deepcopy(initial),
        cfg,
        prototypes=128,
        center_mode=arm_cfg["center_mode"],
        cross_mode=arm_cfg["cross_mode"],
    ).train()
    opt = torch.optim.AdamW(dino.student_parameters(), lr=0.001, weight_decay=0.01)
    history = []
    for epoch in range(SSL_EPOCHS):
        rows = []
        for ids in torch.randperm(len(X_train[0])).chunk(4):
            loss, stats = dino(X_train[0][ids], X_train[1][ids], epoch / SSL_EPOCHS)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite DINO loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if epoch == 0:
                dino.student_head.prototypes.grad = None
            nn.utils.clip_grad_norm_(dino.student_parameters(), 3.0)
            opt.step()
            dino.ema_update(0.94 + 0.059 * epoch / SSL_EPOCHS)
            rows.append(stats)
        history.append({k: float(np.mean([r[k] for r in rows])) for k in rows[0]})
    return dino.teacher, history


def run_one(pair: tuple[int, int]):
    torch.set_num_threads(1)
    seed, fold = pair
    t0 = time.monotonic()
    run_out = OUT_ROOT / f"seed{seed}" / f"fold{fold}"
    run_out.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    pred_path = PRED_DIR / f"seed{seed}_fold{fold}.npz"
    if pred_path.exists() and (run_out / "selection.json").exists():
        return

    keys, y, raw_x = load_clean_cache()
    sp = splits()[str(fold)]
    train_idx, val_idx, test_idx = [np.flatnonzero(np.isin(keys[:, 0], sp[k])) for k in ("train", "val", "test")]

    stats = {}
    for m, a in zip(MODS, raw_x):
        stats[f"{m}_mu"] = a[train_idx].mean((0, 1))
        stats[f"{m}_sd"] = a[train_idx].std((0, 1)).clip(1e-5)
    np.savez(run_out / "norm.npz", **stats)

    x_norm = [normalized(a, stats[f"{m}_mu"], stats[f"{m}_sd"]) for m, a in zip(MODS, raw_x)]
    X = [tensor(a) for a in x_norm]
    dims = [a.shape[-1] for a in x_norm]

    research_seed(stable_seed(seed, fold, "backbone", "joint"))
    scratch_bb = MatchedBackbone(dims, "joint", dropout=0.0)
    initial = {}
    ssl_log = {}
    for name, arm_cfg in EXP2_ARMS:
        if not arm_cfg["ssl"]:
            initial[name] = scratch_bb
        else:
            initial[name], ssl_log[name] = ssl_train_exp2(
                scratch_bb, [a[train_idx] for a in X], arm_cfg, stable_seed(seed, fold, "ssl", "joint")
            )
            torch.save(initial[name].state_dict(), run_out / f"{name}_teacher.pt")
    (run_out / "ssl.json").write_text(json.dumps(ssl_log, indent=2), encoding="utf-8")

    selections = {}
    val_logits_map = {}
    test_logits = np.empty((len(ALL_MODELS), len(test_idx), 3), dtype=np.float32)
    temps = np.ones(len(ALL_MODELS), dtype=np.float64)

    for mi, name in enumerate(ALL_MODELS):
        if name in NEURAL_MODELS:
            state, val_z, info = select_neural_on_val(
                initial[name], dims, "joint", X, y, train_idx, val_idx, stable_seed(seed, fold, 100, "head")
            )
            torch.save(state, run_out / f"{name}.pt")
            model = MatchedClassifier(MatchedBackbone(dims, "joint", dropout=info["cfg"]["drop"]), 3, dropout=info["cfg"]["drop"])
            model.load_state_dict(state)
            model.eval()
            with torch.no_grad():
                test_logits[mi] = model(X[0][test_idx], X[1][test_idx]).numpy()
        else:
            stream, family = name.split("_")
            a = classical_x(x_norm, stream)
            pipe, val_z, info = select_classic_on_val(family, a, y, train_idx, val_idx, seed)
            test_logits[mi] = decision(pipe, a[test_idx])

        temp = fit_temperature(val_z, y[val_idx])
        info["temperature"] = temp
        selections[name] = info
        val_logits_map[name] = val_z
        temps[mi] = temp

    np.savez_compressed(run_out / "validation.npz", indices=train_idx, val=val_idx, **val_logits_map)
    (run_out / "selection.json").write_text(json.dumps(selections, indent=2), encoding="utf-8")
    np.savez_compressed(pred_path, logits=test_logits, temperature=temps, keys=keys[test_idx], idx=test_idx, y=y[test_idx])
    print(f"Exp2 finished seed={seed} fold={fold} in {time.monotonic() - t0:.1f}s", flush=True)


def main():
    t_start = time.monotonic()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    runs = [(s, f) for s in SEEDS for f in FOLDS]
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(run_one, runs))

    keys, y, _ = load_clean_cache()
    summary_df, classwise_df, paired_v1_df = evaluate_clean_oof(
        PRED_DIR, ANALYSIS_DIR, ALL_MODELS, SEEDS, tuple(FOLDS), keys, y, splits(), compare_v1=True
    )

    (OUT_ROOT / "protocol.json").write_text(
        json.dumps(
            dict(
                status="exploratory",
                prior_test_exposure=True,
                experiment="exp2_separate_centering_from_cross_modal_loss",
                arms={name: cfg for name, cfg in EXP2_ARMS},
                tuning_budget_per_model=6,
                tuning_scope="per_fold_validation_participants_only",
                versions=runtime_versions(),
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    write_integrity_manifest(OUT_ROOT, [p for p in OUT_ROOT.rglob("*") if p.is_file()])
    print(f"\n=== Exp 2 (Exploratory) Complete in {time.monotonic() - t_start:.1f}s ===")
    cols = ["model", "accuracy", "macro_f1", "macro_f1_lo", "macro_f1_hi", "macro_f1_seed_sd", "balanced_accuracy", "specificity", "collapsed_runs"]
    print(summary_df[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
