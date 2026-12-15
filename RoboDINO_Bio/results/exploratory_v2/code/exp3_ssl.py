"""Experiment 3 (Exploratory): SSL settings (schedule/epochs, prototype count, spectral augmentations)."""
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
    EXP_ROOT,
    MatchedBackbone,
    MatchedClassifier,
    load_clean_cache,
    select_classic_on_val,
    select_neural_on_val,
)
from exp_eval import evaluate_clean_oof
from joint_train import FOLDS, MODS, SEEDS, classical_x, decision, normalized, splits, tensor
from research_integrity import runtime_versions, write_integrity_manifest
from robodino_benchmark import fit_temperature, stable_seed
from robodino_training import research_seed

OUT_ROOT = EXP_ROOT / "exp3"
PRED_DIR = OUT_ROOT / "predictions"
ANALYSIS_DIR = OUT_ROOT / "analysis"
BRANCHES = ("eeg", "ecg", "joint")

# Sequential one-change-at-a-time SSL arms + unimodal EEG & no-cross controls.
EXP3_ARMS = (
    ("joint_scratch", dict(ssl=False, stream="joint")),
    (
        "joint_cross_exp2_base",
        dict(
            ssl=True, stream="joint", epochs=16, cosine_lr=False,
            teacher_temp=(0.04, 0.04), ema=(0.94, 0.995), prototypes=128, bottleneck=128,
            aug_mode="weak_v1", local_views=1, local_patches=5,
            cross_mode="eeg_to_ecg", cross_weight=0.5,
        ),
    ),
    (
        "joint_ssl_sched64",
        dict(
            ssl=True, stream="joint", epochs=64, cosine_lr=True,
            teacher_temp=(0.04, 0.06), ema=(0.96, 0.996), prototypes=128, bottleneck=128,
            aug_mode="weak_v1", local_views=1, local_patches=5,
            cross_mode="eeg_to_ecg", cross_weight=0.5,
        ),
    ),
    (
        "joint_ssl_proto32",
        dict(
            ssl=True, stream="joint", epochs=64, cosine_lr=True,
            teacher_temp=(0.04, 0.06), ema=(0.96, 0.996), prototypes=32, bottleneck=32,
            aug_mode="weak_v1", local_views=1, local_patches=5,
            cross_mode="eeg_to_ecg", cross_weight=0.5,
        ),
    ),
    (
        "joint_ssl_aug",
        dict(
            ssl=True, stream="joint", epochs=64, cosine_lr=True,
            teacher_temp=(0.04, 0.06), ema=(0.96, 0.996), prototypes=32, bottleneck=32,
            aug_mode="spectral", local_views=2, local_patches=4,
            cross_mode="eeg_to_ecg", cross_weight=0.5,
        ),
    ),
    (
        "joint_dino_ssl_full",
        dict(
            ssl=True, stream="joint", epochs=64, cosine_lr=True,
            teacher_temp=(0.04, 0.06), ema=(0.96, 0.996), prototypes=32, bottleneck=32,
            aug_mode="spectral", local_views=2, local_patches=4,
            cross_mode="none", cross_weight=0.0,
        ),
    ),
    (
        "eeg_dino_ssl_full",
        dict(
            ssl=True, stream="eeg", epochs=64, cosine_lr=True,
            teacher_temp=(0.04, 0.06), ema=(0.96, 0.996), prototypes=32, bottleneck=32,
            aug_mode="spectral", local_views=2, local_patches=4,
            cross_mode="none", cross_weight=0.0,
        ),
    ),
)
NEURAL_MODELS = tuple(name for name, _ in EXP3_ARMS)
ALL_MODELS = (*NEURAL_MODELS, "eeg_svm", "joint_rf")


class FlexiblePrototypeHead(nn.Module):
    def __init__(self, dim: int, prototypes: int = 32, bottleneck: int = 32):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, bottleneck))
        self.prototypes = nn.Parameter(torch.randn(prototypes, bottleneck) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.normalize(self.mlp(x), dim=-1), F.normalize(self.prototypes, dim=-1))


def spectral_augment(x: torch.Tensor | None, n_feat: int, n_ch: int, strong: bool) -> torch.Tensor | None:
    """Domain-aware spectral augmentation on band-major features (B, n_feat*n_ch, T)."""
    if x is None:
        return None
    b, d, t = x.shape
    assert d == n_feat * n_ch, f"Expected {n_feat * n_ch} dims, got {d}"
    grid = x.reshape(b, n_feat, n_ch, t).clone()

    # Channel mask (keep at least 1 channel per sample).
    p_ch = (0.20 if n_ch > 2 else 0.15) if strong else (0.05 if n_ch > 2 else 0.0)
    if p_ch > 0:
        keep_ch = (torch.rand(b, 1, n_ch, 1, device=x.device) > p_ch).float()
        empty = keep_ch.sum(dim=2, keepdim=True) == 0
        keep_ch[:, :, 0:1, :] = torch.where(empty[:, :, 0:1, :], torch.ones_like(keep_ch[:, :, 0:1, :]), keep_ch[:, :, 0:1, :])
        grid = grid * keep_ch

    # Frequency-band / feature mask (keep at least 1 band).
    p_band = 0.15 if strong else 0.05
    keep_band = (torch.rand(b, n_feat, 1, 1, device=x.device) > p_band).float()
    empty_b = keep_band.sum(dim=1, keepdim=True) == 0
    keep_band[:, 0:1, :, :] = torch.where(empty_b[:, 0:1, :, :], torch.ones_like(keep_band[:, 0:1, :, :]), keep_band[:, 0:1, :, :])
    grid = grid * keep_band

    # Temporal window mask (keep at least 2 windows).
    if t > 2:
        p_win = 0.15 if strong else 0.05
        keep_win = (torch.rand(b, 1, 1, t, device=x.device) > p_win).float()
        too_few = keep_win.sum(dim=3, keepdim=True) < 2
        keep_win[..., :2] = torch.where(too_few.expand(-1, -1, -1, 2), torch.ones_like(keep_win[..., :2]), keep_win[..., :2])
        grid = grid * keep_win

    out = grid.reshape(b, d, t)
    lo, hi = (0.75, 1.25) if strong else (0.85, 1.15)
    noise = 0.15 if strong else 0.08
    amp = torch.empty((b, 1, 1), device=x.device).uniform_(lo, hi)
    return out * amp + noise * torch.randn_like(out)


def weak_v1_augment(x: torch.Tensor | None) -> torch.Tensor | None:
    if x is None:
        return None
    amp = torch.empty((len(x), 1, 1), device=x.device).uniform_(0.8, 1.2)
    return x * amp + 0.05 * torch.randn_like(x)


class ConfigurableDINO(nn.Module):
    """Per-branch centered DINO supporting schedule, prototype count, and spectral augmentations."""

    def __init__(self, backbone: MatchedBackbone, arm_cfg: dict):
        super().__init__()
        self.cfg = arm_cfg
        self.student = backbone
        self.teacher = copy.deepcopy(backbone)
        protos = arm_cfg["prototypes"]
        bneck = arm_cfg["bottleneck"]
        self.student_head = FlexiblePrototypeHead(backbone.dim, protos, bneck)
        self.teacher_head = copy.deepcopy(self.student_head)
        self.register_buffer("branch_centers", torch.zeros(len(BRANCHES), 1, protos))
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

    def _aug_pair(self, eeg: torch.Tensor, ecg: torch.Tensor, strong: bool):
        if self.cfg["aug_mode"] == "weak_v1":
            return weak_v1_augment(eeg), weak_v1_augment(ecg)
        e_out = spectral_augment(eeg, 8, 14, strong=strong) if self.student.modality in ("eeg", "joint") else None
        c_out = spectral_augment(ecg, 9, 2, strong=strong) if self.student.modality in ("ecg", "joint") else None
        return e_out, c_out

    def forward(self, eeg: torch.Tensor, ecg: torch.Tensor, progress: float = 0.0):
        # Asymmetric teacher (milder) vs student (stronger) augmentations for global views.
        teacher_globals = [self._aug_pair(eeg, ecg, strong=False) for _ in range(2)]
        student_views = [(*self._aug_pair(eeg, ecg, strong=True), 0) for _ in range(2)]

        token_encoder = self.student.eeg if self.student.modality != "ecg" else self.student.ecg
        n_patches = token_encoder.tok.n_patches
        lp = min(self.cfg["local_patches"], n_patches)
        for _ in range(self.cfg["local_views"]):
            off = int(torch.randint(0, n_patches - lp + 1, (1,)))
            e_sub = eeg[..., off : off + lp]
            c_sub = ecg[..., off : off + lp]
            e_aug, c_aug = self._aug_pair(e_sub, c_sub, strong=True)
            student_views.append((e_aug, c_aug, off))

        students = [
            {k: self.student_head(v) for k, v in self.student(v0, v1, t_off=off).items()}
            for v0, v1, off in student_views
        ]

        t0, t1 = self.cfg["teacher_temp"]
        temp = t0 + min(progress / 0.3, 1.0) * (t1 - t0)
        with torch.no_grad():
            teacher_features = [self.teacher(v0, v1) for v0, v1 in teacher_globals]
            teachers = [{k: self.teacher_head(v) for k, v in feat.items()} for feat in teacher_features]
            distributions = [
                {
                    k: F.softmax((val.float() - self.branch_centers[BRANCHES.index(k)]) / temp, dim=-1)
                    for k, val in view.items()
                }
                for view in teachers
            ]

        def ce(student_logits, teacher_probs):
            return -(teacher_probs * F.log_softmax(student_logits.float() / 0.1, dim=-1)).sum(-1).mean()

        key = self.student.modality
        dino = torch.stack(
            [
                ce(s_view[key], distributions[t_idx][key])
                for t_idx in (0, 1)
                for s_idx, s_view in enumerate(students)
                if t_idx != s_idx
            ]
        ).mean()

        cross = dino.new_zeros(())
        if key == "joint" and self.cfg["cross_mode"] == "eeg_to_ecg":
            cross = torch.stack(
                [
                    ce(s_view["ecg"], distributions[t_idx]["eeg"])
                    for t_idx in (0, 1)
                    for s_idx, s_view in enumerate(students)
                    if t_idx != s_idx
                ]
            ).mean()
        loss = dino + self.cfg["cross_weight"] * cross

        with torch.no_grad():
            m = 0.9
            for k in teachers[0]:
                bi = BRANCHES.index(k)
                logits_k = torch.cat([view[k] for view in teachers])
                self.branch_centers[bi].mul_(m).add_(logits_k.mean(0, keepdim=True), alpha=1.0 - m)
            p = distributions[0][key]
            entropy = -(p * p.clamp_min(1e-9).log()).sum(-1).mean()
            feature_std = F.normalize(teacher_features[0][key], dim=-1).std(0, unbiased=False).mean()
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


def ssl_train_exp3(initial: MatchedBackbone, X_train: list[torch.Tensor], arm_cfg: dict, seed: int):
    research_seed(seed)
    dino = ConfigurableDINO(copy.deepcopy(initial), arm_cfg).train()
    base_lr = 0.001
    opt = torch.optim.AdamW(dino.student_parameters(), lr=base_lr, weight_decay=0.01)
    epochs = arm_cfg["epochs"]
    ema0, ema1 = arm_cfg["ema"]
    history = []
    for epoch in range(epochs):
        progress = epoch / max(1, epochs - 1)
        if arm_cfg["cosine_lr"]:
            factor = 0.5 * (1.0 + float(np.cos(np.pi * progress)))
            lr_now = base_lr * (0.1 + 0.9 * factor)
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            ema_m = ema1 - (ema1 - ema0) * factor
        else:
            ema_m = ema0 + (ema1 - ema0) * (epoch / epochs)
        rows = []
        for ids in torch.randperm(len(X_train[0])).chunk(4):
            loss, stats = dino(X_train[0][ids], X_train[1][ids], progress)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite DINO loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if epoch == 0:
                dino.student_head.prototypes.grad = None
            nn.utils.clip_grad_norm_(dino.student_parameters(), 3.0)
            opt.step()
            dino.ema_update(ema_m)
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

    scratch_by_stream = {}
    for s_name in ("eeg", "joint"):
        research_seed(stable_seed(seed, fold, "backbone", s_name))
        scratch_by_stream[s_name] = MatchedBackbone(dims, s_name, dropout=0.0)

    initial = {}
    ssl_log = {}
    for name, arm_cfg in EXP3_ARMS:
        stream = arm_cfg["stream"]
        if not arm_cfg["ssl"]:
            initial[name] = scratch_by_stream[stream]
        else:
            initial[name], ssl_log[name] = ssl_train_exp3(
                scratch_by_stream[stream], [a[train_idx] for a in X], arm_cfg, stable_seed(seed, fold, "ssl", stream)
            )
            torch.save(initial[name].state_dict(), run_out / f"{name}_teacher.pt")
    (run_out / "ssl.json").write_text(json.dumps(ssl_log, indent=2), encoding="utf-8")

    selections = {}
    val_logits_map = {}
    test_logits = np.empty((len(ALL_MODELS), len(test_idx), 3), dtype=np.float32)
    temps = np.ones(len(ALL_MODELS), dtype=np.float64)

    arm_lookup = dict(EXP3_ARMS)
    for mi, name in enumerate(ALL_MODELS):
        if name in NEURAL_MODELS:
            stream = arm_lookup[name]["stream"]
            state, val_z, info = select_neural_on_val(
                initial[name], dims, stream, X, y, train_idx, val_idx, stable_seed(seed, fold, 100, "head")
            )
            torch.save(state, run_out / f"{name}.pt")
            model = MatchedClassifier(MatchedBackbone(dims, stream, dropout=info["cfg"]["drop"]), 3, dropout=info["cfg"]["drop"])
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
    print(f"Exp3 finished seed={seed} fold={fold} in {time.monotonic() - t0:.1f}s", flush=True)


def main():
    t_start = time.monotonic()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    runs = [(s, f) for s in SEEDS for f in FOLDS]
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(run_one, runs))

    keys, y, _ = load_clean_cache()
    summary_df, classwise_df, _ = evaluate_clean_oof(
        PRED_DIR, ANALYSIS_DIR, ALL_MODELS, SEEDS, tuple(FOLDS), keys, y, splits(), compare_v1=True
    )
    (OUT_ROOT / "protocol.json").write_text(
        json.dumps(
            dict(
                status="exploratory",
                prior_test_exposure=True,
                experiment="exp3_ssl_schedule_prototypes_augmentations",
                arms={name: cfg for name, cfg in EXP3_ARMS},
                tuning_budget_per_model=6,
                tuning_scope="per_fold_validation_participants_only",
                versions=runtime_versions(),
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    write_integrity_manifest(OUT_ROOT, [p for p in OUT_ROOT.rglob("*") if p.is_file()])
    print(f"\n=== Exp 3 (Exploratory) Complete in {time.monotonic() - t_start:.1f}s ===")
    cols = ["model", "accuracy", "macro_f1", "macro_f1_lo", "macro_f1_hi", "macro_f1_seed_sd", "balanced_accuracy", "specificity", "collapsed_runs"]
    print(summary_df[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
