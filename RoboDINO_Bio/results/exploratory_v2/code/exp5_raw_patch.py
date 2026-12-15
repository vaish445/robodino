"""Experiment 5 (Exploratory): Raw-signal 1D-patch encoder vs spectral/DE features."""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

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

from exp1_capacity import D_OUT, DATA_DIR, EXP_ROOT, MatchedClassifier, NEURAL_GRID
from exp3_ssl import FlexiblePrototypeHead
from exp_eval import evaluate_clean_oof
from joint_train import FOLDS, MODS, SEEDS, STREAMS, splits
from research_integrity import runtime_versions, write_integrity_manifest
from robodino_benchmark import fit_temperature, stable_seed
from robodino_training import research_seed

OUT_ROOT = EXP_ROOT / "exp5"
PRED_DIR = OUT_ROOT / "predictions"
ANALYSIS_DIR = OUT_ROOT / "analysis"
RAW_PATCH_CACHE = DATA_DIR / "raw_baseline_scaled.npz"
BRANCHES = ("eeg", "ecg", "joint")

NEURAL_MODELS = tuple(f"{m}_{fam}" for m in STREAMS for fam in ("scratch", "dino")) + ("joint_cross_dino",)
ALL_MODELS = (*NEURAL_MODELS, "majority")

# 1.0-second patches over 60 seconds -> 60 aligned tokens per modality.
N_PATCHES = 60
EEG_PATCH = 128
ECG_PATCH = 256
SSL_EPOCHS = 32
FT_EPOCHS = 24
FT_BATCH = 48
RAW_VAL_GRID = NEURAL_GRID[:4]


def prepare_raw_cache():
    if RAW_PATCH_CACHE.exists():
        return
    with np.load(DATA_DIR / "raw_filtered.npz") as d:
        keys, y, scores = d["keys"], d["y"], d["scores"]
        eeg_stim, eeg_base = d["eeg_stim"], d["eeg_base"]
        ecg_stim, ecg_base = d["ecg_stim"], d["ecg_base"]

    def baseline_scale(stim, base):
        # Baseline recording is label-free; normalizes per-subject electrode impedance.
        mu = base.mean(axis=(1, 3), keepdims=True)
        sd = base.std(axis=(1, 3), keepdims=True).clip(1e-4)
        scaled = (stim - mu) / sd
        # Reshape (N, 10, C, W) -> (N, C, 10*W)
        return scaled.transpose(0, 2, 1, 3).reshape(len(stim), stim.shape[2], -1).astype(np.float32)

    eeg = baseline_scale(eeg_stim, eeg_base)
    ecg = baseline_scale(ecg_stim, ecg_base)
    assert eeg.shape == (414, 14, N_PATCHES * EEG_PATCH)
    assert ecg.shape == (414, 2, N_PATCHES * ECG_PATCH)
    assert np.isfinite(eeg).all() and np.isfinite(ecg).all()
    np.savez(RAW_PATCH_CACHE, keys=keys, y=y, scores=scores, eeg=eeg, ecg=ecg)
    print(f"Prepared raw baseline-scaled cache: eeg={eeg.shape}, ecg={ecg.shape}", flush=True)


def load_raw_cache():
    prepare_raw_cache()
    with np.load(RAW_PATCH_CACHE) as d:
        return d["keys"], d["y"], [d[m] for m in MODS]


def raw_capacity_spec(stream: str) -> dict:
    """Capacity-matched raw-patch dimensions (~20.8k total classifier params)."""
    if stream == "eeg":
        return dict(dim=24, depth=2, heads=2, ffn_dim=100)
    if stream == "ecg":
        return dict(dim=24, depth=2, heads=2, ffn_dim=114)
    if stream == "joint":
        return dict(dim=20, depth=1, heads=2, ffn_dim=40)
    raise ValueError(stream)


class RawPatchEncoder(nn.Module):
    """Fast factorized temporal-spatial linear patch embedding + 1-second patch transformer."""

    def __init__(self, in_ch: int, patch_len: int, _conv_k: int, dim: int, depth: int, heads: int, ffn_dim: int, dropout: float = 0.0):
        super().__init__()
        self.in_ch = in_ch
        self.tok = SimpleNamespace(n_patches=N_PATCHES, patch=patch_len)
        self.temp_proj = nn.Linear(patch_len, 8)
        self.spatial_proj = nn.Linear(in_ch * 8, dim)
        self.pos = nn.Parameter(0.02 * torch.randn(1, N_PATCHES, dim))
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    dim, heads, ffn_dim, dropout=dropout, activation="gelu", batch_first=True, norm_first=True
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, t_off: int = 0):
        # x: (B, C, P*patch_len) -> tokens (B, P, dim) via fast BLAS matmuls
        b, c, t = x.shape
        p = t // self.tok.patch
        xp = x.reshape(b, c, p, self.tok.patch).permute(0, 2, 1, 3)  # (B, P, C, patch)
        ht = F.gelu(self.temp_proj(xp)).reshape(b, p, c * 8)
        tok = self.spatial_proj(ht)
        h = self.drop(tok + self.pos[:, t_off : t_off + p])
        for blk in self.blocks:
            h = blk(h)
        z = self.norm(h)
        return z.mean(1), z, None


class RawPatchBackbone(nn.Module):
    def __init__(self, stream: str, dropout: float = 0.0):
        super().__init__()
        self.modality = stream
        self.dim = D_OUT
        spec = raw_capacity_spec(stream)
        bdim = spec["dim"]
        self.drop = nn.Dropout(dropout)
        if stream in ("joint", "eeg"):
            self.eeg = RawPatchEncoder(14, EEG_PATCH, 15, bdim, spec["depth"], spec["heads"], spec["ffn_dim"], dropout)
            self.eeg_projection = nn.Sequential(nn.LayerNorm(bdim), nn.Linear(bdim, D_OUT))
        if stream in ("joint", "ecg"):
            self.ecg = RawPatchEncoder(2, ECG_PATCH, 31, bdim, spec["depth"], spec["heads"], spec["ffn_dim"], dropout)
            self.ecg_projection = nn.Sequential(nn.LayerNorm(bdim), nn.Linear(bdim, D_OUT))
        if stream == "joint":
            self.e_to_c = nn.MultiheadAttention(bdim, spec["heads"], dropout=dropout, batch_first=True)
            self.c_to_e = nn.MultiheadAttention(bdim, spec["heads"], dropout=dropout, batch_first=True)
            self.fusion = nn.Sequential(nn.LayerNorm(2 * D_OUT), nn.Linear(2 * D_OUT, D_OUT))

    def forward(self, eeg, ecg, t_off=0, mask_eeg=None, mask_ecg=None):
        out = {}
        if self.modality in ("joint", "eeg"):
            e, et, _ = self.eeg(eeg, t_off=t_off)
            out["eeg"] = self.eeg_projection(self.drop(e))
        if self.modality in ("joint", "ecg"):
            c, ct, _ = self.ecg(ecg, t_off=t_off)
            out["ecg"] = self.ecg_projection(self.drop(c))
        if self.modality == "joint":
            ex, _ = self.e_to_c(e[:, None], ct, ct, need_weights=False)
            cx, _ = self.c_to_e(c[:, None], et, et, need_weights=False)
            if mask_eeg is None:
                mask_eeg = e.new_ones((len(e), 1))
            if mask_ecg is None:
                mask_ecg = c.new_ones((len(c), 1))
            both = mask_eeg * mask_ecg
            out["eeg"] = out["eeg"] * mask_eeg
            out["ecg"] = out["ecg"] * mask_ecg
            e_joint = self.eeg_projection(self.drop(e + ex[:, 0] * both)) * mask_eeg
            c_joint = self.ecg_projection(self.drop(c + cx[:, 0] * both)) * mask_ecg
            out["joint"] = self.fusion(self.drop(torch.cat([e_joint, c_joint], dim=-1)))
        return out


def waveform_augment(x: torch.Tensor | None, patch_len: int, strong: bool) -> torch.Tensor | None:
    """Signal-domain augmentations: circular sub-patch shift, channel mask, amplitude scale, noise."""
    if x is None:
        return None
    b, c, _ = x.shape
    out = x.clone()
    max_shift = patch_len // 2 if strong else patch_len // 6
    if max_shift > 0:
        shift = int(torch.randint(-max_shift, max_shift + 1, (1,)))
        if shift != 0:
            out = torch.roll(out, shifts=shift, dims=-1)
    if c > 2 and strong:
        keep_ch = (torch.rand(b, c, 1, device=x.device) > 0.15).float()
        empty = keep_ch.sum(dim=1, keepdim=True) == 0
        keep_ch[:, 0:1, :] = torch.where(empty, torch.ones_like(keep_ch[:, 0:1, :]), keep_ch[:, 0:1, :])
        out = out * keep_ch
    lo, hi = (0.7, 1.3) if strong else (0.85, 1.15)
    noise = 0.12 if strong else 0.05
    amp = torch.empty((b, 1, 1), device=x.device).uniform_(lo, hi)
    return out * amp + noise * torch.randn_like(out)


class RawWaveformDINO(nn.Module):
    def __init__(self, backbone: RawPatchBackbone, cross_weight: float = 0.0, prototypes: int = 32):
        super().__init__()
        self.cross_weight = cross_weight
        self.student = backbone
        self.teacher = copy.deepcopy(backbone)
        self.student_head = FlexiblePrototypeHead(backbone.dim, prototypes, prototypes)
        self.teacher_head = copy.deepcopy(self.student_head)
        self.register_buffer("branch_centers", torch.zeros(len(BRANCHES), 1, prototypes))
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

    def _aug(self, eeg, ecg, strong: bool):
        e_out = waveform_augment(eeg, EEG_PATCH, strong) if self.student.modality in ("eeg", "joint") else None
        c_out = waveform_augment(ecg, ECG_PATCH, strong) if self.student.modality in ("ecg", "joint") else None
        return e_out, c_out

    def forward(self, eeg, ecg, progress: float = 0.0):
        teacher_globals = [self._aug(eeg, ecg, strong=False) for _ in range(2)]
        student_views = [(*self._aug(eeg, ecg, strong=True), 0) for _ in range(2)]
        lp = 24  # 24-second aligned local crop
        off = int(torch.randint(0, N_PATCHES - lp + 1, (1,)))
        e_sub = eeg[..., off * EEG_PATCH : (off + lp) * EEG_PATCH]
        c_sub = ecg[..., off * ECG_PATCH : (off + lp) * ECG_PATCH]
        student_views.append((*self._aug(e_sub, c_sub, strong=True), off))

        students = [
            {k: self.student_head(v) for k, v in self.student(v0, v1, t_off=off).items()}
            for v0, v1, off in student_views
        ]
        temp = 0.04 + min(progress / 0.3, 1.0) * 0.02
        with torch.no_grad():
            t_feats = [self.teacher(v0, v1) for v0, v1 in teacher_globals]
            teachers = [{k: self.teacher_head(v) for k, v in feat.items()} for feat in t_feats]
            dists = [
                {k: F.softmax((val.float() - self.branch_centers[BRANCHES.index(k)]) / temp, dim=-1) for k, val in view.items()}
                for view in teachers
            ]

        def ce(s_log, t_prob):
            return -(t_prob * F.log_softmax(s_log.float() / 0.1, dim=-1)).sum(-1).mean()

        key = self.student.modality
        dino = torch.stack(
            [ce(sv[key], dists[ti][key]) for ti in (0, 1) for si, sv in enumerate(students) if ti != si]
        ).mean()
        cross = dino.new_zeros(())
        if key == "joint" and self.cross_weight > 0:
            cross = torch.stack(
                [ce(sv["ecg"], dists[ti]["eeg"]) for ti in (0, 1) for si, sv in enumerate(students) if ti != si]
            ).mean()
        loss = dino + self.cross_weight * cross

        with torch.no_grad():
            for k in teachers[0]:
                bi = BRANCHES.index(k)
                logits_k = torch.cat([v[k] for v in teachers])
                self.branch_centers[bi].mul_(0.9).add_(logits_k.mean(0, keepdim=True), alpha=0.1)
            p = dists[0][key]
            ent = -(p * p.clamp_min(1e-9).log()).sum(-1).mean()
            fstd = F.normalize(t_feats[0][key], dim=-1).std(0, unbiased=False).mean()
            marg = p.mean(0)
            ment = -(marg * marg.clamp_min(1e-9).log()).sum()

        return loss, dict(
            dino=float(dino.detach()), cross_modal=float(cross.detach()),
            teacher_entropy=float(ent), teacher_feature_std=float(fstd),
            teacher_marginal_entropy=float(ment), teacher_information_gap=float(ment - ent),
        )

    @torch.no_grad()
    def ema_update(self, momentum: float):
        for s, t in ((self.student, self.teacher), (self.student_head, self.teacher_head)):
            for ps, pt in zip(s.parameters(), t.parameters()):
                pt.mul_(momentum).add_(ps, alpha=1.0 - momentum)
            for bs, bt in zip(s.buffers(), t.buffers()):
                bt.copy_(bs)


def ssl_train_raw(initial: RawPatchBackbone, X_train: list[torch.Tensor], weight: float, seed: int):
    research_seed(seed)
    dino = RawWaveformDINO(copy.deepcopy(initial), cross_weight=weight, prototypes=32).train()
    base_lr = 0.001
    opt = torch.optim.AdamW(dino.student_parameters(), lr=base_lr, weight_decay=0.01)
    history = []
    for epoch in range(SSL_EPOCHS):
        progress = epoch / max(1, SSL_EPOCHS - 1)
        factor = 0.5 * (1.0 + float(np.cos(np.pi * progress)))
        for pg in opt.param_groups:
            pg["lr"] = base_lr * (0.1 + 0.9 * factor)
        ema_m = 0.996 - (0.996 - 0.96) * factor
        rows = []
        for ids in torch.randperm(len(X_train[0])).chunk(4):
            loss, stats = dino(X_train[0][ids], X_train[1][ids], progress)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite raw DINO loss")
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


def finetune_raw_cfg(initial_state: dict, stream: str, X, y, train_idx, val_idx, cfg: dict, seed: int):
    bb = RawPatchBackbone(stream, dropout=cfg["drop"])
    bb.load_state_dict(copy.deepcopy(initial_state))
    bb.requires_grad_(True)
    research_seed(seed)
    model = MatchedClassifier(bb, n_classes=3, dropout=cfg["drop"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=FT_EPOCHS, eta_min=0.05 * cfg["lr"])
    weights = torch.tensor(len(train_idx) / (3.0 * np.bincount(y[train_idx], minlength=3)), dtype=torch.float32)
    target = torch.tensor(y, dtype=torch.long)

    best_score = (-1, -1.0, -1.0)
    best_state = None
    best_val_logits = None
    history = []

    for _ in range(FT_EPOCHS):
        model.train()
        perm = torch.randperm(len(train_idx))
        for start in range(0, len(train_idx), FT_BATCH):
            sub = train_idx[perm[start : start + FT_BATCH].numpy()]
            m_eeg, m_ecg = None, None
            if stream == "joint":
                draw = torch.rand(len(sub), 1)
                m_eeg = (draw > 0.1).float()
                m_ecg = (draw < 0.9).float()
            logits = model(X[0][sub], X[1][sub], mask_eeg=m_eeg, mask_ecg=m_ecg)
            loss = F.cross_entropy(logits, target[sub], weight=weights, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X[0][val_idx], X[1][val_idx]).numpy()
        preds = val_logits.argmax(1)
        cm = np.bincount(3 * y[val_idx] + preds, minlength=9).reshape(3, 3)
        f1 = float((2.0 * cm.diagonal() / np.maximum(cm.sum(0) + cm.sum(1), 1)).mean())
        ba = float(np.mean(cm.diagonal() / np.maximum(cm.sum(1), 1)))
        non_col = int((cm.sum(0) > 0).sum() > 1)
        history.append(f1)
        if (non_col, f1, ba) > best_score:
            best_score = (non_col, f1, ba)
            best_state = copy.deepcopy(model.state_dict())
            best_val_logits = val_logits

    delta = sum((v - best_state[f"backbone.{k}"]).square().sum().item() for k, v in initial_state.items()) ** 0.5
    if delta <= 0:
        raise RuntimeError(f"Frozen encoder during raw fine-tuning for {stream}")
    return best_state, best_val_logits, dict(
        cfg=cfg, update_l2=delta, validation_macro_f1=history,
        best_val_f1=float(best_score[1]), best_val_ba=float(best_score[2]),
        epoch=int(np.argmax(history)) + 1, parameters=sum(p.numel() for p in model.parameters()),
    )


def select_raw_neural_on_val(initial: RawPatchBackbone, stream: str, X, y, train_idx, val_idx, seed: int):
    best_key = (-1, -1.0, -1.0)
    winner = None
    records = []
    init_state = initial.state_dict()
    for ci, cfg in enumerate(RAW_VAL_GRID):
        state, val_z, info = finetune_raw_cfg(init_state, stream, X, y, train_idx, val_idx, cfg, seed)
        non_col = int(len(np.unique(val_z.argmax(1))) > 1)
        key = (non_col, info["best_val_f1"], info["best_val_ba"])
        records.append(dict(cfg_idx=ci, **cfg, val_f1=info["best_val_f1"], val_ba=info["best_val_ba"], epoch=info["epoch"]))
        if key > best_key:
            best_key = key
            winner = (state, val_z, {**info, "val_grid": records})
    return winner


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

    keys, y, raw_x = load_raw_cache()
    sp = splits()[str(fold)]
    train_idx, val_idx, test_idx = [np.flatnonzero(np.isin(keys[:, 0], sp[k])) for k in ("train", "val", "test")]

    stats = {}
    X = []
    for m, a in zip(MODS, raw_x):
        mu = a[train_idx].mean((0, 2), keepdims=True)
        sd = a[train_idx].std((0, 2), keepdims=True).clip(1e-5)
        stats[f"{m}_mu"] = mu.ravel()
        stats[f"{m}_sd"] = sd.ravel()
        normed = np.clip((a - mu) / sd, -8.0, 8.0).astype(np.float32)
        X.append(torch.from_numpy(np.ascontiguousarray(normed)))
    np.savez(run_out / "norm.npz", **stats)

    initial = {}
    ssl_log = {}
    for m in STREAMS:
        research_seed(stable_seed(seed, fold, "backbone", m))
        initial[f"{m}_scratch"] = RawPatchBackbone(m, dropout=0.0)
        for w in ([0.0, 0.5] if m == "joint" else [0.0]):
            name = m + ("_cross_dino" if w > 0 else "_dino")
            initial[name], ssl_log[name] = ssl_train_raw(
                initial[f"{m}_scratch"], [a[train_idx] for a in X], w, stable_seed(seed, fold, "ssl", m)
            )
            torch.save(initial[name].state_dict(), run_out / f"{name}_teacher.pt")
    (run_out / "ssl.json").write_text(json.dumps(ssl_log, indent=2), encoding="utf-8")

    selections = {}
    val_logits_map = {}
    test_logits = np.empty((len(ALL_MODELS), len(test_idx), 3), dtype=np.float32)
    temps = np.ones(len(ALL_MODELS), dtype=np.float64)

    for mi, name in enumerate(ALL_MODELS):
        if name == "majority":
            counts = np.bincount(y[train_idx], minlength=3)
            test_logits[mi] = np.log(np.maximum(counts / counts.sum(), 1e-12)).astype(np.float32)[None, :]
            temps[mi] = 1.0
            continue

        stream = name.split("_")[0]
        state, val_z, info = select_raw_neural_on_val(
            initial[name], stream, X, y, train_idx, val_idx, stable_seed(seed, fold, 100, "head")
        )
        torch.save(state, run_out / f"{name}.pt")
        model = MatchedClassifier(RawPatchBackbone(stream, dropout=info["cfg"]["drop"]), 3, dropout=info["cfg"]["drop"])
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            test_logits[mi] = model(X[0][test_idx], X[1][test_idx]).numpy()
        temp = fit_temperature(val_z, y[val_idx])
        info["temperature"] = temp
        selections[name] = info
        val_logits_map[name] = val_z
        temps[mi] = temp

    np.savez_compressed(run_out / "validation.npz", indices=train_idx, val=val_idx, **val_logits_map)
    (run_out / "selection.json").write_text(json.dumps(selections, indent=2), encoding="utf-8")
    np.savez_compressed(pred_path, logits=test_logits, temperature=temps, keys=keys[test_idx], idx=test_idx, y=y[test_idx])
    print(f"Exp5 finished seed={seed} fold={fold} in {time.monotonic() - t0:.1f}s", flush=True)


def main():
    t_start = time.monotonic()
    prepare_raw_cache()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    runs = [(s, f) for s in SEEDS for f in FOLDS]
    with ProcessPoolExecutor(max_workers=8) as pool:
        list(pool.map(run_one, runs))

    keys, y, _ = load_raw_cache()
    summary_df, _, _ = evaluate_clean_oof(
        PRED_DIR, ANALYSIS_DIR, ALL_MODELS, SEEDS, tuple(FOLDS), keys, y, splits(), compare_v1=True
    )
    param_counts = {
        m: sum(p.numel() for p in MatchedClassifier(RawPatchBackbone(m)).parameters())
        for m in STREAMS
    }
    (OUT_ROOT / "protocol.json").write_text(
        json.dumps(
            dict(
                status="exploratory",
                prior_test_exposure=True,
                experiment="exp5_raw_signal_patch_encoder",
                patch_seconds=1.0,
                n_patches=N_PATCHES,
                parameter_counts=param_counts,
                tuning_budget_per_model=6,
                tuning_scope="per_fold_validation_participants_only",
                versions=runtime_versions(),
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    write_integrity_manifest(OUT_ROOT, [p for p in OUT_ROOT.rglob("*") if p.is_file()])
    print(f"\n=== Exp 5 (Exploratory) Complete in {time.monotonic() - t_start:.1f}s ===")
    print("Raw-patch matched classifier parameters:", param_counts)
    cols = ["model", "accuracy", "macro_f1", "macro_f1_lo", "macro_f1_hi", "macro_f1_seed_sd", "balanced_accuracy", "specificity", "collapsed_runs"]
    print(summary_df[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
