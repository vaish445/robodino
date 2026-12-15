"""Experiment 4 (Exploratory): Differential Entropy + hemispheric asymmetry for SVM & Transformer/DINO."""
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

import joblib
import numpy as np
import torch
from scipy import fft
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from exp1_capacity import (
    D_OUT,
    DATA_DIR,
    EXP_ROOT,
    MatchedClassifier,
    MatchedTrialEncoder,
    finetune_one_cfg,
    NEURAL_GRID,
    select_classic_on_val,
)
from exp3_ssl import ConfigurableDINO, ssl_train_exp3
from exp_eval import evaluate_clean_oof
from joint_train import (
    FOLDS, MODS, NWIN, SEEDS, STREAMS,
    classical_x, decision, normalized, splits, tensor,
)
from research_integrity import runtime_versions, write_integrity_manifest
from robodino_benchmark import fit_temperature, stable_seed
from robodino_training import research_seed

OUT_ROOT = EXP_ROOT / "exp4"
PRED_DIR = OUT_ROOT / "predictions"
ANALYSIS_DIR = OUT_ROOT / "analysis"
DE_CACHE = DATA_DIR / "clean_de.npz"

NEURAL_MODELS = tuple(f"{m}_{fam}" for m in STREAMS for fam in ("scratch", "dino")) + ("joint_cross_dino",)
CLASSIC_MODELS = tuple(f"{m}_{fam}" for m in STREAMS for fam in ("lr", "svm", "rf"))
ALL_MODELS = (*NEURAL_MODELS, *CLASSIC_MODELS, "majority")

# Clean valid bands inside the 0.5-45 Hz Butterworth passband (no dead 45-63 Hz band).
EEG_DE_BANDS = (0.5, 4.0, 8.0, 13.0, 20.0, 30.0, 45.0)
ECG_DE_BANDS = (0.5, 2.0, 5.0, 10.0, 20.0, 40.0)


def extract_de_eeg(x: np.ndarray, fs: int = 128) -> np.ndarray:
    """Compute Differential Entropy (6 bands x 14 ch) + left-right asymmetry (6 x 7 = 42).

    x shape: (trials, windows, 14, samples).
    Electrode order verified from DREAMER.mat: AF3..O1, O2..AF4 -> mirror pairs (i, 13-i).
    """
    n = x.shape[-1]
    win = np.hanning(n).astype(np.float32)
    # Normalize window so Parseval variance matches time-domain band variance.
    win_norm = win / np.sqrt(np.mean(win ** 2))
    spec = np.abs(fft.rfft(x * win_norm)) ** 2 / (n ** 2)
    spec[..., 1:-1] *= 2.0
    f = fft.rfftfreq(n, 1.0 / fs)

    de_bands = []
    for lo, hi in zip(EEG_DE_BANDS, EEG_DE_BANDS[1:]):
        mask = (f >= lo) & (f < hi)
        band_var = np.maximum(spec[..., mask].sum(-1), 1e-12)
        de_bands.append(0.5 * np.log(2.0 * np.pi * np.e * band_var))
    de = np.stack(de_bands, axis=-2)  # (trials, windows, 6, 14)
    asym = de[..., :7] - de[..., 13:6:-1]  # (trials, windows, 6, 7): left - right
    return np.concatenate([de.reshape(*x.shape[:2], -1), asym.reshape(*x.shape[:2], -1)], axis=-1).astype(np.float32)


def extract_de_ecg(x: np.ndarray, fs: int = 256) -> np.ndarray:
    """Compute ECG Differential Entropy (5 bands x 2 ch) + log-var + autocorrelation proxy."""
    n = x.shape[-1]
    win = np.hanning(n).astype(np.float32)
    win_norm = win / np.sqrt(np.mean(win ** 2))
    spec = np.abs(fft.rfft(x * win_norm)) ** 2 / (n ** 2)
    spec[..., 1:-1] *= 2.0
    f = fft.rfftfreq(n, 1.0 / fs)

    out = []
    for lo, hi in zip(ECG_DE_BANDS, ECG_DE_BANDS[1:]):
        mask = (f >= lo) & (f < hi)
        band_var = np.maximum(spec[..., mask].sum(-1), 1e-12)
        out.append(0.5 * np.log(2.0 * np.pi * np.e * band_var))
    out.append(0.5 * np.log(2.0 * np.pi * np.e * np.maximum(x.var(-1), 1e-12)))

    raw_f = fft.rfftfreq(n, 1.0 / fs)
    ac = fft.irfft(np.abs(fft.rfft(x)) ** 2 * ((raw_f >= 5) & (raw_f <= 32)).astype(np.float32))
    start = int(0.38 * fs)
    seg = ac[..., start : int(1.45 * fs)] / np.maximum(ac[..., :1], 1e-8)
    out.extend([60.0 * fs / (start + seg.argmax(-1)), seg.max(-1)])
    return np.concatenate(out, axis=-1).astype(np.float32)


def prepare_de_cache():
    if DE_CACHE.exists():
        return
    with np.load(DATA_DIR / "raw_filtered.npz") as d:
        keys, y, scores = d["keys"], d["y"], d["scores"]
        eeg_stim, eeg_base = d["eeg_stim"], d["eeg_base"]
        ecg_stim, ecg_base = d["ecg_stim"], d["ecg_base"]

    eeg_de = extract_de_eeg(eeg_stim) - extract_de_eeg(eeg_base).mean(axis=1, keepdims=True)
    ecg_de = extract_de_ecg(ecg_stim) - extract_de_ecg(ecg_base).mean(axis=1, keepdims=True)
    assert np.isfinite(eeg_de).all() and np.isfinite(ecg_de).all()
    np.savez(DE_CACHE, keys=keys, y=y, scores=scores, eeg=eeg_de, ecg=ecg_de)
    print(f"Prepared DE cache: eeg={eeg_de.shape}, ecg={ecg_de.shape}", flush=True)


def load_de_cache():
    prepare_de_cache()
    with np.load(DE_CACHE) as d:
        return d["keys"], d["y"], [d[m] for m in MODS]


def capacity_spec_de(stream: str) -> dict:
    """Capacity-matched dimensions for DE features (~15.97k total classifier params)."""
    if stream == "eeg":
        return dict(dim=24, depth=2, heads=2, ffn_dim=70)
    if stream == "ecg":
        return dict(dim=24, depth=2, heads=2, ffn_dim=97)
    if stream == "joint":
        return dict(dim=20, depth=1, heads=2, ffn_dim=40)
    raise ValueError(stream)


class DEBackbone(nn.Module):
    """Capacity-matched unimodal/joint backbone for DE+asymmetry features."""

    def __init__(self, dims: list[int], stream: str, dropout: float = 0.0):
        super().__init__()
        self.modality = stream
        self.dim = D_OUT
        spec = capacity_spec_de(stream)
        bdim = spec["dim"]
        self.drop = nn.Dropout(dropout)
        if stream in ("joint", "eeg"):
            self.eeg = MatchedTrialEncoder(dims[0], bdim, spec["depth"], spec["heads"], spec["ffn_dim"], dropout)
            self.eeg_projection = nn.Sequential(nn.LayerNorm(bdim), nn.Linear(bdim, D_OUT))
        if stream in ("joint", "ecg"):
            self.ecg = MatchedTrialEncoder(dims[1], bdim, spec["depth"], spec["heads"], spec["ffn_dim"], dropout)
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


def finetune_de_cfg(initial_state: dict, dims: list[int], stream: str, X, y, train_idx, val_idx, cfg: dict, seed: int):
    bb = DEBackbone(dims, stream, dropout=cfg["drop"])
    bb.load_state_dict(copy.deepcopy(initial_state))
    bb.requires_grad_(True)
    research_seed(seed)
    model = MatchedClassifier(bb, n_classes=3, dropout=cfg["drop"])

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30, eta_min=0.05 * cfg["lr"])
    weights = torch.tensor(len(train_idx) / (3.0 * np.bincount(y[train_idx], minlength=3)), dtype=torch.float32)
    target = torch.tensor(y, dtype=torch.long)

    best_score = (-1, -1.0, -1.0)
    best_state = None
    best_val_logits = None
    history = []

    for _ in range(30):
        model.train()
        perm = torch.randperm(len(train_idx))
        for start in range(0, len(train_idx), 32):
            sub = train_idx[perm[start : start + 32].numpy()]
            m_eeg, m_ecg = None, None
            if stream == "joint":
                draw = torch.rand(len(sub), 1)
                m_eeg = (draw > 0.1).float()
                m_ecg = (draw < 0.9).float()
            logits = model(X[0][sub], X[1][sub], mask_eeg=m_eeg, mask_ecg=m_ecg)
            loss = nn.functional.cross_entropy(logits, target[sub], weight=weights, label_smoothing=0.05)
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
        raise RuntimeError(f"Frozen encoder during fine-tuning for {stream}")
    info = dict(
        cfg=cfg, update_l2=delta, validation_macro_f1=history,
        best_val_f1=float(best_score[1]), best_val_ba=float(best_score[2]),
        epoch=int(np.argmax(history)) + 1, parameters=sum(p.numel() for p in model.parameters()),
    )
    return best_state, best_val_logits, info


def select_de_neural_on_val(initial: DEBackbone, dims, stream, X, y, train_idx, val_idx, seed: int):
    best_key = (-1, -1.0, -1.0)
    winner = None
    records = []
    init_state = initial.state_dict()
    for ci, cfg in enumerate(NEURAL_GRID):
        state, val_z, info = finetune_de_cfg(init_state, dims, stream, X, y, train_idx, val_idx, cfg, seed)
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

    keys, y, raw_x = load_de_cache()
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

    # Use Exp 2/3's best clean SSL configuration: 64 epochs, cosine LR, 32 prototypes, mild aug, per-branch center.
    base_ssl = dict(
        epochs=64, cosine_lr=True, teacher_temp=(0.04, 0.06), ema=(0.96, 0.996),
        prototypes=32, bottleneck=32, aug_mode="weak_v1", local_views=1, local_patches=4,
    )
    initial = {}
    ssl_log = {}
    for m in STREAMS:
        research_seed(stable_seed(seed, fold, "backbone", m))
        initial[f"{m}_scratch"] = DEBackbone(dims, m, dropout=0.0)
        for cross_mode, w in ([("none", 0.0), ("eeg_to_ecg", 0.5)] if m == "joint" else [("none", 0.0)]):
            name = m + ("_cross_dino" if w > 0 else "_dino")
            arm_cfg = {**base_ssl, "cross_mode": cross_mode, "cross_weight": w}
            initial[name], ssl_log[name] = ssl_train_exp3(
                initial[f"{m}_scratch"], [a[train_idx] for a in X], arm_cfg, stable_seed(seed, fold, "ssl", m)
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
        if name in NEURAL_MODELS:
            state, val_z, info = select_de_neural_on_val(
                initial[name], dims, stream, X, y, train_idx, val_idx, stable_seed(seed, fold, 100, "head")
            )
            torch.save(state, run_out / f"{name}.pt")
            model = MatchedClassifier(DEBackbone(dims, stream, dropout=info["cfg"]["drop"]), 3, dropout=info["cfg"]["drop"])
            model.load_state_dict(state)
            model.eval()
            with torch.no_grad():
                test_logits[mi] = model(X[0][test_idx], X[1][test_idx]).numpy()
        else:
            family = name.split("_")[1]
            a = classical_x(x_norm, stream)
            pipe, val_z, info = select_classic_on_val(family, a, y, train_idx, val_idx, seed)
            joblib.dump(pipe, run_out / f"{name}.joblib")
            test_logits[mi] = decision(pipe, a[test_idx])

        temp = fit_temperature(val_z, y[val_idx])
        info["temperature"] = temp
        selections[name] = info
        val_logits_map[name] = val_z
        temps[mi] = temp

    np.savez_compressed(run_out / "validation.npz", indices=train_idx, val=val_idx, **val_logits_map)
    (run_out / "selection.json").write_text(json.dumps(selections, indent=2), encoding="utf-8")
    np.savez_compressed(pred_path, logits=test_logits, temperature=temps, keys=keys[test_idx], idx=test_idx, y=y[test_idx])
    print(f"Exp4 finished seed={seed} fold={fold} in {time.monotonic() - t0:.1f}s", flush=True)


def main():
    t_start = time.monotonic()
    prepare_de_cache()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    runs = [(s, f) for s in SEEDS for f in FOLDS]
    with ProcessPoolExecutor(max_workers=8) as pool:
        list(pool.map(run_one, runs))

    keys, y, _ = load_de_cache()
    summary_df, _, _ = evaluate_clean_oof(
        PRED_DIR, ANALYSIS_DIR, ALL_MODELS, SEEDS, tuple(FOLDS), keys, y, splits(), compare_v1=True
    )
    param_counts = {
        m: sum(p.numel() for p in MatchedClassifier(DEBackbone([126, 16], m)).parameters())
        for m in STREAMS
    }
    (OUT_ROOT / "protocol.json").write_text(
        json.dumps(
            dict(
                status="exploratory",
                prior_test_exposure=True,
                experiment="exp4_differential_entropy_and_asymmetry",
                feature_dims=dict(eeg=126, ecg=16),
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
    print(f"\n=== Exp 4 (Exploratory) Complete in {time.monotonic() - t_start:.1f}s ===")
    print("DE matched classifier parameters:", param_counts)
    cols = ["model", "accuracy", "macro_f1", "macro_f1_lo", "macro_f1_hi", "macro_f1_seed_sd", "balanced_accuracy", "specificity", "collapsed_runs"]
    print(summary_df[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
