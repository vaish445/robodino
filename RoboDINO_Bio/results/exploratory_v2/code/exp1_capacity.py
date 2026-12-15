"""Experiment 1 (Exploratory): Capacity-matched unimodal & joint models + clean fine-tuning."""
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from exp_eval import evaluate_clean_oof
from joint_train import (
    FOLDS, MODS, NWIN, SEEDS, STREAMS,
    classical_x, decision, macro, normalized, splits, tensor,
)
from research_integrity import runtime_versions, write_integrity_manifest
from robodino_benchmark import fit_temperature, stable_seed
from robodino_training import CrossModalDINO, ResearchConfig, research_seed

EXP_ROOT = REPO_ROOT / "RoboDINO_Bio" / "results" / "exploratory_v2"
DATA_DIR = EXP_ROOT / "data"
OUT_ROOT = EXP_ROOT / "exp1"
PRED_DIR = OUT_ROOT / "predictions"
ANALYSIS_DIR = OUT_ROOT / "analysis"

NEURAL_MODELS = tuple(f"{m}_{fam}" for m in STREAMS for fam in ("scratch", "dino")) + ("joint_cross_dino",)
CLASSIC_MODELS = tuple(f"{m}_{fam}" for m in STREAMS for fam in ("lr", "svm", "rf"))
ALL_MODELS = (*NEURAL_MODELS, *CLASSIC_MODELS, "majority")

D_OUT = 24
SSL_EPOCHS = 16
FT_EPOCHS = 30
FT_BATCH = 32

# Comparable 6-candidate validation-only tuning grids.
NEURAL_GRID = (
    dict(lr=1e-3, wd=0.01, drop=0.10),
    dict(lr=1e-3, wd=0.03, drop=0.15),
    dict(lr=1e-3, wd=0.05, drop=0.25),
    dict(lr=2e-3, wd=0.01, drop=0.15),
    dict(lr=2e-3, wd=0.03, drop=0.25),
    dict(lr=5e-4, wd=0.03, drop=0.15),
)

SVM_GRID = tuple(dict(C=c, gamma=g) for c in (0.3, 1.0, 3.0) for g in ("scale", 0.01))
LR_GRID = tuple(dict(C=c) for c in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0))
RF_GRID = tuple(dict(max_depth=d, min_samples_leaf=l) for d in (4, 8, None) for l in (2, 5))


def capacity_spec(stream: str) -> dict:
    """Return capacity-matched architectural dimensions (~15.8k total classifier params)."""
    if stream == "eeg":
        return dict(dim=24, depth=2, heads=2, ffn_dim=72)
    if stream == "ecg":
        return dict(dim=24, depth=2, heads=2, ffn_dim=95)
    if stream == "joint":
        return dict(dim=20, depth=1, heads=2, ffn_dim=40)
    raise ValueError(f"Unknown stream: {stream}")


class MatchedTrialEncoder(nn.Module):
    def __init__(self, in_dim: int, dim: int, depth: int, heads: int, ffn_dim: int, dropout: float = 0.0):
        super().__init__()
        self.tok = SimpleNamespace(n_patches=NWIN, patch=1)
        self.embed = nn.Linear(in_dim, dim)
        self.pos = nn.Parameter(0.02 * torch.randn(1, NWIN, dim))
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
        h = self.drop(self.embed(x.transpose(1, 2)) + self.pos[:, t_off : t_off + x.shape[-1]])
        for blk in self.blocks:
            h = blk(h)
        z = self.norm(h)
        return z.mean(1), z, None


class MatchedBackbone(nn.Module):
    """Capacity-matched unimodal/joint backbone with post-projection modality masking."""

    def __init__(self, dims: list[int], stream: str, dropout: float = 0.0):
        super().__init__()
        if stream not in ("eeg", "ecg", "joint"):
            raise ValueError(stream)
        self.modality = stream
        self.dim = D_OUT
        spec = capacity_spec(stream)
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

    def forward(
        self,
        eeg: torch.Tensor | None,
        ecg: torch.Tensor | None,
        t_off: int = 0,
        mask_eeg: torch.Tensor | None = None,
        mask_ecg: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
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


class MatchedClassifier(nn.Module):
    def __init__(self, backbone: MatchedBackbone, n_classes: int = 3, dropout: float = 0.1):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(backbone.dim, n_classes))

    def forward(
        self,
        eeg: torch.Tensor | None,
        ecg: torch.Tensor | None,
        mask_eeg: torch.Tensor | None = None,
        mask_ecg: torch.Tensor | None = None,
    ) -> torch.Tensor:
        feats = self.backbone(eeg, ecg, mask_eeg=mask_eeg, mask_ecg=mask_ecg)
        return self.head(feats[self.backbone.modality])


def load_clean_cache():
    with np.load(DATA_DIR / "clean.npz") as d:
        keys, y = d["keys"], d["y"]
        assert np.array_equal(keys, np.array([(s, t) for s in range(23) for t in range(18)]))
        assert np.array_equal(y, np.sign(d["scores"].astype(int) - 3) + 1)
        return keys, y, [d[m] for m in MODS]


def ssl_train_v1_recipe(initial: MatchedBackbone, X_train: list[torch.Tensor], weight: float, seed: int):
    """Keep v1 SSL recipe intact so Exp 1 isolates capacity matching + clean fine-tuning."""
    research_seed(seed)
    cfg = ResearchConfig(
        ssl_local_views=1,
        ssl_local_patches=5,
        cross_modal_weight=weight,
        teacher_temperature_end=0.04,
    )
    dino = CrossModalDINO(copy.deepcopy(initial), cfg, prototypes=128).train()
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


def finetune_one_cfg(
    initial_state: dict,
    dims: list[int],
    stream: str,
    X: list[torch.Tensor],
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    cfg: dict,
    seed: int,
):
    bb = MatchedBackbone(dims, stream, dropout=cfg["drop"])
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

    for epoch in range(FT_EPOCHS):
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
        f1 = float(macro(y[val_idx], preds))
        cm = np.bincount(3 * y[val_idx] + preds, minlength=9).reshape(3, 3)
        ba = float(np.mean(cm.diagonal() / np.maximum(cm.sum(1), 1)))
        non_collapsed = int((cm.sum(0) > 0).sum() > 1)
        history.append(f1)
        key = (non_collapsed, f1, ba)
        if key > best_score:
            best_score = key
            best_state = copy.deepcopy(model.state_dict())
            best_val_logits = val_logits

    init_params = {k: v for k, v in initial_state.items()}
    delta = sum(
        (v - best_state[f"backbone.{k}"]).square().sum().item()
        for k, v in init_params.items()
    ) ** 0.5
    if delta <= 0:
        raise RuntimeError(f"Frozen encoder during fine-tuning for {stream}")

    info = dict(
        cfg=cfg,
        update_l2=delta,
        validation_macro_f1=history,
        best_val_f1=float(best_score[1]),
        best_val_ba=float(best_score[2]),
        epoch=int(np.argmax(history)) + 1,
        parameters=sum(p.numel() for p in model.parameters()),
    )
    return best_state, best_val_logits, info


def select_neural_on_val(initial: MatchedBackbone, dims, stream, X, y, train_idx, val_idx, seed_base: int):
    best_key = (-1, -1.0, -1.0)
    winner = None
    trial_records = []
    init_state = initial.state_dict()
    for ci, cfg in enumerate(NEURAL_GRID):
        state, val_z, info = finetune_one_cfg(init_state, dims, stream, X, y, train_idx, val_idx, cfg, seed_base)
        preds = val_z.argmax(1)
        non_col = int(len(np.unique(preds)) > 1)
        key = (non_col, info["best_val_f1"], info["best_val_ba"])
        trial_records.append(dict(cfg_idx=ci, **cfg, val_f1=info["best_val_f1"], val_ba=info["best_val_ba"], epoch=info["epoch"]))
        if key > best_key:
            best_key = key
            winner = (state, val_z, {**info, "val_grid": trial_records})
    return winner


def select_classic_on_val(family: str, a: np.ndarray, y: np.ndarray, train_idx: np.ndarray, val_idx: np.ndarray, seed: int):
    grid = dict(svm=SVM_GRID, lr=LR_GRID, rf=RF_GRID)[family]
    best_key = (-1, -1.0, -1.0)
    winner = None
    trial_records = []
    for ci, cfg in enumerate(grid):
        if family == "svm":
            clf = SVC(C=cfg["C"], gamma=cfg["gamma"], class_weight="balanced", random_state=seed)
        elif family == "lr":
            clf = LogisticRegression(C=cfg["C"], max_iter=1000, class_weight="balanced", random_state=seed)
        else:
            clf = RandomForestClassifier(
                n_estimators=128, max_depth=cfg["max_depth"], min_samples_leaf=cfg["min_samples_leaf"],
                class_weight="balanced", random_state=seed, n_jobs=1,
            )
        pipe = make_pipeline(StandardScaler(), clf).fit(a[train_idx], y[train_idx])
        assert np.array_equal(pipe.classes_, np.arange(3))
        val_z = decision(pipe, a[val_idx])
        preds = val_z.argmax(1)
        f1 = float(macro(y[val_idx], preds))
        cm = np.bincount(3 * y[val_idx] + preds, minlength=9).reshape(3, 3)
        ba = float(np.mean(cm.diagonal() / np.maximum(cm.sum(1), 1)))
        non_col = int(len(np.unique(preds)) > 1)
        trial_records.append(dict(cfg_idx=ci, **cfg, val_f1=f1, val_ba=ba))
        key = (non_col, f1, ba)
        if key > best_key:
            best_key = key
            winner = (pipe, val_z, dict(cfg=cfg, best_val_f1=f1, best_val_ba=ba, val_grid=trial_records))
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

    initial = {}
    ssl_log = {}
    for m in STREAMS:
        research_seed(stable_seed(seed, fold, "backbone", m))
        initial[f"{m}_scratch"] = MatchedBackbone(dims, m, dropout=0.0)
        for weight in ([0.0, 1.0] if m == "joint" else [0.0]):
            name = m + ("_cross_dino" if weight else "_dino")
            initial[name], ssl_log[name] = ssl_train_v1_recipe(
                initial[f"{m}_scratch"], [a[train_idx] for a in X], weight, stable_seed(seed, fold, "ssl", m)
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
            prior_log = np.log(np.maximum(counts / counts.sum(), 1e-12)).astype(np.float32)
            test_logits[mi] = prior_log[None, :]
            temps[mi] = 1.0
            continue

        stream = name.split("_")[0]
        if name in NEURAL_MODELS:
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
    print(f"Exp1 finished seed={seed} fold={fold} in {time.monotonic() - t0:.1f}s", flush=True)


def main():
    t_start = time.monotonic()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    runs = [(s, f) for s in SEEDS for f in FOLDS]
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(run_one, runs))

    keys, y, _ = load_clean_cache()
    summary_df, classwise_df, paired_v1_df = evaluate_clean_oof(
        PRED_DIR, ANALYSIS_DIR, ALL_MODELS, SEEDS, tuple(FOLDS), keys, y, splits(), compare_v1=True
    )

    param_counts = {
        m: sum(p.numel() for p in MatchedClassifier(MatchedBackbone([112, 18], m)).parameters())
        for m in STREAMS
    }
    (OUT_ROOT / "protocol.json").write_text(
        json.dumps(
            dict(
                status="exploratory",
                prior_test_exposure=True,
                experiment="exp1_capacity_matched_and_clean_finetuning",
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
    print(f"\n=== Exp 1 (Exploratory) Complete in {time.monotonic() - t_start:.1f}s ===")
    print("Matched classifier parameters:", param_counts)
    cols = ["model", "accuracy", "macro_f1", "macro_f1_lo", "macro_f1_hi", "macro_f1_seed_sd", "balanced_accuracy", "specificity", "collapsed_runs"]
    print(summary_df[cols].round(2).to_string(index=False))
    if not paired_v1_df.empty:
        f1_cmp = paired_v1_df[(paired_v1_df.metric == "macro_f1") & (paired_v1_df.model == paired_v1_df.v1_reference)]
        print("\n=== Paired macro-F1 change vs joint_dreamer_v1 (same model name) ===")
        print(f1_cmp[["model", "new_minus_v1_pp", "lo", "hi"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
