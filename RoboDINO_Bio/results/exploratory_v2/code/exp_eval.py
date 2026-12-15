"""Shared exploratory evaluation, participant-bootstrap CIs, and v1 comparison tables."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from joint_stats import calibration, confusion, interval, scores

LABELS = ("low", "mid", "high")
V1_PRED_DIR = REPO_ROOT / "RoboDINO_Bio" / "results" / "joint_dreamer_v1" / "predictions"
V1_MODELS = (
    "eeg_scratch", "eeg_dino", "ecg_scratch", "ecg_dino",
    "joint_scratch", "joint_dino", "joint_cross_dino",
    "eeg_lr", "eeg_svm", "eeg_rf",
    "ecg_lr", "ecg_svm", "ecg_rf",
    "joint_lr", "joint_svm", "joint_rf", "majority",
)


def participant_bootstrap_metrics(pred: np.ndarray, y: np.ndarray, keys: np.ndarray, draws: int = 5000, seed: int = 3721):
    """Return overall and class-wise metric bootstrap draws with participants as resampling unit.

    pred shape: (n_seeds, n_models, n_trials)
    Returns tuple (overall_dict, recall_dict) where each array has shape (draws + 1, n_seeds, n_models)
    and index 0 is the unweighted full-sample estimate.
    """
    subjects = np.unique(keys[:, 0])
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(subjects), np.full(len(subjects), 1.0 / len(subjects)), size=draws)
    w = np.vstack([np.ones(len(subjects)), w])
    by_subject = np.stack([confusion(y[keys[:, 0] == s], pred[..., keys[:, 0] == s]) for s in subjects])
    boot_cm = (w @ by_subject.reshape(len(subjects), -1)).reshape(len(w), *by_subject.shape[1:])
    overall, details = scores(boot_cm)
    recalls = {f"{name}_recall": details["recall"][..., idx] for idx, name in enumerate(LABELS)}
    return overall, recalls


def evaluate_clean_oof(
    pred_dir: Path,
    out_dir: Path,
    models: tuple[str, ...],
    seeds: tuple[int, ...],
    folds: tuple[int, ...],
    keys: np.ndarray,
    y: np.ndarray,
    splits: dict,
    compare_v1: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Assemble out-of-fold predictions, compute metrics + 95% CIs, and compare to joint_dreamer_v1."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n_models = len(models)
    n_trials = len(y)
    logits_all = np.empty((len(seeds), n_models, n_trials, 3), dtype=np.float32)
    temp_all = np.empty((len(seeds), n_models, n_trials, 1), dtype=np.float64)
    fold_rows = []

    for si, seed in enumerate(seeds):
        seen = []
        for fold in folds:
            with np.load(pred_dir / f"seed{seed}_fold{fold}.npz") as d:
                idx = d["idx"]
                seen.extend(idx.tolist())
                assert np.array_equal(d["keys"], keys[idx]) and np.array_equal(d["y"], y[idx])
                assert set(keys[idx, 0]) == set(splits[str(fold)]["test"])
                logits_all[si, :, idx, :] = d["logits"].transpose(1, 0, 2)
                temp_all[si, :, idx, 0] = d["temperature"][None, :]
                cm_fold = confusion(y[idx], d["logits"].argmax(-1))
                m_fold, _ = scores(cm_fold)
                for mi, m in enumerate(models):
                    fold_rows.append(
                        dict(
                            status="exploratory",
                            seed=seed,
                            fold=fold,
                            model=m,
                            classes_predicted=int((cm_fold[mi].sum(0) > 0).sum()),
                            temperature=float(d["temperature"][mi]),
                            **{k: float(v[mi]) for k, v in m_fold.items()},
                        )
                    )
        assert sorted(seen) == list(range(n_trials))

    preds = logits_all.argmax(-1)  # (S, M, N)
    cm_seed = confusion(y, preds)  # (S, M, 3, 3)
    disc_seed, det_seed = scores(cm_seed)
    cal_seed, _ = calibration(logits_all, y, temp_all)
    raw_seed, _ = calibration(logits_all, y, 1.0)
    boot_overall, boot_recalls = participant_bootstrap_metrics(preds, y, keys)

    folds_df = pd.DataFrame(fold_rows)
    folds_df.to_csv(out_dir / "clean_folds.csv", index=False)

    summary_rows = []
    classwise_rows = []
    for mi, name in enumerate(models):
        row = dict(status="exploratory", model=name)
        for metric_key, boot_arr in {**boot_overall, **boot_recalls}.items():
            vals = boot_arr[:, :, mi].mean(1) * 100.0
            row[metric_key], row[f"{metric_key}_lo"], row[f"{metric_key}_hi"] = interval(vals)
            if metric_key in disc_seed:
                seed_vals = 100.0 * disc_seed[metric_key][:, mi]
            else:
                cls_idx = LABELS.index(metric_key.split("_")[0])
                seed_vals = 100.0 * det_seed["recall"][:, mi, cls_idx]
            row[f"{metric_key}_seed_sd"] = float(seed_vals.std(ddof=1)) if len(seed_vals) > 1 else 0.0
        for ckey in ("ece", "brier", "nll"):
            row[ckey] = float(cal_seed[ckey][:, mi].mean())
            row[f"raw_{ckey}"] = float(raw_seed[ckey][:, mi].mean())
        row["collapsed_runs"] = int(((folds_df.model == name) & (folds_df.classes_predicted <= 1)).sum())
        summary_rows.append(row)

        for ci, label in enumerate(LABELS):
            classwise_rows.append(
                dict(
                    status="exploratory",
                    model=name,
                    label=label,
                    support=int((y == ci).sum()),
                    recall=100.0 * float(det_seed["recall"][:, mi, ci].mean()),
                    recall_seed_sd=100.0 * float(det_seed["recall"][:, mi, ci].std(ddof=1)),
                    precision=100.0 * float(det_seed["precision"][:, mi, ci].mean()),
                    f1=100.0 * float(det_seed["f1"][:, mi, ci].mean()),
                    specificity=100.0 * float(det_seed["specificity"][:, mi, ci].mean()),
                    **{f"pred_{l}": float(cm_seed[:, mi, ci, j].mean()) for j, l in enumerate(LABELS)},
                )
            )

    summary_df = pd.DataFrame(summary_rows)
    classwise_df = pd.DataFrame(classwise_rows)
    summary_df.to_csv(out_dir / "clean.csv", index=False)
    classwise_df.to_csv(out_dir / "classwise.csv", index=False)

    # Paired contrasts within this experiment (vs eeg_svm and vs joint_scratch if present)
    within_rows = []
    for ref in ("eeg_svm", "joint_scratch", "eeg_dino"):
        if ref not in models:
            continue
        ri = models.index(ref)
        for mi, name in enumerate(models):
            for metric_key, boot_arr in boot_overall.items():
                diff = (boot_arr[:, :, mi] - boot_arr[:, :, ri]).mean(1) * 100.0
                pt, lo, hi = interval(diff)
                within_rows.append(
                    dict(status="exploratory", model=name, reference=ref, metric=metric_key, diff_pp=pt, lo=lo, hi=hi)
                )
    pd.DataFrame(within_rows).to_csv(out_dir / "paired_within.csv", index=False)

    paired_v1_df = pd.DataFrame()
    if compare_v1 and V1_PRED_DIR.exists():
        v1_preds = np.empty((len(seeds), len(V1_MODELS), n_trials), dtype=np.int64)
        for si, seed in enumerate(seeds):
            for fold in folds:
                with np.load(V1_PRED_DIR / f"seed{seed}_fold{fold}.npz") as d:
                    idx = d["idx"]
                    v1_preds[si, :, idx] = d["logits"][-1, :, 0].argmax(-1).T
        v1_boot, _ = participant_bootstrap_metrics(v1_preds, y, keys)
        v1_rows = []
        for mi, name in enumerate(models):
            refs = [name] if name in V1_MODELS else []
            for extra in ("eeg_svm", "joint_cross_dino"):
                if extra not in refs:
                    refs.append(extra)
            for ref in refs:
                ri = V1_MODELS.index(ref)
                for metric_key in ("accuracy", "macro_f1", "balanced_accuracy", "specificity"):
                    diff = (boot_overall[metric_key][:, :, mi] - v1_boot[metric_key][:, :, ri]).mean(1) * 100.0
                    pt, lo, hi = interval(diff)
                    v1_rows.append(
                        dict(
                            status="exploratory",
                            model=name,
                            v1_reference=ref,
                            metric=metric_key,
                            new_minus_v1_pp=pt,
                            lo=lo,
                            hi=hi,
                        )
                    )
        paired_v1_df = pd.DataFrame(v1_rows)
        paired_v1_df.to_csv(out_dir / "paired_vs_v1.csv", index=False)

    (out_dir / "summary_meta.json").write_text(
        json.dumps({"status": "exploratory", "prior_test_exposure": True, "models": list(models), "n_trials": n_trials}, indent=2),
        encoding="utf-8",
    )
    return summary_df, classwise_df, paired_v1_df
