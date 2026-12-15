# RoboDINO-Bio Exploratory Follow-Up Summary (`exploratory_v2`)

**Status: Exploratory (`prior_test_exposure = true`). Noise robustness was NOT retested; the DINO vs. SVM difference remains inconclusive.** All experiments ran on branch `exploratory-v2` inside `RoboDINO_Bio/results/exploratory_v2/`, leaving `joint_dreamer_v1` untouched. Every run used the exact 414 DREAMER trials, 23 participants, 5 subject-disjoint folds, and 3 seeds (`42, 43, 44`), with all hyperparameters and model choices selected strictly on per-fold validation (`val`) participants. All Exp 1–5 metrics evaluate clean trials only; synthetic artifact / CMRS robustness from `joint_dreamer_v1` was not re-evaluated.

## Why DINO Originally Trailed the SVM (`joint_dreamer_v1` Diagnosis)
1. **Confounded teacher centering & harmful symmetric cross-modal loss:** Turning on `cross_modal_weight=1` in `robodino_training.py` silently switched `self.center` from `joint`-only to pooling `eeg + ecg + joint`, collapsing teacher marginal entropy (`3.86 -> 2.77`), while symmetric `ecg <-> eeg` distillation pulled strong EEG (`~40%`) toward weak ECG (`~34%`).
2. **Capacity mismatch & unstable fine-tuning:** `joint` (`20,931` params) was 2.4×–3.3× larger than `eeg` (`8,595`) and `ecg` (`6,339`); `TrialEncoder` had `dropout=0`; fine-tuning used 2 batches/epoch (`chunk(2)`) with constant LR, causing epoch-1 overfitting; and modality dropout zeroed raw inputs *before* `Linear + LayerNorm`, injecting synthetic bias+position tokens.
3. **Under-trained SSL & dead clean band:** SSL ran only 16 epochs (`64` steps) with `128` prototypes on ~252 trials, weak `0.05` jitter on z-scored features, and a `45–63 Hz` band attenuated by the `0.5–45 Hz` bandpass filter.

## Key Old vs. New Comparison (100% Labels, 5 Folds × 3 Seeds, Exploratory)

| Study / Model | Accuracy % | Macro-F1 % `[95% CI]` ± SD | Sensitivity % | Specificity % | Recall (L / M / H) % |
| --- | ---: | ---: | ---: | ---: | --- |
| `v1` `eeg_svm` (baseline) | 41.06 | **40.90** `[36.51, 44.77]` ±0.00 | 41.53 | 70.44 | 44.7 / 41.2 / 38.7 |
| `v1` `joint_scratch` (baseline) | 37.20 | **37.02** `[32.93, 40.59]` ±1.34 | 37.95 | 68.96 | 45.0 / 35.3 / 33.5 |
| `v1` `eeg_dino` (baseline) | 35.99 | **35.48** `[31.57, 39.13]` ±3.23 | 36.82 | 68.24 | 50.9 / 27.2 / 32.4 |
| `v1` `joint_cross_dino` (baseline) | 35.35 | **35.17** `[31.02, 38.68]` ±1.23 | 36.26 | 68.10 | 41.2 / 37.0 / 30.6 |
| `exp1` `joint_rf` (val-tuned spectral) | 41.06 | **40.36** `[36.46, 43.62]` ±0.10 | 40.46 | 69.83 | 41.5 / 35.3 / 44.6 |
| `exp1` `eeg_svm` (val-tuned spectral) | 40.10 | **39.83** `[35.61, 43.66]` ±0.00 | 40.24 | 69.74 | 39.5 / 42.0 / 39.2 |
| `exp1` `joint_scratch` (matched ~15.8k) | 38.16 | **37.82** `[33.62, 41.83]` ±0.95 | 38.82 | 69.24 | 47.7 / 33.6 / 35.2 |
| `exp1` `eeg_dino` (matched ~15.8k) | 37.12 | **36.62** `[32.55, 40.59]` ±2.18 | 37.39 | 68.53 | 45.9 / 30.0 / 36.3 |
| `exp2` `joint_cross_eeg_to_ecg` (per-branch, 1-way) | 37.04 | **36.65** `[32.54, 40.53]` ±0.95 | 37.44 | 68.66 | 45.0 / 31.9 / 35.4 |
| `exp3` `joint_dino_ssl_full` (64ep, 32p, aug) | 37.12 | **36.72** `[32.58, 40.45]` ±1.38 | 37.56 | 68.79 | 47.1 / 30.3 / 35.4 |
| `exp4` `joint_dino` (DE + asymmetry) | 39.29 | **39.03** `[35.18, 42.72]` ±0.44 | 39.91 | 69.78 | 46.2 / 37.3 / 36.3 |
| `exp4` `joint_cross_dino` (DE + asymmetry) | 38.65 | **38.33** `[34.28, 42.19]` ±0.87 | 39.20 | 69.46 | 46.2 / 35.3 / 36.1 |
| `exp4` `eeg_svm` (DE + asymmetry) | 39.13 | **37.86** `[35.38, 40.10]` ±0.00 | 37.94 | 68.79 | 37.7 / 30.3 / 45.9 |
| `exp5` `joint_cross_dino` (raw 1s patches) | 38.33 | **37.04** `[33.10, 40.51]` ±3.84 | 37.28 | 68.69 | 38.9 / 28.6 / 44.4 |
| `exp5` `joint_scratch` (raw 1s patches) | 35.19 | **34.32** `[31.33, 36.92]` ±1.68 | 34.65 | 67.22 | 31.0 / 35.0 / 37.9 |

## What Worked, What Did Not, and Why
- **What worked:**
  - **Capacity matching + clean fine-tuning (Exp 1):** Eliminated the 3.3× parameter gap, fixed post-projection modality masking, and let `eeg_dino` (`36.62%`) beat matched `eeg_scratch` (`34.35%`) by `+2.27 pp [+0.76, +3.83]`.
  - **Separating centering & one-way distillation (Exp 2):** Confirmed the `v1` pooled-centering bug hurt even with zero cross-loss (`36.27% -> 35.66%`); per-branch centering + one-way `EEG→ECG` recovered `+2.34 pp` over `v1`-style cross-modal DINO (`34.31% -> 36.65%`).
  - **Differential Entropy + hemispheric asymmetry (Exp 4):** Replacing `v1` spectral features (and dropping the dead `45–63 Hz` band) yielded our strongest neural result: **`exp4 joint_dino` (`39.03%`, SD `0.44`)** beat `exp4 joint_scratch` (`35.78%`) by `+3.25 pp [+1.29, +5.18]`, beat `v1 joint_cross_dino` by `+3.86 pp [+0.66, +7.28]`, and outperformed `exp4 eeg_svm` (`37.86%`) on the exact same features (`+1.17 pp`).
- **What did not work:**
  - **Symmetric `ECG→EEG` distillation (Exp 2):** Weak ECG representations (`~33–36%`) dragged EEG down whenever ECG was allowed to supervise EEG.
  - **Aggressive spectral masking with cross-loss (Exp 3):** Channel/band/window dropout on already-compressed 6s vectors (`34.91%`) over-corrupted the 252-trial SSL target.
  - **Raw-signal 1D-patch transformer (Exp 5):** DINO + one-way cross-loss improved over raw scratch (`37.04%` vs `34.32%`), but raw waveforms still underperformed domain-engineered DE features (`39.03%`) and spectral tree/SVM baselines (`40.36%`–`40.90%`) in the 23-subject regime. *(To finish within CPU budget, Exp 5 replaced the multi-layer Conv1d stem with a factorized `Linear(patch, 8) -> Linear(ch*8, dim)` patch embedding at `~20.8k` matched params, used `32` SSL epochs, `1` local crop, `24` FT epochs, `batch_size=48`, `4` val-grid configs, and `8` workers.)*
- **Bottom line for viva (inconclusive DINO vs. SVM, clean-only):** Fixing engineering bugs and switching to DE + asymmetry closed most of the gap (`35.17% -> 39.03%` macro-F1) and proved DINO *can* beat a supervised transformer on DE features (`+3.25 pp [+1.29, +5.18]`). However, **the DINO vs. SVM difference is inconclusive**: `exp4 joint_dino` (`39.03%`) differs from `exp4 eeg_svm` (`37.86%`) by `+1.17 pp [-3.43, +6.12]` and from `v1 eeg_svm` (`40.90%`) by `-1.87 pp [-7.24, +3.90]`—both 95% intervals cross zero. Noise robustness (`CMRS v1`) was not retested in `exploratory_v2`.
