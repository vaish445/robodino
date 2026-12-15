# RoboDINO-Bio: Cross-Modal Self-Distillation for Joint EEG–ECG Arousal Recognition and Robustness Benchmarking

RoboDINO-Bio investigates whether DINO-style cross-modal self-distillation over synchronized electroencephalography (EEG) and electrocardiography (ECG) improves three-class affect recognition and robustness under single-sensor contamination on the DREAMER dataset. Across five subject-disjoint folds and three seeds (414 unique film trials from 23 participants), **the primary experimental result is negative**: the proposed compact joint cross-modal DINO model did not outperform supervised transformer training or classical baselines on clean discrimination, and it failed both pre-registered robustness criteria against unimodal controls under synthetic sensor artifacts. All code, sealed predictions, frozen source snapshots, unit tests, and negative outcomes are preserved for audit and critique.

> **TL;DR of findings (Negative Result)**
> - **Clean classification (`joint_dreamer_v1`, 100% training labels):** Joint cross-modal DINO achieved **35.35%** accuracy and **35.17%** macro-F1 (95% CI `[31.02, 38.68]`), trailing the joint supervised transformer (**37.02%** macro-F1; paired difference **-1.85 pp**, `[-4.11, 0.47]`) and an EEG-only RBF SVM (**40.90%** macro-F1; paired difference **-5.72 pp**, `[-10.11, -1.09]`).
> - **Primary robustness hypothesis (`analysis/primary.json`):** Cross-Modal Robustness Score (**CMRS v1**) was **-0.28 pp** (exact `-0.2783 pp`, 95% CI `[-2.97, 2.50]`), with noisy balanced-accuracy gain over affected unimodal DINO of **+0.27 pp** (95% CI `[-2.76, 3.07]`). Neither lower 95% bound exceeded zero; the primary robustness criterion was **not met**.
> - **Earlier EEG-only repair (`research_grade_v2`, separate raw-waveform study):** After fixing a historical frozen-teacher bug (`36/36` backbone tensors unchanged in the early CPU pilot), fine-tuned EEG DINO achieved **33.20%** macro-F1 versus **33.48%** for a scratch EEG ViT (paired delta **-0.28 pp**, exact `-0.2809 pp`, 95% CI `[-1.98, +1.66]`, with **2/15** collapsed runs). *(Note: `-0.278` CMRS and `-0.281` paired macro-F1 delta are two distinct metrics that both round to `-0.28 pp`.)*
> - **Exploratory follow-up (`exploratory_fusion`):** A post-hoc, non-DINO quality-gated SVM ensemble improved noisy balanced accuracy over affected unimodal SVMs by **+3.91 pp** in `summary.csv` (rounded as `+3.92` in narrative docs; exact `3.9146 pp`, 95% CI `[1.11, 6.57]`), while its CMRS CI (`[-2.09, 7.17]`) still included zero. It does not validate DINO.
> - **No state-of-the-art claim:** Published binary DREAMER scores (e.g., BRAD-Net, EmoDLNet) and pooled 80/20 splits (Piho 2019) are not directly comparable to this 3-class, trial-level, participant-disjoint protocol.

## Table of Contents

1. [Motivation and Research Question](#1-motivation-and-research-question)
2. [Dataset and Task](#2-dataset-and-task)
3. [Method](#3-method)
4. [Evaluation Protocol](#4-evaluation-protocol)
5. [Robustness and Reliability Benchmark](#5-robustness-and-reliability-benchmark)
6. [Results](#6-results)
7. [Interpretability and Attribution Checks](#7-interpretability-and-attribution-checks)
8. [Hypotheses for Underperformance](#8-hypotheses-for-underperformance)
9. [Threats to Validity and Limitations](#9-threats-to-validity-and-limitations)
10. [Related Work and Novelty Boundary](#10-related-work-and-novelty-boundary)
11. [Repository Map](#11-repository-map)
12. [Reproducibility](#12-reproducibility)
13. [Known Issues and Housekeeping](#13-known-issues-and-housekeeping)
14. [Future Work](#14-future-work)
15. [Citation and License](#15-citation-and-license)

---

## 1. Motivation and Research Question

Wearable and low-cost physiological affect systems collect noisy, multi-channel biosignals in which one sensor modality (for example, forehead/scalp EEG electrodes or chest ECG leads) may experience motion bursts, contact steps, electrode broadband noise, or powerline interference while the other remains clean. A central question in multimodal representation learning is whether cross-modal self-supervised pretraining can bind synchronized EEG and ECG streams tightly enough that the joint predictor maintains both class discrimination and probability calibration when one sensor is corrupted.

**Primary research question ([`RESEARCH_PROTOCOL.md`](RESEARCH_PROTOCOL.md)):**
> *When one sensing modality is contaminated, does a joint EEG–ECG representation preserve discrimination and calibration better than a corresponding unimodal representation?*

Evaluating this claim requires three safeguards enforced throughout the project:
1. **Separate accuracy from class collapse:** Under class imbalance (`43.72%` high arousal in DREAMER), a trivial classifier that predicts only the majority class achieves `43.72%` accuracy while scoring `33.33%` balanced accuracy and `20.28%` macro-F1.
2. **Separate degradation slope from useful accuracy:** A weak or near-constant predictor can degrade by nearly zero points under noise. Clean accuracy, noisy balanced accuracy, opposite-clean-modality controls, and Expected Calibration Error (ECE) must be inspected together rather than compressed into one retention ratio.
3. **Compare against matched classical controls:** Without unimodal/joint Logistic Regression, RBF SVM, and Random Forest baselines sharing the exact same splits and preprocessing, neural fusion capacity cannot be separated from feature informativeness.

---

## 2. Dataset and Task

The sole empirical input across all studies is the local `DREAMER.mat` file ([Katsigiannis & Ramzan, 2018](https://pubmed.ncbi.nlm.nih.gov/28368836/)), verified via SHA-256 checksum `35eed939e6f206a0938b13ba063178e2795ef1739b9cac8e5704a968393f3463` in [`protocol.json`](RoboDINO_Bio/results/joint_dreamer_v1/protocol.json). `DREAMER.mat` is gitignored and not redistributed in this repository.

| Property | Specification |
| --- | --- |
| Participants & trials | 23 participants $\times$ 18 film-clip trials = **414** synchronized trials |
| Modalities | EEG: 14 channels @ 128 Hz (`AF3..AF4`); ECG: 2 channels @ 256 Hz |
| Target task | 3-class **arousal** from self-reported integer ratings $r \in \{1,2,3,4,5\}$ |
| Class mapping | `0` = low ($r \in \{1,2\}$): **114** trials; `1` = mid ($r = 3$): **119** trials; `2` = high ($r \in \{4,5\}$): **181** trials |
| Label caveat | **These are self-reported arousal ratings, not clinical or physiological stress labels.** `run_research_protocol` explicitly rejects `"stress"` as a target. |

Two distinct preprocessing pipelines exist across the repository and must not be pooled:
- **Raw-waveform EEG window pipeline (`robo-dino-model-67947a.ipynb`, `run_eeg_study.py`, `run_research_grade.py`):** Per-trial mean removal, 4th-order `0.5–45 Hz` zero-phase Butterworth bandpass, `50 Hz` IIR notch (`Q = 30`), segmented into `4 s` windows (`512` samples) with `2 s` stride (`256` samples), standardized using training-participant statistics only (`[-10, 10]` clipping in `run_eeg_study.py`).
- **Joint spectral-token pipeline (`joint_data.py` -> `joint_dreamer_v1`):** Each trial and its paired resting baseline undergo 4th-order `0.5–45 Hz` Butterworth `sosfiltfilt` bandpass (`joint_data.py` L37–41). The **final 60 seconds** are retained to eliminate trial-duration leakage and split into **10 nonoverlapping 6-second windows** (`768` EEG samples, `1,536` ECG samples). Hann-windowed FFT log mean band powers are computed for:
  - **EEG (112 features/window):** 7 bands (`0.5–4, 4–8, 8–13, 13–20, 20–30, 30–45, 45–63 Hz`) + log variance across 14 channels ($14 \times 8 = 112$).
  - **ECG (18 features/window):** 6 bands (`0.5–2, 2–5, 5–10, 10–20, 20–40, 40–63 Hz`) + log variance + 2 normalized circular FFT-autocorrelation periodicity summaries over `0.38–1.45 s` (`5–32 Hz` filtered) across 2 channels ($2 \times 9 = 18$). These ECG periodicity values are a coarse 6-second proxy, **not** validated beat-to-beat HRV estimates.
  - **Baseline subtraction & scaling:** The mean resting-baseline feature vector of that participant/trial is subtracted from each stimulus window, standardized using training-subject statistics only ($\sigma$ floored at $10^{-5}$), and clipped to $[-5, 5]$. Note that the `45–63 Hz` band carries virtually no clean signal post-filtering, but remains sensitive to post-filter synthetic `50 Hz` and `60 Hz` interference.

---

## 3. Method

### 3.1 Architecture (`joint_dreamer_v1` vs. Raw-Patch EEG ViT)

In the primary joint study ([`joint_train.py`](joint_train.py) and [`robodino_training.py`](robodino_training.py)), each modality passes through a compact `TrialEncoder` over 10 temporal window tokens (no `[CLS]` token; mean-pooled representation):

1. **Modality Encoders (`TrialEncoder`):** Linear token projection ($112 \to 24$ for EEG; $18 \to 24$ for ECG), learned positional embeddings $\in \mathbb{R}^{1 \times 10 \times 24}$, one pre-norm `TransformerEncoderLayer` ($D=24$, 2 heads, FFN width 48, GELU, encoder `dropout=0`), and final `LayerNorm`.
2. **Projection Space (`ResearchBackbone`):** Each modality mean-pooled summary $e, c$ passes through `LayerNorm(24) -> Linear(24, 24)` to produce $h_E, h_C$.
3. **Bidirectional Cross-Attention Fusion:** Pooled EEG query $\bar{e}$ attends over ECG tokens $C$, and pooled ECG query $\bar{c}$ attends over EEG tokens $E$ (`nn.MultiheadAttention`, 2 heads). Residual-augmented modality summaries are concatenated, normalized, and projected:
   $$h_J = W_F\,\mathrm{LN}\!\left([\,h_E + \mathrm{MHA}(\bar{e}, C, C)\;;\; h_C + \mathrm{MHA}(\bar{c}, E, E)\,]\right) + b_F$$
4. **Heads:** Pretraining attaches a `SharedPrototypeHead` (`Linear(24->48) -> GELU -> Linear(48->128)` followed by L2-normalized cosine similarity against `128` shared prototype vectors). Downstream fine-tuning discards the prototype head and attaches `Dropout(0.1) -> Linear(24, 3)`.

Downstream parameter counts differ substantially between arms in `joint_dreamer_v1` (`analysis/training_checks.csv`): **8,595** (EEG), **6,339** (ECG), and **20,931** (Joint). By contrast, the earlier raw-waveform EEG-only studies (`eeg_explainability_pilot` and `research_grade_v2`) used the notebook's `SignalEncoder` (`14 channels × 8 half-second 64-sample patches = 112` channel-major tokens + `CLS`, 2 blocks, `dim=32`, 2 heads, FFN=64, **21,219** classifier parameters), while the original 6-layer Kaggle notebook used `dim=192`, 6 blocks, and 6 heads.

```mermaid
flowchart LR
    EEG["EEG Input (10 x 112)"] --> EE["TrialEncoder_EEG (D=24, 1 block, 2 heads)"]
    ECG["ECG Input (10 x 18)"] --> CE["TrialEncoder_ECG (D=24, 1 block, 2 heads)"]
    EE -->|"mean pool e_bar"| EP["LN + Linear -> h_E (24)"]
    CE -->|"mean pool c_bar"| CP["LN + Linear -> h_C (24)"]
    EE -->|"tokens E (10 x 24)"| C2E["MHA: c_bar attends to E"]
    CE -->|"tokens C (10 x 24)"| E2C["MHA: e_bar attends to C"]
    EP --> ADD1["h_E + MHA_e2c"]
    E2C --> ADD1
    CP --> ADD2["h_C + MHA_c2e"]
    C2E --> ADD2
    ADD1 --> FUS["Concat -> LN -> Linear(48->24) -> h_J"]
    ADD2 --> FUS
    EP -. "Pretrain only" .-> PH["SharedPrototypeHead (24->48->128 cosine)"]
    CP -. "Pretrain only" .-> PH
    FUS -->|"Pretrain"| PH
    FUS -->|"Fine-tune"| CLS["Dropout(0.1) -> Linear(24->3)"]
```

### 3.2 Self-Supervised Objective, Stabilization, and Diagnostics

Following DINO ([Caron et al., 2021](https://openaccess.thecvf.com/content/ICCV2021/papers/Caron_Emerging_Properties_in_Self-Supervised_Vision_Transformers_ICCV_2021_paper.pdf)), `CrossModalDINO` maintains a gradient-updated student $(g_S \circ f_S)$ and a gradient-free teacher $(g_T \circ f_T)$ (`requires_grad=False`, `.eval()`). Training generates **2 global views** (all 10 windows) and **1 aligned local view** (5 consecutive windows preserving temporal offset), each perturbed in standardized feature space with uniform amplitude scaling $\sim \mathcal{U}(0.8, 1.2)$ and additive Gaussian noise $\mathcal{N}(0, 0.05^2)$.

For teacher logits $z_T$ and student logits $z_S$, prototype distributions are sharpened at $\tau_T = 0.04$ and $\tau_S = 0.1$:
$$p_{T,k}^{m} = \operatorname{softmax}_k\!\left(\frac{g_T(h_T^m) - c}{0.04}\right), \qquad p_{S,k}^{m} = \operatorname{softmax}_k\!\left(\frac{g_S(h_S^m)}{0.1}\right)$$

Over valid teacher-global ($v \in \{0,1\}$) and student-other ($u \neq v$) view pairs $\mathcal{P}$ ($|\mathcal{P}| = 4$), the objective combines same-representation joint distillation with symmetric cross-modal distillation across shared prototypes:
$$\mathcal{L}_{\mathrm{DINO,joint}} = \frac{1}{|\mathcal{P}|} \sum_{(v,u)\in\mathcal{P}} H\!\left(p_T^{J,v},\, p_S^{J,u}\right), \qquad \mathcal{L}_{\mathrm{cross}} = \frac{1}{2|\mathcal{P}|} \sum_{(v,u)\in\mathcal{P}} \left[ H\!\left(p_T^{E,v},\, p_S^{C,u}\right) + H\!\left(p_T^{C,v},\, p_S^{E,u}\right) \right]$$
$$\mathcal{L} = \mathcal{L}_{\mathrm{DINO,joint}} + \lambda_{\mathrm{cross}}\,\mathcal{L}_{\mathrm{cross}}$$
where $H(p, q) = -\sum_{k=1}^{128} p_k \log q_k$ and $\lambda_{\mathrm{cross}} = 1$ for `joint_cross_dino` (`0` for `joint_dino`). Prototypes are frozen for epoch `0`. Teacher parameters follow an EMA schedule $\theta_T \leftarrow a_e\theta_T + (1-a_e)\theta_S$ with $a_e = 0.94 + 0.059 e / 16$ (`joint_train.py` L115, reaching $\approx 0.99531$ over 16 SSL epochs at AdamW LR `0.001`, weight decay `0.01`), and the teacher center updates via $c \leftarrow 0.9c + 0.1\overline{g_T}$. Pretraining logs `teacher_entropy`, `teacher_feature_std`, `teacher_marginal_entropy`, and `teacher_information_gap` per epoch to expose representation collapse.

> **Centering-Policy Confound (`robodino_training.py` L210–212):** When `cross_modal_weight == 0` (`joint_dino`), the teacher center `c` averages joint teacher logits only; when `cross_modal_weight > 0` (`joint_cross_dino`), `c` pools EEG, ECG, and joint teacher logits together. The contrast between `joint_cross_dino` and `joint_dino` therefore confounds the cross-modal loss term with this centering-policy difference.

```mermaid
flowchart TD
    D["DREAMER.mat (23 subjects, 414 trials)"] -->|"Bandpass 0.5-45Hz, last 60s -> 10x6s spectral tokens + resting baseline subtraction"| C["clean.npz"]
    C --> SP["5 Subject-Disjoint Folds (train / val / test) x 3 Seeds"]
    SP -->|"Train subjects only, NO labels"| NORM["Fit train mean/std, clip to [-5, 5]"]
    NORM --> SSL["SSL Pretraining (16 epochs, AdamW, 2 global + 1 local view, EMA teacher)"]
    SSL -->|"Export teacher (requires_grad=True restored)"| FT["Supervised Fine-Tuning (24 epochs, inverse-freq weights, 0.05 label smoothing, p=0.1 modality dropout)"]
    NORM --> CLS["Classical Baselines (LR, RBF SVM, RF on trial mean+std)"]
    FT -->|"Select checkpoint by clean val trial macro-F1"| VAL["Clean Validation Set -> Fit scalar Temperature T*"]
    CLS --> VAL
    VAL -->|"Freeze weights & T* before test"| TEST["Outer Held-Out Test (181 paired conditions: clean + 5 artifacts x 4 severities x 3 repeats x 3 scenarios)"]
    TEST --> MET["Trial-Level Metrics + 5,000-Draw Participant Bootstrap + CMRS v1"]
```

---

## 4. Evaluation Protocol

The evaluation design enforces strict separation of training, selection, calibration, and testing across [`joint_train.py`](joint_train.py), [`joint_predict.py`](joint_predict.py), [`joint_analyze.py`](joint_analyze.py), and [`research_evaluation.py`](research_evaluation.py):

- **Subject-disjoint folds & seeds:** Five fixed splits from [`splits_subjectwise.json`](RoboDINO_Bio/results/splits_subjectwise.json) evaluated across seeds `42, 43, 44` (15 seed/fold runs). Each of the 23 participants appears in an outer test set once per seed:

| Fold | Train Participants | Validation Participants | Test Participants | Test Subject IDs (0-based) |
| ---: | ---: | ---: | ---: | --- |
| `0` | 14 | 4 | 5 | `3, 6, 15, 17, 19` |
| `1` | 14 | 5 | 4 | `0, 2, 7, 8` |
| `2` | 13 | 5 | 5 | `5, 10, 11, 13, 18` |
| `3` | 14 | 4 | 5 | `4, 9, 14, 16, 20` |
| `4` | 14 | 5 | 4 | `1, 12, 21, 22` |

- **Classical baseline controls (`joint_train.py` L215–218):** Each classical pipeline uses `StandardScaler` fitted strictly on labeled training trials followed by `LogisticRegression(max_iter=1000, class_weight='balanced')`, `SVC(class_weight='balanced')` (RBF kernel), or `RandomForestClassifier(n_estimators=64, class_weight='balanced', min_samples_leaf=2)` on trial mean and standard deviation summaries. No extensive hyperparameter sweep was run.
- **Nested trial-level label budgets (`10%, 25%, 50%, 100%`):** Stratified sampling per class within each fold's training trials (`ceil(b * n_c)`). Realized fractions in `analysis/label_budgets.csv` are **10.68–10.71%** (`25–27 / 234–252`), **25.40–25.64%** (`60–64`), **50.40–50.43%** (`118–127`), and **100%** (`234–252`). Validation participant labels are used only for checkpoint selection and temperature scaling and represent an additional annotation cost.
- **Trial as the evaluation unit:** Because DREAMER assigns one rating to an entire film clip, `research_grade_v2` aggregates 8 evenly spaced windows per trial by probability averaging (`aggregate_trials`) and `joint_dreamer_v1` operates directly on trial-level 10-window sequences. **Why overlapping windows are not independent samples:** Neighboring `4 s` windows with `2 s` stride share 50% of their raw samples and inherit the identical trial arousal score; treating `9,215` fold-0 windows as independent observations (as in the early Kaggle notebook and pilot) artificially inflates sample size and yields anti-conservative confidence intervals.
- **Validation checkpoint selection & frozen temperature scaling:** Supervised neural arms fine-tune for `24` epochs (AdamW `lr=0.002`, `weight_decay=0.03`, inverse training-class frequency weights, `label_smoothing=0.05`; joint variants apply stochastic single-modality dropout `p=0.1`). All 17 methods share identical training trials and matched neural head initializations/batch orders (`validate` in `joint_validate.py`). Checkpoints are selected strictly on **clean validation trial macro-F1**. One scalar temperature $T^*$ per `(seed, fold, budget, model)` is fitted by minimizing NLL on **clean validation logits** and remains frozen across all 181 test conditions.
- **Participant-level bootstrap:** 5,000 resamples over the **23 participants** (`joint_stats.py`, seed `3721`), keeping all trials, 3 seeds, models, and corruption conditions paired within each sampled participant. Repeated seeds generate 3 correlated evaluations of the same 414 trials—not 1,242 independent trials.

---

## 5. Robustness and Reliability Benchmark

The corruption suite ([`robodino_benchmark.py`](robodino_benchmark.py), [`joint_data.py`](joint_data.py)) injects five synthetic residual artifacts in waveform space **after** fixed `0.5–45 Hz` filtering and **before** spectral feature extraction (leaving resting baselines clean):

| Artifact | Construction | Notes & Boundary |
| --- | --- | --- |
| `motion` | 3 Gaussian-enveloped bursts (`0.5–8 Hz`) + a random amplitude step | Approximates transient motion/contact steps |
| `electrode` | Gaussian broadband noise + impulses (`N/100` points) on $\lceil 0.3C \rceil$ channels | RMS normalized over *all* channels of the modality |
| `powerline50` | `50 Hz` sinusoid with uniform random channel phase | Injected post-filter (`< 64 Hz` Nyquist) |
| `powerline60` | `60 Hz` sinusoid with uniform random channel phase | Separate condition (`< 64 Hz` Nyquist) |
| `baseline_wander` | Random-phase low-frequency sinusoid in `0.1–0.5 Hz` | Short 6 s window drift proxy |

- **Severity grid, repeats & SNR:** Realizations are generated with deterministic SHA-256 seeds (`stable_seed` over repeat, artifact, modality, and sample ID—independent of model name or batch size), scaled so unit perturbation has $\mathrm{RMS}(\delta) = 2 \times \mathrm{RMS}(x_{\text{clean}})$ over channels and samples. Testing spans `3` repeats $\times$ `5` artifacts $\times$ `4` nonzero severities $\{0.25, 0.5, 0.75, 1\}$ (nominal SNRs $+6.02, 0, -3.52, -6.02\text{ dB}$) $\times$ `3` scenarios (`eeg`, `ecg`, `both`) + `1` clean condition = **181 conditions/trial**, producing `36,924` rows in `analysis/all_metrics.csv`. Uncorrupted sensor streams are verified bitwise unchanged (`paired_unaffected_streams: true` in `checks.json`).
- **Calibration metrics:** ECE uses 15 equal-width confidence bins; multiclass Brier is the mean **sum** of squared probability errors ($\in [0, 2]$); NLL uses natural logs. Both raw ($T=1$) and validation-calibrated ($T=T^*$) scores are exported.
- **CMRS v1 definition & weakness:** For joint balanced accuracy $J(s)$ and affected unimodal balanced accuracy $U_m(s)$ at severity $s$, CMRS v1 integrates the clean-adjusted degradation difference via the trapezoidal rule:
  $$\mathrm{CMRS}_{a,m} = 100 \int_0^1 \left[\{U_m(0) - U_m(s)\} - \{J(0) - J(s)\}\right] ds$$
  Positive values (in signed percentage points) indicate that the joint model loses less balanced accuracy than the affected unimodal baseline; negative values indicate worse relative degradation. **Known metric weakness:** A trivial or weak model already stuck near `33.33%` balanced accuracy can have near-zero degradation ($J(0) - J(s) \approx 0$) and obtain a deceptively favorable CMRS. Consequently, CMRS must be read alongside clean balanced accuracy, absolute noisy balanced-accuracy gain $\Delta_{\mathrm{noisy}}$, and comparison to the clean opposite-modality control.

---

## 6. Results

### 6.1 Evolution Across the Four Studies (Non-Comparable Protocols)

Results across the repository's four developmental stages cannot be pooled because subject splits, preprocessing, architectures, and evaluation units (`window` vs. `trial`) differ.

| Study Stage | Folder / Source | Modality & Input | Protocol & Eval Unit | Headline Result | Status & Key Limitation |
| --- | --- | --- | --- | --- | --- |
| **1. Historical Kaggle Notebook** | `robo-dino-model-67947a.ipynb` / [`recorded_results.csv`](recorded_results.csv) | EEG & EEG+ECG raw 4 s patches (`D=192`, 6 blocks) | **1 fold** (fold 0), 1 seed, **window-level** (`9,215` windows) | EEG+ECG DINO: `42.46%` acc, `34.24%` macro-F1; always-high: `44.12%` acc | Historical output; 1 fold only, anti-conservative overlapping windows |
| **2. Compact EEG Pilot (Faulty)** | [`RoboDINO_Bio/results/eeg_explainability_pilot/`](RoboDINO_Bio/results/eeg_explainability_pilot/metrics_comparison.csv) / [`EEG_PILOT_RESULTS.md`](EEG_PILOT_RESULTS.md) | EEG raw 4 s patches (`D=32`, 2 blocks) | **1 fold** (fold 0), 1 seed, **window-level**, different LR (`0.0002` vs `0.001`) | Scratch ViT: `39.86%` acc / `35.33%` F1; DINO: `46.61%` acc / **`21.19%` F1** | **Bug disclosed:** `36/36` DINO encoder tensors stayed frozen (`requires_grad=False`); predicted only `high` (`33.33%` BA) |
| **3. EEG-Only Repair (`research_grade_v2`)** | [`RoboDINO_Bio/results/research_grade_v2/`](RoboDINO_Bio/results/research_grade_v2/primary_summary.csv) / [`RESEARCH_REPAIR_REPORT.md`](RESEARCH_REPAIR_REPORT.md) | EEG raw 4 s patches (`D=32`, 2 blocks, `21,219` params) | **5 folds $\times$ 3 seeds**, **trial-level** (8 windows/trial, `414` trials/seed) | Scratch: `33.48%` F1; Fine-tuned DINO: **`33.20%` F1** ($\Delta = -0.281$ pp, `[-1.98, +1.66]`) | Bug fixed (`L2 > 0`); **2/15** DINO runs collapsed; DINO did not beat scratch or logreg (`33.74%`) |
| **4. Joint EEG–ECG Study (`joint_dreamer_v1`)** | [`RoboDINO_Bio/results/joint_dreamer_v1/`](RoboDINO_Bio/results/joint_dreamer_v1/analysis/clean.csv) / [`JOINT_RESEARCH_RESULTS.md`](JOINT_RESEARCH_RESULTS.md) | EEG+ECG 6 s spectral tokens + resting baseline (`D=24`, 1 block) | **5 folds $\times$ 3 seeds**, **trial-level**, 4 budgets, 181 noise conditions | Cross-DINO: **`35.17%` F1**; Joint Sup.: `37.02%`; EEG SVM: **`40.90%`**; CMRS **`-0.28` pp** | Primary study; negative CMRS & discrimination result; requires resting baseline |

*(Separate exploratory ablation work (`exp1`–`exp5`) resides on branch `exploratory-v2` under `RoboDINO_Bio/results/exploratory_v2/` and is excluded from the primary tables below.)*

### 6.2 Joint Study: Full-Label Clean Classification (`joint_dreamer_v1`, `budget = 100`)

All metrics below are from [`analysis/clean.csv`](RoboDINO_Bio/results/joint_dreamer_v1/analysis/clean.csv) averaged over seeds `42, 43, 44` across the 414 unique held-out trials per seed, with 5,000-draw participant-bootstrap 95% intervals.

| Model | Accuracy (%) [95% CI] | Macro-F1 (%) [95% CI] | Sensitivity (%) | Specificity (%) | Collapsed (/15) |
| --- | --- | --- | --- | --- | ---: |
| `eeg_scratch` | 36.55 [32.21, 40.90] | 36.20 [31.90, 40.33] | 37.35 | 68.56 | 0 |
| `eeg_dino` | 35.99 [32.05, 39.94] | 35.48 [31.57, 39.13] | 36.82 | 68.24 | 0 |
| `ecg_scratch` | 35.59 [32.69, 38.57] | 34.57 [31.50, 37.19] | 35.14 | 67.52 | 0 |
| `ecg_dino` | 34.70 [32.05, 37.44] | 34.03 [31.11, 36.43] | 34.55 | 67.15 | 0 |
| `joint_scratch` | 37.20 [33.17, 41.06] | 37.02 [32.93, 40.59] | 37.95 | 68.96 | 0 |
| `joint_dino` ($\lambda_{\text{cross}}=0$) | 36.47 [32.53, 40.58] | 36.19 [32.18, 39.82] | 37.28 | 68.63 | 0 |
| **`joint_cross_dino` (proposed)** | **35.35 [31.24, 39.21]** | **35.17 [31.02, 38.68]** | **36.26** | **68.10** | **0** |
| `eeg_lr` | 38.16 [32.85, 43.72] | 37.26 [31.61, 42.72] | 37.42 | 68.67 | 0 |
| **`eeg_svm` (top overall)** | **41.06 [36.96, 44.93]** | **40.90 [36.51, 44.77]** | **41.53** | **70.44** | **0** |
| `eeg_rf` | 39.94 [36.71, 43.32] | 38.54 [35.25, 41.67] | 38.54 | 69.06 | 0 |
| `ecg_lr` | 31.16 [26.57, 36.23] | 30.06 [25.81, 33.92] | 30.56 | 65.24 | 0 |
| `ecg_svm` | 35.02 [31.64, 38.41] | 33.72 [30.62, 36.70] | 33.79 | 66.63 | 0 |
| `ecg_rf` | 36.80 [32.85, 40.90] | 34.43 [31.04, 37.59] | 34.52 | 67.12 | 0 |
| `joint_lr` | 34.06 [29.71, 38.65] | 33.23 [28.22, 37.88] | 33.45 | 67.00 | 0 |
| `joint_svm` | 39.37 [33.57, 45.41] | 38.83 [33.11, 44.50] | 39.16 | 69.49 | 0 |
| `joint_rf` | 39.29 [35.27, 43.64] | 38.22 [34.39, 41.99] | 38.23 | 68.72 | 0 |
| `majority` | 43.72 [38.16, 50.00] | 20.28 [18.41, 22.22] | 33.33 | 66.67 | 15 |

**Paired clean macro-F1 differences (`joint_cross_dino` minus reference, [`paired_clean.csv`](RoboDINO_Bio/results/joint_dreamer_v1/analysis/paired_clean.csv)):** `-1.85 pp [-4.11, 0.47]` vs. `joint_scratch`; `-1.01 pp [-3.50, 1.38]` vs. `joint_dino`; `-0.31 pp [-3.32, 2.42]` vs. `eeg_dino`; `+1.14 pp [-1.71, 4.25]` vs. `ecg_dino`; and **`-5.72 pp [-10.11, -1.09]`** vs. `eeg_svm`.

![Clean macro-F1 comparison in joint_dreamer_v1](RoboDINO_Bio/results/joint_dreamer_v1/figures/01_performance.png)

### 6.3 Robustness Benchmark (`joint_dreamer_v1`, `budget = 100`)

From [`analysis/robustness.csv`](RoboDINO_Bio/results/joint_dreamer_v1/analysis/robustness.csv) and [`analysis/primary.json`](RoboDINO_Bio/results/joint_dreamer_v1/analysis/primary.json), pooling single-sensor contamination (`eeg` and `ecg` scenarios equally over 5 artifacts):

| Joint Model | Reference Control | Scenario | CMRS / Deg. Adv. (pp) [95% CI] | Noisy BA Gain (pp) [95% CI] | Joint Noisy BA (%) |
| --- | --- | --- | ---: | ---: | ---: |
| **`joint_cross_dino`** | `dino` (affected unimodal) | **`pooled`** | **`-0.28 [-2.97, 2.50]`** | **`+0.27 [-2.76, 3.07]`** | **35.06** |
| `joint_cross_dino` | `eeg_dino` | `eeg` only | -0.13 [-2.85, 2.93] | -0.71 [-4.37, 2.92] | 34.13 |
| `joint_cross_dino` | `ecg_dino` | `ecg` only | -0.43 [-3.68, 2.65] | +1.25 [-1.92, 4.21] | 36.00 |
| `joint_dino` | `dino` (affected unimodal) | `pooled` | -0.40 [-3.39, 2.53] | +1.18 [-1.29, 3.39] | 35.97 |
| `joint_scratch` | `scratch` (affected unimodal) | `pooled` | +0.14 [-2.37, 2.84] | +1.86 [-0.39, 3.80] | 36.04 |
| `joint_lr` | `lr` (affected unimodal) | `pooled` | +1.05 [-2.44, 4.62] | +0.68 [-1.39, 2.72] | 35.26 |
| `joint_rf` | `rf` (affected unimodal) | `pooled` | +0.04 [-1.41, 1.60] | +1.71 [-0.06, 3.64] | 37.09 |
| `joint_svm` | `svm` (affected unimodal) | `pooled` | +0.39 [-3.47, 4.09] | +1.96 [0.53, 3.44] | 35.98 |
| `joint_cross_dino` | `joint_dino` | `pooled` | +0.13 [-1.64, 1.75] | -0.90 [-1.95, 0.21] | 35.06 |
| `joint_cross_dino` | `joint_scratch` | `pooled` | +0.62 [-1.08, 2.40] | -0.98 [-2.12, 0.37] | 35.06 |
| `joint_cross_dino` | `opposite_clean_dino` | `pooled` | -1.02 [-3.13, 0.96] | -0.62 [-2.36, 1.39] | 35.06 |

Neither primary criterion (`both_lower_bounds_positive: false`) was met. Under EEG noise, `joint_cross_dino` dropped from `36.26%` clean balanced accuracy to `34.13%`, performing worse on average than leaving the unaffected `ecg_dino` model alone (`34.55%`) or relying on `opposite_clean_dino` (`35.68%` pooled reference). Meanwhile, `joint_svm` achieved a positive absolute noisy BA gain (`+1.96 pp`, `[0.53, 3.44]`) over affected unimodal SVMs, though its CMRS CI (`[-3.47, 4.09]`) still spanned zero.

**Per-artifact single-sensor breakdown (`joint_cross_dino` vs. affected unimodal DINO, `robustness.csv`):**

| Scenario | Artifact | CMRS v1 (pp) [95% CI] | Noisy BA Gain (pp) [95% CI] | Joint Noisy BA (%) | Affected Unimodal BA (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| `eeg` | `motion` | -0.15 [-2.77, 2.82] | -0.63 [-4.67, 3.16] | 34.75 | 35.38 |
| `eeg` | `electrode` | +0.27 [-2.65, 3.59] | -0.33 [-3.63, 2.88] | 34.80 | 35.12 |
| `eeg` | `powerline50` | -0.80 [-4.59, 3.46] | -1.46 [-5.94, 3.08] | 33.17 | 34.63 |
| `eeg` | `powerline60` | -0.80 [-4.59, 3.44] | -1.46 [-5.94, 3.07] | 33.17 | 34.63 |
| `eeg` | `baseline_wander` | +0.84 [-2.00, 3.66] | +0.34 [-4.50, 4.68] | 34.76 | 34.42 |
| `ecg` | `motion` | +0.57 [-3.06, 3.94] | +2.39 [-1.90, 6.08] | 36.40 | 34.01 |
| `ecg` | `electrode` | -3.33 [-7.13, 0.43] | -1.90 [-5.67, 2.13] | 34.69 | 36.59 |
| `ecg` | `powerline50` | -0.16 [-3.95, 3.42] | +1.49 [-2.08, 5.19] | 36.30 | 34.81 |
| `ecg` | `powerline60` | -0.16 [-3.93, 3.42] | +1.50 [-2.07, 5.19] | 36.30 | 34.80 |
| `ecg` | `baseline_wander` | +0.93 [-2.83, 4.50] | +2.80 [-0.96, 6.21] | 36.31 | 33.51 |

![Noise degradation curves](RoboDINO_Bio/results/joint_dreamer_v1/figures/03_noise.png)

### 6.4 Class-Wise Recall, Confusion Matrices, and Collapse Counts

In `joint_dreamer_v1` (`budget=100`, [`analysis/classwise.csv`](RoboDINO_Bio/results/joint_dreamer_v1/analysis/classwise.csv)), none of the 7 neural models collapsed to a single predicted class across the 15 seed/fold runs, though recall remained weak across classes:

| Model (`joint_dreamer_v1`) | Low Recall (%) (Support 114) | Mid Recall (%) (Support 119) | High Recall (%) (Support 181) | Mean Confusion Counts (Rows: True Low/Mid/High; Cols: Pred Low/Mid/High) |
| --- | ---: | ---: | ---: | --- |
| `joint_cross_dino` | 41.23 | 36.97 | 30.57 | `(47.00, 36.67, 30.33)` / `(44.00, 44.00, 31.00)` / `(55.67, 70.00, 55.33)` |
| `joint_scratch` | 45.03 | 35.29 | 33.52 | `(51.33, 35.00, 27.67)` / `(43.00, 42.00, 34.00)` / `(57.00, 63.33, 60.67)` |
| `eeg_svm` | 44.74 | 41.18 | 38.67 | `(51.00, 34.00, 29.00)` / `(28.00, 49.00, 42.00)` / `(51.00, 60.00, 70.00)` |
| `majority` | 0.00 | 0.00 | 100.00 | `(0.00, 0.00, 114.00)` / `(0.00, 0.00, 119.00)` / `(0.00, 0.00, 181.00)` |

![Confusion comparison in joint_dreamer_v1](RoboDINO_Bio/results/joint_dreamer_v1/figures/02_confusion.png)

For comparison within the **separate earlier EEG-only studies** (raw `4 s` patches):
- **Faulty EEG CPU Pilot (`RoboDINO_Bio/results/eeg_explainability_pilot/`, 1 fold, window-level):** `eeg_dino_finetuned` predicted `high` for all `9,215` windows (`0 / 0 / 2,433`; `0 / 0 / 2,487`; `0 / 0 / 4,295`), yielding `0.00%` low/mid recall and `100.00%` high recall, vs. `eeg_vit_scratch` (`16.73% / 35.95% / 55.23%`).
- **Repaired `research_grade_v2` ([`primary_summary.csv`](RoboDINO_Bio/results/research_grade_v2/primary_summary.csv), [`classwise_summary.csv`](RoboDINO_Bio/results/research_grade_v2/classwise_summary.csv), 5 folds $\times$ 3 seeds, trial-level):**
  - `vit_scratch`: Acc `37.04%`, Macro-F1 `33.48% [29.89, 36.28]`, Sens `34.14%`, Spec `67.23%`, Recall `(30.70% / 18.49% / 53.22%)`, **0/15** collapsed runs, ECE `0.0308`, Brier `0.6691`, NLL `1.1055`.
  - `dino_finetuned`: Acc `38.57%`, Macro-F1 `33.20% [29.11, 36.64]`, Sens `34.50%`, Spec `67.43%`, Recall `(27.78% / 14.57% / 61.14%)`, **2/15** collapsed runs, ECE `0.0301`, Brier `0.6672`, NLL `1.1040`; mean confusion counts `(31.67, 18.33, 64.00)` / `(33.33, 17.33, 68.33)` / `(43.33, 27.00, 110.67)`.
  - `dino_linear_probe`: Acc `35.27%`, Macro-F1 `33.86% [30.33, 36.89]`, **0/15** collapsed, ECE `0.0228`, Brier `0.6701`, NLL `1.1056`.
  - `random_linear_probe`: Acc `34.22%`, Macro-F1 `32.27% [28.92, 35.14]`, **0/15** collapsed, ECE `0.0205`, Brier `0.6693`, NLL `1.1038`.
  - `spectral_logreg`: Acc `34.54%`, Macro-F1 `33.74% [28.70, 38.90]`, **0/15** collapsed, ECE `0.0538`, Brier `0.6770`, NLL `1.1157`.
  - `majority`: Acc `43.72%`, Macro-F1 `20.28% [18.33, 21.93]`, **15/15** collapsed, ECE `0.0007`, Brier `0.6573`, NLL `1.0859`.
  - Paired DINO-minus-scratch difference in `v2` (`paired_dino_vs_scratch.csv`): Accuracy `+1.53 pp [-0.89, +4.11]`, Macro-F1 **`-0.28 pp [-1.98, +1.66]`** (`-0.2809 pp`), Sensitivity `+0.36 pp [-1.50, +2.19]`, Specificity `+0.20 pp [-0.78, +1.23]`.

| Faulty Pilot Confusion (`eeg_explainability_pilot`) | Repaired `research_grade_v2` Summary |
| :---: | :---: |
| ![Pilot confusion](RoboDINO_Bio/results/eeg_explainability_pilot/confusion_comparison.png) | ![v2 primary metrics](RoboDINO_Bio/results/research_grade_v2/primary_metrics.png) |

### 6.5 Calibration (`ECE`, `Brier`, `NLL`)

Temperature scaling on clean validation logits improved probability calibration across all models in `joint_dreamer_v1` without changing class argmax predictions (`analysis/clean.csv`, `budget = 100`):

| Model | Raw ECE | Calibrated ECE | Raw Brier | Calibrated Brier | Raw NLL | Calibrated NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `eeg_scratch` | 0.2069 | 0.0403 | 0.7682 | 0.6769 | 1.3453 | 1.1139 |
| `eeg_dino` | 0.1703 | 0.0593 | 0.7422 | 0.6779 | 1.2592 | 1.1162 |
| `ecg_scratch` | 0.1349 | 0.0312 | 0.7150 | 0.6694 | 1.1833 | 1.1026 |
| `ecg_dino` | 0.1157 | 0.0263 | 0.6997 | 0.6676 | 1.1545 | 1.0996 |
| `joint_scratch` | 0.1578 | 0.0227 | 0.7430 | 0.6664 | 1.3299 | 1.0987 |
| `joint_dino` | 0.1792 | 0.0368 | 0.7434 | 0.6672 | 1.2967 | 1.1000 |
| `joint_cross_dino` | 0.1408 | 0.0554 | 0.7126 | 0.6722 | 1.2128 | 1.1073 |
| `eeg_lr` | 0.4265 | 0.0410 | 1.0212 | 0.6711 | 2.7758 | 1.1056 |
| `eeg_svm` | 0.2948 | 0.0185 | 0.7981 | 0.6617 | 1.3637 | 1.0923 |
| `eeg_rf` | 0.0472 | 0.0462 | 0.6641 | 0.6610 | 1.0946 | 1.0896 |
| `ecg_lr` | 0.2542 | 0.0401 | 0.8061 | 0.6688 | 1.3857 | 1.1018 |
| `ecg_svm` | 0.3516 | 0.0256 | 0.8622 | 0.6687 | 1.4565 | 1.1015 |
| `ecg_rf` | 0.0828 | 0.0191 | 0.6805 | 0.6661 | 1.1212 | 1.0979 |
| `joint_lr` | 0.4975 | 0.0434 | 1.0623 | 0.6690 | 3.0168 | 1.1024 |
| `joint_svm` | 0.3113 | 0.0583 | 0.8124 | 0.6705 | 1.3776 | 1.1053 |
| `joint_rf` | 0.0457 | 0.0249 | 0.6633 | 0.6615 | 1.0946 | 1.0916 |
| `majority` | 0.0007 | 0.0007 | 0.6573 | 0.6573 | 1.0859 | 1.0859 |

Critically, the uninformative `majority` predictor achieved the lowest Brier score (`0.6573`) and NLL (`1.0859`), demonstrating that calibrated probabilities do not imply useful class separation. Under EEG contamination (`analysis/curves.csv`), `joint_cross_dino` ECE drifted from `0.0554` (clean) to `0.0430` (severity `1.0`), whereas under ECG contamination ECE rose to `0.0666` (`1.0`).

### 6.6 Label-Budget Results (`analysis/label_budgets.csv` & `clean.csv`)

From [`analysis/clean.csv`](RoboDINO_Bio/results/joint_dreamer_v1/analysis/clean.csv), clean macro-F1 across the four nested label budgets (`realized fractions` in parentheses from `label_budgets.csv`) did not show a consistent low-label advantage for pretraining:

| Nominal Budget (Realized Fraction) | `joint_cross_dino` F1 [CI] | `joint_dino` F1 [CI] | `joint_scratch` F1 [CI] | `eeg_dino` F1 [CI] | `eeg_svm` F1 [CI] |
| --- | --- | --- | --- | --- | --- |
| **10%** (`10.68–10.71%`, 25–27 trials) | 35.51 [32.88, 37.81] | 34.16 [32.16, 36.01] | 35.84 [32.86, 38.86] | 33.51 [29.67, 36.82] | 34.44 [31.15, 37.17] |
| **25%** (`25.40–25.64%`, 60–64 trials) | 33.60 [30.82, 36.44] | 34.91 [31.93, 37.66] | 34.41 [30.89, 37.89] | 32.33 [29.67, 34.87] | 34.48 [30.98, 37.81] |
| **50%** (`50.40–50.43%`, 118–127 trials) | 35.06 [31.46, 38.66] | 34.22 [30.52, 37.84] | 33.75 [29.87, 37.43] | 35.10 [31.24, 38.75] | 36.83 [33.29, 39.95] |
| **100%** (`100.00%`, 234–252 trials) | 35.17 [31.02, 38.68] | 36.19 [32.18, 39.82] | 37.02 [32.93, 40.59] | 35.48 [31.57, 39.13] | 40.90 [36.51, 44.77] |

### 6.7 Post-Hoc Exploratory Quality-Gated Fusion & Supplementary Matched References

Two analyses were added **after** observing the primary `joint_dreamer_v1` outcome and must be interpreted as secondary/exploratory:

1. **Exploratory Quality-Gated Ensemble ([`joint_gate.py`](joint_gate.py), [`exploratory_fusion/summary.csv`](RoboDINO_Bio/results/joint_dreamer_v1/exploratory_fusion/summary.csv)) — *Post-hoc, Non-DINO, Exploratory*:** A per-modality 96-tree Random Forest quality detector was trained on training-participant clean vs. corrupted spectral features (using repeat `0` across all 5 synthetic artifact families and nonzero severities) to output quality weights $q_E, q_C$ and combine calibrated expert probabilities via weights $(q_E, q_C, 2q_E q_C)$ with clean-validation temperature scaling. Because the detector sees the **same synthetic artifact families** as the test benchmark, this assumes known corruption distributions.

| Variant (Exploratory) | Clean Acc (%) | Clean Macro-F1 (%) [CI] | CMRS (pp) [95% CI] | Noisy BA Gain vs. Unimodal (pp) [95% CI] | Gain vs. Static Fusion (pp) [CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| `static_dino` | 35.10 | 34.88 [30.36, 38.74] | +0.15 [-2.44, 2.64] | +0.38 [-2.37, 2.96] | 0.00 [0.00, 0.00] |
| `gated_dino` | 34.78 | 34.57 [29.92, 38.50] | +0.73 [-2.10, 3.61] | +0.77 [-2.15, 3.49] | +0.40 [-1.07, 1.74] |
| `static_svm` | 37.92 | 37.32 [31.82, 42.58] | +1.44 [-1.99, 4.87] | +1.58 [0.04, 3.18] | 0.00 [0.00, 0.00] |
| **`gated_svm`** | **38.65** | **38.26 [32.88, 43.30]** | **+2.49 [-2.09, 7.17]** | **+3.91 [1.11, 6.57]** | **+2.33 [-0.44, 5.09]** |

*(CSV source precision: `gated_svm` `noisy_gain = 3.914616`, `95% CI [1.106406, 6.573264]`; narrative docs state `3.92`.)* Even with known synthetic artifact families, `gated_svm` uses no DINO features, and neither its CMRS CI nor its gain over `static_svm` excludes zero.

2. **Supplementary Clean Matched Controls ([`joint_references.py`](joint_references.py), [`matched_references/summary.csv`](RoboDINO_Bio/results/joint_dreamer_v1/matched_references/summary.csv)):** On the identical folds and trial labels, a limited-budget 10-epoch raw-EEG `EEGNet-8,2` adaptation scored `35.59%` accuracy / `30.97%` macro-F1 (`[27.37, 33.97]`), and a fixed-RBF Gaussian Process EEG control scored `40.34%` accuracy / `28.12%` macro-F1 (`[23.62, 32.58]`). Joint cross-modal DINO exceeded these two bounded controls by `+4.20 pp [0.43, 8.28]` and `+7.05 pp [0.87, 12.99]` in macro-F1, respectively; however, both differ in input/compute budget and were still beaten by `eeg_svm` (`40.90%`).

---

## 7. Interpretability and Attribution Checks

Both [`joint_explain.py`](joint_explain.py) (for `joint_dreamer_v1`) and [`robodino_explainability.py`](robodino_explainability.py) (for the raw-patch EEG pilot) were run with strict mechanistic caveats:

- **Joint Cross-Attention & Modality Replacement ([`attention.csv`](RoboDINO_Bio/results/joint_dreamer_v1/analysis/attention.csv)):** After reproducing all `1,242` clean `joint_cross_dino` logits (`atol = 2e-5`), mean cross-attention weights across the 10 6-second windows were virtually flat at **9.96%–10.08%** for both EEG and ECG queries. Replacing all EEG tokens with their normalized training mean lowered fixed predicted-class calibrated probability by **4.89 pp** (mean absolute shift **6.56 pp**), versus **2.23 pp** (mean absolute **4.05 pp**) for ECG. Per-window removals averaged `0.13–0.24 pp` (EEG) and `0.06–0.13 pp` (ECG).
- **Early EEG Pilot Explanations (`EEG_PILOT_RESULTS.md`):** Gauss–Legendre Integrated Gradients (converged `< 0.1%` completeness residual across 6 examples) and channel/band replacement showed that replacing channel `F8` lowered one wrong `mid` prediction's raw probability by `39.22 pp` on the scratch ViT (`explain_true_0`), while faulty DINO attention was near-uniform across tokens while always predicting `high`.

> **Explicit Caveat ([Jain & Wallace, 2019](https://aclanthology.org/N19-1357/)):** Attention weights measure internal token-mixing coefficients, ignoring residual streams, value projections, and classifier heads. Neither flat cross-attention nor single-sample replacement drops establish physiological causality or general electrode importance.

![Joint CMRS and attention/removal map](RoboDINO_Bio/results/joint_dreamer_v1/figures/04_attention_cmrs.png)

---

## 8. Hypotheses for Underperformance

The following explanations are **evidence-informed hypotheses** compatible with the observed data, **not** proven causal findings from exhaustive ablations:

1. **Hypothesis 1 — Severe Data Scarcity for Transformer Self-Supervision:** Each training fold contains only `13–14` subjects and `234–252` film trials. DINO was designed for large image datasets; on ~250 trial sequences, compact transformers may overfit fold idiosyncrasies more easily than a regularized kernel SVM (`eeg_svm` = `40.90%`).
2. **Hypothesis 2 — Bounded SSL Budgets & Compact Model Capacity:** SSL pretraining ran for only `5–25` epochs (`16` epochs in `joint_dreamer_v1`, `12` in `research_grade_v2`) with tiny models (`D=24–32`, `1–2` blocks, `6.3k–21.2k` parameters) and limited prototype capacity (`128` prototypes in `joint_dreamer_v1`, vs. `1024` in `CrossModalDINO` defaults), which may be insufficient for informative clustering.
3. **Hypothesis 3 — Spectral Token Compression & Weak Feature Augmentations:** `joint_dreamer_v1` collapses 6 s of 14-channel EEG and 2-channel ECG into Hann-averaged band powers and 2 autocorrelation scalars, discarding phase, cross-channel spatial topography, and fine temporal dynamics. Moreover, `[0.8, 1.2]` global scaling and `0.05` Gaussian noise in normalized feature space do not mimic the waveform artifacts tested downstream.
4. **Hypothesis 4 — Unsupervised Features Nearly Indistinguishable from Random Features:** In `research_grade_v2`, a linear probe on frozen DINO embeddings (`33.86%` macro-F1) outperformed a linear probe on an untrained random ViT (`32.27%`) by only `1.59 pp` with heavily overlapping CIs (`[30.33, 36.89]` vs. `[28.92, 35.14]`), suggesting SSL extracted little arousal-discriminative structure beyond random projections.
5. **Hypothesis 5 — Harmful Symmetric Distillation & Centering Confound:** Forcing `ecg -> eeg` and `eeg -> ecg` prototype agreement on low-SNR ECG (`ecg_lr` = `30.06%`, `ecg_dino` = `34.03%`) alongside pooled cross-stream centering (`robodino_training.py` L210) may pull stronger EEG representations toward weaker ECG targets instead of preserving complementary signal.

---

## 9. Threats to Validity and Limitations

- **Internal validation only:** No external dataset or independent participant cohort was evaluated (`external_validation: false` in `checks.json`).
- **Prior test exposure (`prior_test_exposure: true`):** Earlier notebook, pilot, and `v2` experiments inspected DREAMER test folds during iterative development, making all subsequent results exploratory rather than naive prospective confirmation.
- **Repeated film stimuli:** The same 18 film clips appear for every participant. Subject-disjoint cross-validation measures generalization to *new people viewing the same films*, not generalization to unseen stimuli (no leave-film-out evaluation was run).
- **Resting-baseline deployment assumption:** `joint_dreamer_v1` subtracts each test trial's paired **clean resting baseline** before inference (`joint_data.py` L70–71), which requires an uncontaminated baseline recording at deployment time.
- **Synthetic post-filter noise:** Benchmark artifacts are synthetic waveforms added *after* `0.5–45 Hz` filtering and scaled globally across all channels of a modality. Real hardware failures (missing electrodes, amplifier saturation, clock desynchronization, pre-filter clipping) and real baseline contamination remain untested.
- **Capacity & dropout mismatch:** Joint neural models (`20,931` params) have ~2.4$\times$–3.3$\times$ more parameters than unimodal EEG (`8,595`) and ECG (`6,339`) models and uniquely receive stochastic `p=0.1` modality dropout during fine-tuning.
- **Coarse ECG proxy:** 6-second circular FFT autocorrelation (`0.38–1.45 s` lag) is only a coarse periodicity proxy and does not represent clinical HRV (SDNN, RMSSD, or LF/HF).

---

## 10. Related Work and Novelty Boundary

| Reference | Context & Key Finding | Relationship & Comparability Boundary |
| --- | --- | --- |
| **DREAMER** ([Katsigiannis & Ramzan, 2018](https://pubmed.ncbi.nlm.nih.gov/28368836/)) | 23 subjects, 18 clips, wireless EEG (14 ch) & ECG (2 ch), valence/arousal/dominance `1–5` | Sole dataset used here |
| **ViT / Transformer** ([Vaswani et al., 2017](https://research.google/pubs/attention-is-all-you-need/); [Dosovitskiy et al., 2021](https://arxiv.org/abs/2010.11929)) | Attention sequence modeling & patch tokenization | Adapted here to 1D EEG patches (`v2`/pilot) and 6 s spectral tokens (`joint_dreamer_v1`); no image patches used |
| **DINO / DINOv2 / DINOv3** ([Caron et al., 2021](https://openaccess.thecvf.com/content/ICCV2021/papers/Caron_Emerging_Properties_in_Self-Supervised_Vision_Transformers_ICCV_2021_paper.pdf); [Oquab et al., 2023](https://arxiv.org/abs/2304.07193); [Simeoni et al., 2025](https://arxiv.org/abs/2508.10104)) | EMA self-distillation, centering, sharpening | Only original DINO mechanics are adapted; no DINOv2/DINOv3 weights or recipes are used |
| **PhysioOmni** ([arXiv:2504.19596](https://arxiv.org/abs/2504.19596)) & **PhysioME** ([arXiv:2510.11110](https://arxiv.org/abs/2510.11110)) | Multimodal physiological pretraining with missing-modality robustness / contrastive + masked objectives | Establishes multimodal biosignal SSL with missing/noisy-modality focus prior to this repo |
| **Foltyn et al. (2024)** ([Frontiers CS](https://www.frontiersin.org/journals/computer-science/articles/10.3389/fcomp.2024.1371181/full)) | Robustness and uncertainty for multimodal task-load models | Prior art for combining corruption robustness and calibration |
| **Brant-X** ([Zhang et al., KDD 2024](https://yangy.org/works/brainnet/KDD24_BrantX.pdf)), **LaBraM** ([Jiang et al., ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/47393e8594c82ce8fd83adc672cf9872-Abstract-Conference.html)), **CBraMod** ([Wang et al., ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/bbbd6d915cb90be21c1254a82d45cedd-Paper-Conference.pdf)) | Unified physiological alignment & large EEG foundation models | Brant-X evaluates binary DREAMER (`3:1:1` splits); not locally retrained under our 3-class protocol |
| **EEGNet** ([Lawhern et al., 2018](https://pubmed.ncbi.nlm.nih.gov/29932424/)) | Compact depthwise/separable EEG CNN (`EEGNet-8,2`) | Bounded 10-epoch raw-EEG PyTorch adaptation included in `matched_references/` (`30.97%` F1) |
| **Piho (2019)** ([PhD thesis, Table 4.12](https://wrap.warwick.ac.uk/id/eprint/151076/1/WRAP_Theses_Piho_2019.pdf)) | `71.95%` 3-class DREAMER arousal accuracy with GP | Section 4.3 uses 500 random `80/20` splits of pooled data, **not** participant-disjoint holdout |
| **BRAD-Net (2026)** ([Frontiers Neurosci.](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2026.1810609/full)) | `72.80%` DREAMER arousal under LOSO | **Binary** task (`rating >= 3` threshold) & different preprocessing; not directly comparable |
| **EmoDLNet (2026)** ([Cognitive Computation](https://link.springer.com/article/10.1007/s12559-026-10585-8)) | `89.4%` headline / `87.5%` mean LOSO arousal accuracy | **Binary** task (`>= 3`), 1 s EEG windows; not comparable to 3-class trial-level evaluation |
| **Methodology Refs** | [Hendrycks & Dietterich, 2019](https://arxiv.org/abs/1903.12261); [Guo et al., 2017](https://proceedings.mlr.press/v70/guo17a.html); [Brier, 1950](https://viterbi-web.usc.edu/~shaddin/teaching/cs699fa17/docs/Brier50.pdf); [Jain & Wallace, 2019](https://aclanthology.org/N19-1357/); [Baltrušaitis et al., 2019](https://pubmed.ncbi.nlm.nih.gov/29994351/) | Common corruptions, temperature scaling, Brier score, attention caveats, multimodal taxonomy |

**Novelty boundary:** Multimodal physiological SSL, paired synthetic corruption benchmarks, and calibration evaluation already exist in prior art. The proposed `CMRS v1` metric is defined specifically for this paired benchmark; **its novelty over existing robustness indices has not been established by a systematic prior-art review.**

---

## 11. Repository Map

```text
robodino/
├── README.md                              # Top-level scientific & engineering guide (this file)
├── requirements-research.txt              # Minimum Python dependencies
├── .gitignore                             # Excludes .venv/, .mat, .pt, .npy, .joblib, exploratory_v2/data/
│
├── # --- Core Research Modules & Active Pipelines ---
├── robodino_training.py                   # ResearchBackbone, CrossModalDINO, ResearchClassifier, repair fixes
├── robodino_benchmark.py                  # Synthetic artifacts, paired corruption, CMRS v1, ECE/Brier/NLL
├── robodino_explainability.py             # Attention rollout, Gauss-Legendre IG, channel/band removal
├── research_evaluation.py                 # Trial aggregation, clustered participant bootstrap
├── research_integrity.py                  # SHA-256 artifact manifests & runtime version checks
├── joint_data.py                          # [joint_dreamer_v1] Filter, spectral tokens, resting subtraction, noise grid
├── joint_train.py                         # [joint_dreamer_v1] TrialEncoder, SSL + supervised training + classical controls
├── joint_predict.py                       # [joint_dreamer_v1] Post-training evaluation over all 181 conditions
├── joint_stats.py                         # [joint_dreamer_v1] Vectorized calibration, confusion, subject bootstrap
├── joint_analyze.py                       # [joint_dreamer_v1] Export clean.csv, classwise.csv, robustness.csv, primary.json
├── joint_validate.py                      # [joint_dreamer_v1] Independent verification against DREAMER.mat & logits
├── joint_figures.py                       # [joint_dreamer_v1] Generates figures/01..04 & RoboDINO_Bio_results.pdf
├── joint_explain.py                       # [joint_dreamer_v1] Cross-attention & modality replacement probes
├── joint_gate.py                          # [exploratory] Post-hoc RF quality-gated ensemble
├── joint_references.py                    # [supplementary] Bounded EEGNet-8,2 and fixed-RBF GP comparisons
├── run_eeg_study.py                       # Canonical EEG caching (eeg_canonical_v3) & single-fold study runner
├── run_research_grade.py                  # Repeated 5-fold x 3-seed EEG training driver (defaults to v3_audited)
├── evaluate_research_grade.py             # Outer-test evaluation & --verify-only provenance check
│
├── # --- Regression & Invariant Test Suites (45 tests total at root) ---
├── test_robodino.py                       # 12 tests: corruptions, CMRS, budgets, EMA, synthetic 16-variant smoke run
├── test_joint.py                          #  7 tests: cross-loss=0 vs 1, grid pairing, vectorized stats, quality gate
├── test_code_audit.py                     # 12 tests: post-study audit regressions (SNR, BOM/paths, labels, fallback)
├── test_research_repair.py                #  5 tests: frozen-teacher fix, double reweighting, trial IDs, bootstrap
├── test_research_evaluation.py            #  4 tests: pre-completion guard, paired deltas, canonical order, split cover
├── test_explainability.py                 #  5 tests: rollout, channel-major grid, IG completeness, occlusion invariance
│
├── # --- Documentation & Historical / Audit Reports ---
├── RESEARCH_PROTOCOL.md                   # Original design & CMRS v1 specification
├── JOINT_RESEARCH_RESULTS.md              # Executive summary of joint_dreamer_v1 negative result
├── RESEARCH_REPAIR_REPORT.md              # Frozen-teacher bug disclosure & research_grade_v2 summary
├── RESEARCH_CODE_AUDIT.md                 # Post-v2 code audit defects & unresolved questions
├── RESULTS_COMPARISON.md                  # Historical Kaggle fold-0 results & context
├── EEG_PILOT_RESULTS.md                   # Faulty compact EEG pilot record (frozen encoder)
├── EEG_SOTA_COMPARISON.md                 # Early pilot SOTA boundaries
├── DINO_EEG_STUDY_GUIDE.md                # Pedagogical transformer/DINO/attribution guide
├── recorded_results.csv                   # Transcribed metrics across Kaggle, pilot, and v2
│
├── # --- Historical / Paper Helpers & Artifacts ---
├── robo-dino-model-67947a.ipynb           # [historical] 2.30 MB Kaggle notebook (28 cells, saved outputs)
├── classwise_evaluation.py                # Standalone fold-0 evaluator for legacy predictions
├── explain_saved_eeg_study.py             # Re-export explanations from saved pilot checkpoints
├── plot_study_diagrams.py                 # Diagram generator for study guide
├── diagnose_dino.py / summarize_research_grade.py  # Diagnostic & summary scripts
├── build_in_depth_paper.py / finalize_research_paper.py / check_final_paper.py / validate_in_depth_paper.py
├── research_validation.json / explainability_validation.json  # Early JSON verification snapshots
├── Inspected image.png / confusion matrix.png / __results___files/  # Legacy visual artifacts
│
├── # --- Manuscript Bundle ---
├── research_paper/final/                  # LaTeX, PDF, DOCX, Markdown, bibliography.bib, 21 tables, 6+18 figures
│
└── RoboDINO_Bio/
    ├── robodino_bio_outputs_fold0.zip     # [historical] 7.31 MB archived fold-0 export
    ├── visualizations/                    # Preprocessing, PSD, spectrogram, saliency plots
    └── results/
        ├── joint_dreamer_v1/              # [FROZEN PRIMARY] sources/, analysis/, figures/, predictions/, exploratory_fusion/, matched_references/
        ├── research_grade_v2/             # [FROZEN EEG-ONLY] frozen_sources/, *.csv, oof_*.npz, *.png/*.pdf
        ├── exploratory_v2/                # [EXPLORATORY BRANCH] Step 2 follow-up diagnostics (exp1-exp5)
        ├── eeg_explainability_pilot/      # [HISTORICAL BUGGY PILOT] Frozen-encoder fold-0 outputs
        ├── classwise_arousal_fold0/       # [HISTORICAL] Fold-0 Kaggle prediction summaries
        └── research_repair/ / splits_subjectwise.json / *.csv / *.npz
```

---

## 12. Reproducibility

### 12.1 Data & Environment Requirements

- **Dataset access:** `DREAMER.mat` is **not** in this repository. Without placing `DREAMER.mat` (SHA-256 `35eed939e6f206a0938b13ba063178e2795ef1739b9cac8e5704a968393f3463`) at the repository root—and regenerating gitignored intermediate caches (`RoboDINO_Bio/results/joint_dreamer_v1/data/*.npy` and `clean.npz`)—the training and raw-data validation scripts (`joint_data.py`, `joint_train.py`, `joint_validate.py`, `run_research_grade.py`) cannot be rerun from raw signals. To obtain `DREAMER.mat`, request access under the original DREAMER dataset license from the dataset authors ([Katsigiannis & Ramzan, 2018](https://pubmed.ncbi.nlm.nih.gov/28368836/)).
- **Compute profile:** `joint_dreamer_v1` and `research_grade_v2` were executed on CPU (Windows, Python `3.13.5`, PyTorch `2.15.0+cpu`, NumPy `2.5.5`, scikit-learn `1.10.0`, SciPy `1.18.1`, pandas `3.1.2`; `joint_dreamer_v1` used 3 worker processes with 1 thread/worker). Exact pinned versions are in [`RoboDINO_Bio/results/joint_dreamer_v1/environment.txt`](RoboDINO_Bio/results/joint_dreamer_v1/environment.txt) and `research_grade_v2/tested_environment.txt`. By contrast, running the full 6-layer raw-patch notebook or multi-budget raw-signal DINO benchmarks is documented as a substantial GPU workload (`RESEARCH_PROTOCOL.md`).

**Environment setup (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-research.txt
```

**Environment setup (bash):**
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-research.txt
```

### 12.2 Running Software Tests & Verification Checks

Run the unit-test suite with Matplotlib's noninteractive `Agg` backend (avoiding a documented Windows Tk shutdown error in `REPRODUCIBILITY.md`):

```powershell
# PowerShell
$env:MPLBACKEND = 'Agg'
.\.venv\Scripts\python.exe -m unittest discover -v
```
```bash
# bash
MPLBACKEND=Agg .venv/bin/python -m unittest discover -v
```
At repository root, `unittest discover` finds **45 tests** across the six `test_*.py` files. *(Synthetic smoke tests in `test_robodino.py` use synthetic signals and temporary directories; they do not establish biosignal performance.)*

**Provenance & integrity checks (without retraining):**
```powershell
# Verify research_grade_v2 frozen provenance (without regenerating predictions)
.\.venv\Scripts\python.exe evaluate_research_grade.py --run-name research_grade_v2 --source-dir RoboDINO_Bio/results/research_grade_v2/frozen_sources --verify-only

# Verify joint_dreamer_v1 integrity & recompute metrics (requires DREAMER.mat and joint_dreamer_v1/data/ at root)
.\.venv\Scripts\python.exe joint_validate.py
```

> **Verification & CRLF Caveat Observed During Inspection:**
> 1. Running `evaluate_research_grade.py ... --verify-only` on a Windows clone with `core.autocrlf=true` failed with `RuntimeError: robodino_training.py changed since protocol freeze.` Inspection confirmed that all four `frozen_sources/*.py` files match their `protocol.json` SHA-256 digests **exactly after normalizing `\r\n` to `\n`**, whereas raw CRLF checkout bytes differ (`RESEARCH_CODE_AUDIT.md` also notes legacy `v2` has no per-run `artifact_integrity.json` manifests). The same LF-vs-CRLF mismatch applies to `joint_dreamer_v1/sources/` checksums under `core.autocrlf=true`.
> 2. Because `DREAMER.mat` and `RoboDINO_Bio/results/joint_dreamer_v1/data/` are absent from this workspace checkout, `joint_validate.py`, `joint_data.py`, and `joint_train.py` were **not** rerun here; all numerical results in this README come from inspecting the committed CSV/JSON artifacts.

---

## 13. Known Issues and Housekeeping

The following codebase and repository issues are documented for transparency and left untouched by this README:

1. **Disclosed historical bugs & audit repairs:**
   - **Frozen-teacher fine-tuning bug (`RESEARCH_REPAIR_REPORT.md`):** The compact EEG pilot's exported teacher had `requires_grad=False`, and the downstream optimizer did not re-enable gradients; `36/36` backbone tensors remained unchanged (`update L2 = 0`). Fixed and regression-tested before `research_grade_v2`.
   - **Audit defects repaired after `v2` (`RESEARCH_CODE_AUDIT.md`):** (a) Legacy notebook `_build_dreamer_pipeline` fallback bypassed canonical filtering while writing canonical cache filenames; (b) legacy notebook seeds relied on Python `hash()` (process-dependent via `PYTHONHASHSEED`; replaced by SHA-256); (c) `run_research_protocol` seeded before constructing a scratch backbone so scratch vs. pretrained heads received different random initializations; (d) `labels_to_cm` previously cast fractional floats to `int` before validation; (e) `corrupt_pair` could round integer-typed inputs and miss duplicate CMRS keys; `energy_snr_db` returned `+inf` for silent signals with nonzero noise; (f) attribution sanity probe restored only CPU RNG state on CUDA and lacked an IG doubling cap; (g) legacy `v2` lacked per-run `artifact_integrity.json` manifests and retained default single-fold/single-seed nested metadata fields.
   - **Centering confound (`joint_dreamer_v1`):** `CrossModalDINO` changes teacher centering scope when `cross_modal_weight > 0` (`robodino_training.py` L210).
2. **`.gitignore` UTF-8 BOM on `main`:** On the original `main` branch (`f35d404`), `.gitignore` starts with a UTF-8 BOM (`0xEF 0xBB 0xBF`), which can prevent its first rule (`.venv/`) from matching. *(On the `exploratory-v2` branch, `.gitignore` was saved without a BOM.)*
3. **Large committed artifacts:** The repository tracks **610** `.joblib` model files on `main` (`565` in `joint_dreamer_v1` + `45` in `research_grade_v2`; `880` exist on disk when including gitignored `exploratory_v2/` caches), **325** `.npz` prediction/feature arrays, `RoboDINO_Bio/robdino_bio_outputs_fold0.zip` (`7.31 MB`), and `robo-dino-model-67947a.ipynb` (`2.30 MB` with retained outputs).
4. **Stray root artifacts:** `confusion matrix.png`, `Inspected image.png`, and `__results___files/` remain in the workspace root from earlier notebook exports.
5. **No prior top-level `README.md`:** Documentation was spread across nine top-level Markdown reports and per-study READMEs before this file.
6. **Differing test counts across docs:** Reports list **22 + 4 = 26** (`RESEARCH_REPAIR_REPORT.md`), **38** (`RESEARCH_CODE_AUDIT.md`), and **45** (`JOINT_RESEARCH_RESULTS.md`) tests because suites (`test_code_audit.py`, `test_joint.py`) were added after earlier reports were written. Current root `unittest discover` counts **45** tests.

---

## 14. Future Work

Tied directly to unresolved items in [`RESEARCH_CODE_AUDIT.md`](RESEARCH_CODE_AUDIT.md) and [`MANUSCRIPT.md`](RoboDINO_Bio/results/joint_dreamer_v1/MANUSCRIPT.md):

1. **Decouple loss from centering & capacity:** Run a crossed ablation holding centering policy (joint-only vs. pooled) fixed, matching parameter counts across unimodal and joint models, and matching modality-dropout/augmentation policies.
2. **Audit alignment directly:** Measure cross-modal alignment via trial-matched EEG–ECG retrieval and temporally shuffled sensor-pair controls before downstream fine-tuning.
3. **Compare representations fairly:** Evaluate raw-signal patch encoders, differential entropy / asymmetry features, and pretrained EEG models (e.g., LaBraM/CBraMod/EEGNet) under matched tuning budgets and capacity. *(Initial exploratory ablations along these lines are recorded separately in `exploratory-v2`.)*
4. **Test realistic corruptions & missingness:** Evaluate raw pre-filter noise injection, corruptions applied to resting baselines, unseen artifact families (train quality gate on leave-one-artifact-out splits), and missing-sensor deployment without resting references.
5. **Strengthen generalization & controls:** Run label-permutation sanity checks, leave-film-out cross-validation, and external validation on an independent multimodal EEG–ECG dataset before evaluating any post-hoc quality-gating model.

---

## 15. Citation and License

**License:** No open-source license file is specified in this repository (`UNSPECIFIED`). `DREAMER.mat` remains governed by its original dataset distribution terms.

**BibTeX (`[author names to be added]` marks missing author metadata in the repository / external citation records):**

```bibtex
@misc{robodino_bio_repo,
  author = {[author names to be added]},
  title  = {{RoboDINO-Bio: Cross-Modal Self-Distillation for Joint EEG--ECG Arousal Recognition and Robustness Benchmarking}},
  year   = {2026},
  note   = {Completed internal DREAMER study (negative primary result). Repository code and frozen artifacts.}
}

@article{katsigiannis2018dreamer,
  author  = {Katsigiannis, S. and Ramzan, N.},
  title   = {{DREAMER: A Database for Emotion Recognition Through EEG and ECG Signals From Wireless Low-cost Off-the-Shelf Devices}},
  journal = {IEEE Journal of Biomedical and Health Informatics},
  year    = {2018},
  volume  = {22},
  number  = {1},
  pages   = {98--107},
  doi     = {10.1109/JBHI.2017.2688239},
  url     = {https://pubmed.ncbi.nlm.nih.gov/28368836/}
}

@inproceedings{caron2021dino,
  author    = {Caron, M. and others},
  title     = {{Emerging Properties in Self-Supervised Vision Transformers}},
  booktitle = {ICCV},
  year      = {2021},
  url       = {https://openaccess.thecvf.com/content/ICCV2021/papers/Caron_Emerging_Properties_in_Self-Supervised_Vision_Transformers_ICCV_2021_paper.pdf}
}

@article{lawhern2018eegnet,
  author  = {Lawhern, V. J. and others},
  title   = {{EEGNet: A compact convolutional neural network for EEG-based brain-computer interfaces}},
  journal = {Journal of Neural Engineering},
  year    = {2018},
  url     = {https://pubmed.ncbi.nlm.nih.gov/29932424/}
}

@inproceedings{jain2019attention,
  author    = {Jain, S. and Wallace, B. C.},
  title     = {{Attention is not Explanation}},
  booktitle = {NAACL},
  year      = {2019},
  url       = {https://aclanthology.org/N19-1357/}
}

@inproceedings{hendrycks2019corruptions,
  author    = {Hendrycks, D. and Dietterich, T.},
  title     = {{Benchmarking Neural Network Robustness to Common Corruptions and Perturbations}},
  booktitle = {ICLR},
  year      = {2019},
  url       = {https://arxiv.org/abs/1903.12261}
}

@inproceedings{guo2017calibration,
  author    = {Guo, C. and Pleiss, G. and Sun, Y. and Weinberger, K. Q.},
  title     = {{On Calibration of Modern Neural Networks}},
  booktitle = {ICML},
  year      = {2017},
  url       = {https://proceedings.mlr.press/v70/guo17a.html}
}

@phdthesis{piho2019signal,
  author = {Piho, L.},
  title  = {{Signal processing and machine learning methods with applications in EEG-based emotion recognition}},
  school = {University of Warwick},
  year   = {2019},
  note   = {Section 4.3 and Table 4.12},
  url    = {https://wrap.warwick.ac.uk/id/eprint/151076/1/WRAP_Theses_Piho_2019.pdf}
}

@article{emodlnet2026,
  author  = {[author names to be added]},
  title   = {{EmoDLNet: End-to-End Multi-Scale Spatio-Temporal Deep Learning for EEG-Based Emotion Recognition in Affective Human-Computer Interaction}},
  journal = {Cognitive Computation},
  year    = {2026},
  doi     = {10.1007/s12559-026-10585-8},
  url     = {https://link.springer.com/article/10.1007/s12559-026-10585-8}
}
```
