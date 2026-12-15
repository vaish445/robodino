"""Build unified old-vs-new comparison table across joint_dreamer_v1 and exploratory_v2 (Exp 1-5)."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[4]
V1_DIR = REPO_ROOT / "RoboDINO_Bio" / "results" / "joint_dreamer_v1" / "analysis"
V2_ROOT = REPO_ROOT / "RoboDINO_Bio" / "results" / "exploratory_v2"


def load_v1_table() -> pd.DataFrame:
    clean = pd.read_csv(V1_DIR / "clean.csv").query("budget == 100").copy()
    cw = pd.read_csv(V1_DIR / "classwise.csv").query("budget == 100")
    recalls = cw.pivot(index="model", columns="label", values="recall").rename(
        columns={"low": "low_recall", "mid": "mid_recall", "high": "high_recall"}
    )
    merged = clean.merge(recalls, on="model", how="left")
    merged.insert(0, "study", "joint_dreamer_v1")
    merged["status"] = "baseline_v1"
    return merged


def main():
    frames = [load_v1_table()]
    for exp_name in ("exp1", "exp2", "exp3", "exp4", "exp5"):
        path = V2_ROOT / exp_name / "analysis" / "clean.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df.insert(0, "study", f"exploratory_v2/{exp_name}")
        frames.append(df)

    cols = [
        "study", "status", "model",
        "accuracy", "accuracy_lo", "accuracy_hi", "accuracy_seed_sd",
        "macro_f1", "macro_f1_lo", "macro_f1_hi", "macro_f1_seed_sd",
        "balanced_accuracy", "balanced_accuracy_lo", "balanced_accuracy_hi", "balanced_accuracy_seed_sd",
        "specificity", "specificity_lo", "specificity_hi", "specificity_seed_sd",
        "low_recall", "mid_recall", "high_recall",
        "ece", "brier", "nll", "collapsed_runs",
    ]
    out = pd.concat(frames, ignore_index=True)
    keep = [c for c in cols if c in out.columns]
    out = out[keep]
    out.to_csv(V2_ROOT / "COMPARISON_OLD_VS_NEW.csv", index=False)
    print(f"Saved {len(out)} rows to {V2_ROOT / 'COMPARISON_OLD_VS_NEW.csv'}")


if __name__ == "__main__":
    main()
