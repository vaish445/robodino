"""Prepare exploratory_v2 data caches from DREAMER.mat without touching joint_dreamer_v1."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np
from scipy.io import loadmat

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from joint_data import BANDS, MODS, NWIN, RATES, SECONDS, features, filtered
from research_integrity import sha256_file, write_integrity_manifest

DEFAULT_DREAMER = Path(r"D:\Major Project BE\dreamer\DREAMER.mat")
EXPECTED_SHA256 = "35eed939e6f206a0938b13ba063178e2795ef1739b9cac8e5704a968393f3463"
EXP_DATA_DIR = REPO_ROOT / "RoboDINO_Bio" / "results" / "exploratory_v2" / "data"


def prepare(dreamer_path: Path = DEFAULT_DREAMER, out_dir: Path = EXP_DATA_DIR, save_raw: bool = True) -> None:
    """Extract clean baseline-subtracted spectral features and optional filtered raw windows."""
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_path = out_dir / "clean.npz"
    raw_path = out_dir / "raw_filtered.npz"
    if clean_path.exists() and (not save_raw or raw_path.exists()):
        print(f"Caches already present in {out_dir}")
        return

    if not dreamer_path.is_file():
        raise FileNotFoundError(f"DREAMER.mat not found at {dreamer_path}")
    digest = sha256_file(dreamer_path)
    if digest != EXPECTED_SHA256:
        raise ValueError(f"DREAMER.mat SHA-256 mismatch: got {digest}, expected {EXPECTED_SHA256}")

    d = loadmat(str(dreamer_path), squeeze_me=True, struct_as_record=False)["DREAMER"]
    assert (d.EEG_SamplingRate, d.ECG_SamplingRate) == RATES

    stim_raw = [[], []]
    base_raw = [[], []]
    keys = []
    scores = []
    for s, p in enumerate(d.Data):
        for t, r in enumerate(p.ScoreArousal):
            assert r in (1, 2, 3, 4, 5)
            keys.append((s, t))
            scores.append(int(r))
            for part, target in (("stimuli", stim_raw), ("baseline", base_raw)):
                a, b = [getattr(getattr(p, m.upper()), part)[t] for m in MODS]
                assert len(a) * 2 == len(b) and len(a) >= 128 * 60 and a.shape[1] == 14 and b.shape[1] == 2
                for i, x in enumerate((a, b)):
                    target[i].append(filtered(x, i))
    del d
    assert len(keys) == 414 and len(set(keys)) == 414

    y = np.sign(np.array(scores, dtype=int) - 3) + 1
    clean = {}
    raw_stim = {}
    raw_base = {}
    for m, name in enumerate(MODS):
        xs_m = np.stack(stim_raw[m])
        bs_m = np.stack(base_raw[m])
        base_feat = features(bs_m, m).mean(axis=1, keepdims=True)
        clean[name] = features(xs_m, m) - base_feat
        assert np.isfinite(clean[name]).all()
        if save_raw:
            raw_stim[f"{name}_stim"] = xs_m
            raw_base[f"{name}_base"] = bs_m

    np.savez(clean_path, keys=np.array(keys, dtype=int), y=y, scores=np.array(scores, dtype=int), **clean)
    if save_raw:
        np.savez(raw_path, keys=np.array(keys, dtype=int), y=y, scores=np.array(scores, dtype=int), **raw_stim, **raw_base)

    (out_dir / "identity.json").write_text(
        json.dumps(
            dict(
                dataset_sha256=digest,
                signals=MODS,
                rates=RATES,
                bands=BANDS,
                windows=NWIN,
                window_seconds=SECONDS,
                n_trials=len(keys),
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    write_integrity_manifest(out_dir, [p for p in out_dir.iterdir() if p.is_file()])
    print("Prepared exploratory_v2 caches:", np.bincount(y), "at", out_dir, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dreamer-path", type=Path, default=DEFAULT_DREAMER)
    parser.add_argument("--out-dir", type=Path, default=EXP_DATA_DIR)
    parser.add_argument("--no-raw", action="store_true")
    args = parser.parse_args()
    prepare(args.dreamer_path, args.out_dir, save_raw=not args.no_raw)
