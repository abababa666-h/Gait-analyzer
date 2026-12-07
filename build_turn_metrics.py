"""Build trial-level turn features from Clinical Gait Signals dataset files.

Usage:
  python build_turn_metrics.py PATH_TO_DATA_ROOT turn_metrics.csv

PATH_TO_DATA_ROOT must be the folder containing healthy/, neuro/, and ortho/.
Turn intervals come from each trial's metadata ``uturnBoundaries``; this script
does not claim to detect turns independently from sensor data.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__.strip())
        return 2

    data_root = Path(sys.argv[1])
    output_path = Path(sys.argv[2])
    if not data_root.exists():
        raise FileNotFoundError(f"Dataset data root not found: {data_root}")

    results: list[dict[str, object]] = []
    skipped: list[str] = []
    for meta_path in sorted(data_root.rglob("*_meta.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            bounds = meta.get("uturnBoundaries")
            freq = float(meta.get("freq", 0))
            trial_id = meta_path.name.removesuffix("_meta.json")
            if not bounds or len(bounds) != 2 or freq <= 0:
                skipped.append(f"{trial_id}: missing/invalid turn bounds or sampling frequency")
                continue

            start_idx, end_idx = map(int, bounds)
            raw_path = meta_path.with_name(f"{trial_id}_raw_data_LB.txt")
            if not raw_path.exists():
                skipped.append(f"{trial_id}: missing lower-back raw sensor file")
                continue

            raw = pd.read_csv(raw_path, sep="\t")
            start_idx = max(0, start_idx)
            end_idx = min(len(raw), end_idx)
            if end_idx <= start_idx:
                skipped.append(f"{trial_id}: turn interval outside signal")
                continue
            segment = raw.iloc[start_idx:end_idx]
            row: dict[str, object] = {
                "subject_id": str(meta.get("subject", "")),
                "trial_id": trial_id,
                "protocol": str(meta.get("protocol", "")),
                "turn_start_s": start_idx / freq,
                "turn_end_s": end_idx / freq,
                "turn_duration_s": (end_idx - start_idx) / freq,
                "turn_interval_source": "dataset_metadata_uturnBoundaries",
                "waist_sensor": "LB (lower back / L5)",
                "gyro_unit": "rad/s (as stored in dataset)",
            }
            for axis in "XYZ":
                col = f"Gyr_{axis}"
                values = pd.to_numeric(segment[col], errors="coerce").dropna().to_numpy()
                if values.size:
                    row[f"LB_Gyr_{axis}_turn_rms_rad_s"] = float(np.sqrt(np.mean(values**2)))
                    row[f"LB_Gyr_{axis}_mean_abs_rad_s"] = float(np.mean(np.abs(values)))
                    row[f"LB_Gyr_{axis}_max_abs_rad_s"] = float(np.max(np.abs(values)))
                else:
                    row[f"LB_Gyr_{axis}_turn_rms_rad_s"] = np.nan
                    row[f"LB_Gyr_{axis}_mean_abs_rad_s"] = np.nan
                    row[f"LB_Gyr_{axis}_max_abs_rad_s"] = np.nan
            results.append(row)
        except Exception as exc:  # preserve other trials if an individual file is malformed
            skipped.append(f"{meta_path.name}: {type(exc).__name__}: {exc}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(results)} turn-feature rows to {output_path}")
    print(f"Skipped {len(skipped)} trials")
    if skipped:
        print("First skipped entries:")
        for item in skipped[:10]:
            print(f"- {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
