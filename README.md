# Website update package

This package updates the supplied Streamlit source copies. It does not change the public website directly. Ask the site maintainer to merge these files into the actual project and redeploy.

## What changed

- The left/right page pairs per-trial left and right stride-time values, calculates a symmetry index (`100 * abs(left - right) / mean(left, right)`), and shows the paired values and distribution.
- The turn page reads `turn_metrics.csv`, created from the dataset's `uturnBoundaries` metadata and lower-back (`LB`, L5) raw gyroscope signal. It displays reference turn duration and three-axis gyroscope RMS features.
- The interface explicitly says these are dataset-provided turn intervals, not turns independently detected by the website.
- The sensor-combination page is labeled as next-stage work and does not show unsupported performance claims.

## Files

- `app.py` and `analyzer.py`: updated website code.
- `turn_metrics.csv`: ready-to-use 1,356-trial turn feature table.
- `build_turn_metrics.py`: reproducible builder. Usage: `python build_turn_metrics.py PATH_TO_DATA_ROOT turn_metrics.csv`, where `PATH_TO_DATA_ROOT` contains `healthy`, `neuro`, and `ortho`.

For the website's local-default mode, place `turn_metrics.csv` beside `app.py`. In external-upload mode, upload it using the new turn-feature uploader. The website maintainer should keep the existing project files and merge the relevant changes rather than blindly replacing unrelated deployment configuration.

## Interpretation limits

- Side-specific stride times and gait events are based on the supplied Gaitmap-derived outputs. The event table identifies its source as `gaitmap_reference_hs_seeded`; describe these as reference-assisted/descriptive results, not independent ground-truth validation.
- The metadata turn boundaries provide the interval. The LB gyroscope values summarize the signal within it; axis names are preserved as recorded, with no assumption that a particular axis is anatomical yaw.
- The sensor-combination comparison has not been performed at this project stage. It requires a consistent subject-level split and a defined evaluation target before reporting gains.

The public site, its deployment settings, and any files not included in the source copies were not modified.
