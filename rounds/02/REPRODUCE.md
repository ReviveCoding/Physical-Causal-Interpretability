# Physical-Causal Interpretability follow-up v2

The report is in Korean. The supplied measurements and row-level predictions support offline verification. The main evaluation was run on CPU with Python 3.12, PyTorch 2.10.0+cpu, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0 and scikit-learn 1.8.0. The UK data adapter used pandas 2.3.2 on Windows. The experiment consumed one computation thread per model process.

## Verify

From the extracted package root use the following commands in a Python 3.12 environment.

```bash
sha256sum -c SHA256SUMS
python -m pip install -r requirements.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0
python reproduce.py verify
```

## Refit

```bash
python reproduce.py refit --out independent_results
```

This uses the bundled derived field windows, v1 pretrained model bundles and the v2 deterministic generators to refit the downstream models in a separate results directory. Timer-dependent checkpoint choices can change with hardware and system load. The frozen, fixed-update results and the timing receipts from this experiment are both preserved. The primary and the two supplemental designs are in the root directory. They are local freezes, without an externally timestamped registration.

## Field data reconstruction

The derived US matrices and UK matrix are included. For US raw reconstruction, run `python src/fetch_acn.py` and then `python src/field_records.py` from the package root. US inclusion is determined from the v1 anti-overlap inventory, the predeclared per-site date cutoffs and hashed candidate caps. Identifiers are hashes, and charging windows within a session are one cluster.

For UK raw reconstruction, use `python src/fetch_uk.py` on a network with access to the publisher's public ZIP. Then run `python src/uk_windows.py data/crowd.zip data/crowdcharge_derived.npz`. The US-fitted external model and its SHA-256 are in results. The UK raw archive is 188,915,502 bytes and the publisher's CSV is headerless. The raw SHA-256 and derived SHA-256 are recorded in `results/uk_ingestion.json`. Average the available minute meter observations in each five-minute interval with at least four of five distinct valid minute bins, using only readings known at cutoff on the feature side. The UK field catalog documents MaxAmpsUsed and AmpsAllocated.

## Files with measured outcomes

- `results/field_metrics.csv`, `field_external_metrics.csv`, `field_paired.csv`, `field_external_paired.csv` and `field_extra.csv` hold the site and regime summaries. Window-level gzip tables carry predictions, outcomes and group identifiers.
- `results/mechanism_metrics.csv`, `mechanism_comparisons.csv`, `mechanism_directions.csv`, `mechanism_transition_slices.csv` and `mechanism_witness.json` describe simulation point and interval results, directional tests and the ambiguity witness. Mechanism NPZ arrays end with point estimate, lower endpoint and upper endpoint. Calibration expands the endpoints by the outcome-independent score in `mechanism_calibration.json`.
- `results/hybrid_metrics.csv` and `hybrid_*.npz` compare physically reconstructed interventions and neural readouts.
- `results/acq_metrics.csv`, `acq_contrasts.csv`, `acq_costs.csv`, `acq_surrogate_diagnostics.csv` and the pool NPZ/JSON files contain predictions, selected roots, all training traces and matched-budget checkpoints. The post-hoc distinct-physical-trajectory check is in `acq_collision_sensitivity.csv`; the control for physically reconstructed patches is in `hybrid_contrasts.csv`. An unavailable checkpoint uses the frozen base predictor for the fallback table and is recorded as zero updates.
- `results/verification.json` and `SHA256SUMS` record execution checks and file integrity. The verification entry point also refits the JPL whole-site holdout and two representative 200-step acquisition arms. All bootstrap intervals are descriptive. The independent sampling unit and fixed-seed scope vary across the three questions.
