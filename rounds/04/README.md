# Physical-Causal Interpretability, fourth evaluation

The Korean report is `Physical_Causal_Fourth_Experiments_KO.md`. The previous cumulative archive is embedded unchanged at `history/Physical_Causal_All_Results_and_Analysis_v3.zip`. Its SHA-256 is `03bc4be3814e91d7106bd6b3726a9ffcc599c77b108a19f7f62a5d037be8fa8a`. `SHA256SUMS` records every payload file in this release.

## Reproduce the analysis

Extract the package to a writable directory. The tested environment was Linux x86-64 with Python 3.12, CPU PyTorch 2.10.0 and a C++17 compiler available as `g++`. Download dependencies once. Then the first two commands below for verification and refitting work offline. The raw-source reconstruction requires network access and several GB of disk. Select an output directory that does not exist. The acquisition, timing and label procedures were actually run for this release.

```bash
python -m pip install -r requirements.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0
python reproduce.py verify
python reproduce.py refit --output ../pci4_independent_refit
python reproduce.py raw --output ../pci4_independent_raw
```

Verification checks all file hashes and expands only the required prior dependencies into a local cache. It replays the UK and ACN frozen models, recalculates grouped errors, review yields, sign decisions and joint intervals, re-solves representative intervention roots, checks sensor routing and the no-information witness, reproduces held-out representation predictions and every label-budget cell, and checks the response times and current errors of all 2,520 KIT events against second-level data. Training time measurements and the number of checkpoints fitting an online budget are specific to the host. Fixed-update outputs and selected IDs support deterministic comparisons. The archive includes actual timing outcomes.

## Evidence files

| Evaluation | Data and tables |
| --- | --- |
| Preregistered comparisons and supplements | `protocol.json`, `protocol.sha256`, `protocol_clock_note.txt`, `public_observation_note.txt`, `kit_validation_note.txt`, `range_note.txt`. The clock change followed an input-only audit before model fitting. The wider-range factorial and setpoint-only KIT check are secondary analyses. |
| UK primary field data | `data/uk_*.npz`, `results/uk_rows_*.csv.gz`, `uk_metrics_*.csv`, `uk_registration_*.json`, `uk_contrasts_*.json`, `uk_paired_four_clocks.json`, `triage_*.csv` |
| US primary and sensitivity data | `data/us_sources.json`, `us_counts.json`, all six US NPZ files, `results/us_ingestion.json`, `us_metrics.csv`, `us_contrasts.json`, `us_contribution.csv`, `us_rows_*.csv.gz` |
| Measured public signals | `results/uk_allocation_events.csv.gz`, `uk_allocation_summary.json`, `data/kit_seconds.csv.gz`, `kit_recordings.csv`, `kit_source.json`, `results/kit_summary.json`, `kit_recording_counts.csv`, `kit_step_events.csv.gz`, `kit_prior_current.csv.gz`, `kit_additional_baselines.json` |
| Simulation and inverse estimation | `results/physics_{development,test}_*.npz`, `physics_metrics4.csv`, `physics_routing.npz`, `physics_calibration4.json`, `physics_contrasts.json`, `timing_summary.json`, `timing_repeated.csv`, `timed_predictions.npz`, `range_factorial.csv`, `range_{development,test}_*.npz` |
| Additional measurements and controls | `results/query_metrics4.csv`, `query_actions4.csv`, `physics_controls.json`, `witness_repeat.csv`, `uncertainty_sensitivity.json` |
| Representation readouts | `results/rep_summary.csv`, `rep_contrasts.json`, `rep_pred_*.npz`, `rep_inputs_*.npz`, `rep_readouts.joblib` |
| Label acquisition and compute | `results/label_learning_curve.csv`, `label_comparisons.json`, `label_truth.npz`, individual tables, source IDs and predictions indexed by seed and pool, `uncertainty_sensitivity.json` |
| Numerical checks | `results/verification.json`, `src/verify4.py`, `reproduce.py` |

UK/US MAE is the mean over sessions of their mean absolute error. Prediction windows share the same current unit, amperes. KIT errors are means within each step, then means within vehicle model or recording and a final unweighted mean over these groups. KIT time uses the first of two consecutive one-second aggregates satisfying the criterion. Follow-up stops at the next change or observation gap. Letter-number conditions in the simulator denote base (T1), new combinations (T2), extrapolation (T3) and sensor degradation (T4). Two single-cause effects share one physical root. All statistical intervals in this release are descriptive, conditional on the sources and splits listed in the report.

## Public sources and attribution

The National Grid Electricity Distribution Electric Nation CrowdCharge raw tables and data dictionary describe the measured current, device-interpreted current limit, and back-office allocation. The fourth evaluation deduplicated, sampled and aggregated these public records. [Electric Nation source](https://commercial.nationalgrid.co.uk/electric-nation-data)

The private-site and campus measurements are from ACN-Data by Zachary J. Lee, Tongxin Li and Steven H. Low, reproduced from the public static Git snapshot. The release includes derived sessions and hashed identifiers. [Original dataset](https://ev.caltech.edu/dataset) · [Pinned static snapshot](https://github.com/tongxin-li/ACN-Data-Static/tree/abb7cf15cc7108913e965d4375cc7270d532b65f)

Sebastian Beichter and coauthors at Karlsruhe Institute of Technology published the instrumented vehicle records under CC BY 4.0. This release aggregates the low-frequency measurements to single seconds, computes step-event windows and prefixes, and distributes those derived tables. The original authors and source checksums are in `data/kit_source.json`. [Dataset version 1.0.0](https://doi.org/10.5281/zenodo.17866847) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Source addresses and content digests for the optional raw reconstruction are pinned in `src/fetch_public.py`. The large upstream archives are available at those sources. The derived data needed for verification and refitting are included in this archive.
