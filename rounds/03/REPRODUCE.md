# Physical-Causal Interpretability, third evaluation

This package contains the new EV field measurements after deterministic preprocessing, the frozen models, all main per-window and per-root results, and the previous reproducibility package used as a dependency. The Korean report is at the top level of the ZIP.

## Runtime

The evaluation used Linux, Python 3.12, CPU PyTorch 2.10.0, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, SciPy 1.17.0 and one computation thread per model. The physics kernel requires a C++17 compiler accessible as g++. Use a writable extracted folder. A full refit can use several CPU processes for the independent physics panels and one process at a time for the label experiments.

```bash
python -m pip install -r requirements.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0
python reproduce.py verify
```

The verifier checks the SHA-256 manifest, expands the pinned dependency, reconstructs field predictions from deployment-time features and saved models, checks chronological and site separation, and recomputes metrics from recorded simulation and label predictions. It also checks an equal-observation opposite-effect example, hidden query data, the prior numerical solver, feature ablations and the repeated downstream model fits. All verification after installing dependencies is offline.

## Refit using the provided measurements

```bash
python reproduce.py refit --output independently_refit
```

The output goes into a separate directory. The selection and simulation seeds are fixed. Elapsed process CPU time and the number of 25-update checkpoints available at a time budget can change by machine and load. Both the original cost measurement and a fully warmed second pass are included. Fixed-update predictions, exact measured selection IDs and source-disjoint splits are the deterministic checks. The warm replay uses the same independent pools and evaluation instances as the primary analysis.

## Optional reconstruction from the original field releases

Raw acquisition requires network access. The derived matrices are sufficient for all release verification and modeling. For the US raw reconstruction, the entry point downloads the prior and current verified static Git blobs, reconstructs a new set of matrices and compares all arrays to the archived ones.

```bash
python reproduce.py raw-us
python reproduce.py raw-uk --uk-source /absolute/path/to/crowd-charge-meter-values.zip
```

The UK adapter verifies the input SHA-256 and checks elementwise equivalence of the resulting arrays. Different compressed byte streams can represent the same array. The recorded US pilot signal is timestamped in the public source. The public static release does not contain an independent command issue, receive and actuator-application event log. The generated three-clock positives are in a different result file.

## Evaluation artifacts

| Location | Contents |
| --- | --- |
| protocol.json, protocol.sha256 | Registered third-round hypotheses, populations and methods |
| query_design_note.txt, us_calendar_note.txt | Clarified observation timing and the time-supported secondary Caltech comparison |
| data | Four model-ready field matrices and source candidate identifiers |
| results/uk_split.json, results/us_splits.json | Training, development and final partitions, clock selection and mixture choice |
| results/field_rows_*.csv.gz | Per-window truth, site/device/session grouping, regime and all field predictions. Convert decimal float32 values back to their producer dtype for comparisons at exactly 2 A. |
| results/us_metrics.csv, results/uk_metrics.csv | Equal-session errors, bias, tails, positive/negative contributions, and error contributions for five disjoint regimes |
| results/us_contrasts.csv, results/uk_contrasts.csv | Paired uncertainty by session, calendar week and device |
| results/uk_drop_diagnostics.csv, results/us_timing_diagnostics.csv | Held-out drop recognition, timing sensitivity, chosen and effective clipping rates |
| results/physics_*.npz | Root-level truth, model intervals, action choices and pre-query scores. Each ordinary root has two target effects. |
| results/physics_metrics.csv, results/physics_contrasts.csv, results/physical_calibration.json | Point MAE, simultaneous coverage, interval width, sign reporting and error, and uncertainty |
| results/query_actions.csv, results/query_risk_curve.csv | Behavior of four equal-cost actions and the descriptive risk/coverage curve on the test set |
| results/readout_*.npz, results/readout_*csv | Paired readouts on independent fit and test roots, physical/neural-feature ablations and runtime |
| results/label_meta_*.npz, results/label_pool_*.npz, results/label_test.npz | Proxy outcome batches, held-out selection IDs, fixed/time-budget predictions and evaluation labels |
| results/label_means.csv, results/label_contrasts.csv, results/label_by_order.csv | Six-pool comparisons by label selection method, cost regime and training order |
| results/label_time_*.csv, results/label_warm_cost*.csv | Initial and warmed CPU measurements and replay errors |
| results/label_exact_exposure* | Sensitivity to factual parameter-vector, battery capacity and entire pilot-schedule collisions with original or prospective candidates |
| results/simulated_command_timing.csv | Held-out positive controls with known issued, received and applied timestamps |
| results/verification.json | Independent arithmetic, split, saved-model and kernel checks |
| dependencies/Physical_Causal_Followup_Reproduction.zip | Frozen prior model weights, generators, reference code and v2 results |
| previous_results.json | Prior cumulative snapshot identifier and SHA-256, frozen v2 package SHA-256 and source provenance |

The analytic report links to the original sources and the historical cumulative release. Files named checkpoint in the working directory are for process recovery and are omitted from the distribution. Model predictions, statistics, timing values, acquisition identities and frozen model files are included.
