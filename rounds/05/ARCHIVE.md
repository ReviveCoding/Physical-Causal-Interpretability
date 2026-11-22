# Physical-Causal Interpretability, round 5

Read the Korean results PDF for the interpretation, limits on claims, and the sampling correction. The machine-readable decision ledger and per-root predictions are under `confirmed/results`. SI current units are amperes. All simulation and field scoring is offline.

## Evidence

| Folder or file | Contents |
| --- | --- |
| `confirmed/config` | Unmodified preregistration. SHA-256 e5d0f6097d5dc408fc46dac8ad3fc361ef77918c20de24736d40154abae6c1ca. |
| `confirmed/data` | Final input quartets, common sensor draws and masks, train/calibration/evaluation splits, exact root IDs, reusable historical exclusion indices, released physical grid, and public US holdout windows. |
| `confirmed/models` | All fixed-update weights, available timing-limited weights, sensor regressions and archived-architecture refits. The three seeds are separate models. |
| `confirmed/results/decisions.json` | Paired estimates, confidence limits, seed-level values, and all five gate decisions. `metrics_scoped.csv` gives the reportable endpoints. The paired-observation diagnostic has no factual forecast of its own. Its placeholder in the raw comparison file repeats the physical inverse forecast. |
| `confirmed/results/predictions` | Full root-level factual and causal predictions. For each prefix, the matching target archive stores the ordered root IDs, true quartet endpoints and axis names. Each method file uses precisely that row order. Controls, alternative physics and time-budget rows are separate. |
| `confirmed/results/field_predictions_*.npz` | Real session, device, timestamp, outcome and model scores for each site or benchmark. The actual pilot channel in the public operational data is the last observed pilot. |
| `confirmed/results/*witness*`, `anchors.json`, `anchor_metrics.csv` | Information-bound checks and 2,048 matched noise repetitions for each pair of physical states. The noise repetitions do not represent different vehicle types. |
| `confirmed/results/verification.json`, `single_world_sensitivity.json` | Data separation checks, reaggregation of the factual/field figures and stricter single-world overlap sensitivity. |
| `first_execution` | Preserved first execution, model weights, raw scores, data and provenance audit. The wider check, performed after that score release, found 55 previously simulated full quartets in its 13,824-root test. These files are historical evidence. |
| `history` | Original, unmodified simulations, reports, source code and evidence through round 4. SHA-256 of the historical archive is 60a52364b266b587bd0d393a1e93b4a91ace139773a0070a185ca788b3fb84bb. |

## Reproduction

Extract the whole ZIP and run `python reproduce.py verify` from its top level for an offline SHA-256 check of every released file. The final experiment and the first execution both retain their estimator outputs. The hash manifest omits itself.

On Linux with a C++17 compiler and the versions in `requirements.txt`, run `python reproduce.py rescore --output-dir /new/directory` to recompute the frozen-checkpoint evaluation, including the 10,000 root-paired bootstrap replicates. Run `python reproduce.py retrain --output-dir /another/new/directory` to refit the six arms and calibration models before scoring. Each path must be new. CPU time-limited checkpoints depend on the machine and scheduling. The archived fixed-update estimates are the primary reproducibility target. The offline commands use the released US windows and historical UK and KIT tables. The reference build was Python 3.12 with the CPU build of PyTorch 2.6.0. Python setup can select the official PyTorch CPU wheel index. In training.json, peak RSS is the running process high-water mark, so these entries are process upper bounds rather than isolated allocations for a specific arm.

For source-level rebuilding, the public US revision is `tongxin-li/ACN-Data-Static@abb7cf15cc7108913e965d4375cc7270d532b65f`. `acn_acquire.py` expects its full bare clone at `pc5_work/acn_full.git` next to the extracted historical sources. The UK issuing, acknowledgment and application timestamps were unavailable for the registered independent field test. See the field eligibility ledger for the available observational replay. Historical physics kernels, neural architecture and comparison definitions are linked from the preregistration.

## Statistical conventions

Positive reported forecast gain means baseline MAE minus candidate MAE. A root quartet and all sibling worlds, law renders and seed scores stay together in the simulation bootstrap. The forced diagnostic denominator includes uncertain outputs. Two correct component signs are required in opposite-sign cases, each with true magnitude of at least 1 A. The phase with the complete exclusion catalogue fixes all five gates before opening its new final outcomes. Reusing the same public field cohort across the two executions does not provide a second independent field replication.
