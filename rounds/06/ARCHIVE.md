# Round 6 archive guide

This round tested representations from three existing current prediction Transformers. Neither the one-dimensional nor the selected two-dimensional intervention met all mechanism criteria. The additional improvement test also failed. On the challenge set, two-dimensional calibration reduced MAE from 3.308471 A to 2.811396 A. Common-direction calibration reached 2.390 A and full-history boosting reached 1.489 A.

## Reading the archive

The paths below refer to the extracted archive. The public snapshot includes the [protocol](protocol.json) and [freeze manifest](freeze.json). The manifest covers 74 files fixed before scoring.

- `R6/results/audit.json` records the independent checks. `decisions.json` lists one-sided bounds, seeds, thresholds and decisions. LCB and UCB in the precision tables are one-sided 98.75% limits. The `ci95` intervals are two-sided. Where every seed must agree on direction, a mean confidence bound alone cannot determine the decision.
- `comparisons.csv` and `behavior_paired_intervals.csv` distinguish factual current errors from errors in paired-world effects. The independent unit is the physical root. Commands, edits and seeds are repeated measurements within a root.
- `R6/results/rows` groups arrays by cohort, sensor condition, next command, seed and dimension. Matching `common` entries hold ground truth and observation-based predictions. In the fixed 24 A block, even rows are active and the following odd rows are inactive. Cohorts A and B each contain 1,024 roots. Use `ids` for row order.
- `R6/data` stores splits, independent donors and match outcomes. The last axis of `q` indexes initial state of charge, taper onset and maximum accepted current. The final axis of `y` follows supply commands of 8, 32, 24 and 16 A. The four worlds are baseline, P changed, another cause changed and both changed. The two-world diagnostic evaluates both directions.
- `secondary.json`, `mixed_cause_errors.csv` and `mixed_sign_standardized.csv` contain joint diagnoses, interventions and paired comparisons. `read_permutation.csv` uses the registered history strata. The auxiliary `ad_read_replaced` runs used unstratified replacements.
- `trajectory.json` and `trajectory_refit.csv` compare historical factual labels with targets shuffled by root. `R6/fit` contains weights, readouts and support models. The calibration split supports precision estimates for some continuous metrics. The sample cannot establish joint power across all conditions, including the 24 A block.
- `R6/results/field` covers the US, UK and German data. Use `uk_independent` for new UK evaluations. `UK_cached_new_observed` and `UK_held_replay` reuse round 5 data. In the preliminary ACN parser, `no_issued_pilot` means usable pilot telemetry was missing. No separate command log was obtained. The US cohort uses the latest 20% after excluding prior screening IDs and near duplicates.
- The `train`, `final` and `stats` logs cover discovery and calibration, frozen prediction, and aggregation respectively. `latency.csv` records a separate batch-one timing run and its process RSS. Full RSS histories were unavailable for the original runs.

## Replay with the original archive

Use Python 3.12 and CPU PyTorch. Extract the ZIP into a new directory and run the following commands there. The wrapper fixes BLAS and PyTorch thread counts.


```bash
python -m pip install -r requirements.txt
bash R6/run R6/src/recheck_saved.py
```

The read-only check verifies the pre-evaluation hashes and the ninth current value for 7,168 roots under four supply commands. It recomputes key predictions from the saved models and calibrators and compares them with the stored arrays and reported values. If the bundled shared libraries are incompatible, use the original Linux environment or rebuild the two libraries.

```bash
c++ -O3 -shared -fPIC Physical_Causal_R5_Canonical/src/fast.cpp -o Physical_Causal_R5_Canonical/src/fast.so
c++ -O3 -shared -fPIC Physical_Causal_R5_Canonical/src/physics_general.cpp -o Physical_Causal_R5_Canonical/src/physics_general.so
```

To regenerate tables, work on a copy and run `bash R6/run R6/src/stats6.py`. Keep the original roots and seeds fixed. New experiments need a new protocol and evaluation sample.

A complete historical duplication audit requires the rounds 1 through 5 archives and the ACN static mirror. Follow the original data distribution terms. The recorded SHA-256 for the UK release is `ed001d0dfe9cf59540a11f7da45e5500c7981a9acfccb2c0e6b4aae0ee4a4f42`.

See the [telemetry sources and replay commands](../../README.md#replaying-field-inputs) and [archive checksums](../../reports/ARCHIVE_SHA256SUMS).
