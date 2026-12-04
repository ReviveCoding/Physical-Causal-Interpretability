# Physical-Causal Interpretability

Six rounds of experiments investigate which physical causes a Transformer can distinguish in EV charging histories and whether manipulating a learned direction improves its next five-minute current forecast.

| Evaluation | Result | Scope |
| --- | --- | --- |
| Explicit shared physical state and coordinate exchange | OOD current MAE fell from 0.667 to 0.447 A against the output-difference Transformer, a 33.0% reduction. Joint diagnosis and forecast net wins increased by 3.76 percentage points against the shared-state model trained without exchange supervision. | Round 5, fixed updates, primary simulator law. A 256-candidate physics baseline achieved 0.446 A. |
| Public EV charging telemetry | On 631 held-out UK charging sessions, the recent-measurement residual model achieved 0.408 A versus 0.469 A for the previous learned model and 0.501 A for the taper rule. | Electric Nation. The measured outcome was current. |
| Frozen Transformer and causal specificity | The target rank-two adapter reduced challenge MAE from 3.308 to 2.811 A. A matched generic adapter reached 2.390 A. Erasure and independent restoration of the target direction changed MAE by 0.031 and 0.040 A, below the registered 0.10 A thresholds. | Round 6, 2,048 paired simulator roots. The four registered mechanism and adapter claims did not pass. |

## Reproduce the release checks

From a clean checkout, run the following with Python 3.12. The release checks use the standard library.

```sh
python -m unittest discover -s tests -v
sha256sum --check reports/SHA256SUMS
```

The checks read the UK cohort and round 5 seed-level tables, recompute forecast MAE from both worlds of each round 6 root, reproduce the post-hoc common-level contribution, and check the original registered decisions. Each panel contains 1,024 distinct roots indexed in the same order as the archived arrays. A root is shared across three model seeds. The release checks replay saved results. Full training and inference use the pinned dependencies and archived inputs below.

## Source maintenance checks

The current source reuses deterministic projections, model fits, and comparator predictions, removes unused work, and computes only the distances needed by greedy sample selection. Run the numerical regression checks with NumPy installed:

```sh
python -m pip install numpy==2.3.5
python -m unittest discover -s tests/numeric -v
python -m compileall -q rounds
```

These checks isolate selection and scoring functions with synthetic arrays. They check selection equivalence, output routing, and per-run model-cache behavior; they do not execute archived PyTorch checkpoints or retrain models.

The [v1.0.0 source](https://github.com/ReviveCoding/Physical-Causal-Interpretability/tree/v1.0.0) and the archives below retain the original experiment code. Published evidence, protocols, and the original `freeze.json` have not been rewritten. Use the original archives for sealed reproduction: the round 6 integrity checks deliberately reject source files whose hashes differ from that manifest. New runs with maintained code can have different timings and can reach different training steps under a time budget, so they are separate from the archived timing experiments.

## Research materials

- [Integrated Korean report](reports/Physical_Causal_Interpretability_All_Experiments_KO.pdf)
- [Experiment and model register](reports/Physical_Causal_Experiment_and_Model_Register.xlsx)
- [50 experiment families](evidence/experiments.psv) and [30 model and comparator families](evidence/models.psv)
- [Round-by-round research source and protocols](rounds/)

The round folders collect the research source for inspection. To rerun original experiment entry points with their expected paths, download the corresponding archive, verify its checksum, extract it into a separate directory, and follow its top-level README. The rounds 1–5 archive includes the historical round archives and separates the first and confirmed round 5 runs. The round 6 archive includes frozen checkpoints, simulator arrays, and per-root predictions. The archive links require access through the account that holds the research files.

- [Rounds 1–5 reproducibility archive](https://chatgpt.com/library?file_id=libfile_fde3_f-9b051324ac4c8191858e27002e6a71bf_ff6a3d996f2c8191b0fad313f27925d8&account_id=personal)
- [Round 6 reproducibility archive](https://chatgpt.com/library?file_id=libfile_fde3_f-ceb5fde8618c8191a5988916db9ab71a_ff6a3d996f2c8191b0fad313f27925d8&account_id=personal)
- [Archive SHA-256 checksums](reports/ARCHIVE_SHA256SUMS)

Public telemetry sources are [ACN-Data](https://ev.caltech.edu/dataset), [Electric Nation](https://commercial.nationalgrid.co.uk/electric-nation-data), and [KIT controlled vehicle tests](https://doi.org/10.5281/zenodo.17866847). The recorded field sessions support current forecasting comparisons. They lack independently linked vehicle acceptance limits and maintenance diagnoses.

### Replaying field inputs

Use `python replay/field_inputs.py acn --help` to reproduce the round-six ACN inputs from the historical R1–R4 inventories, R5 session archives, and a local source Git repository. Choose a new output directory. The replay applies the prior-session exclusions before within-cohort duplicate detection. For a single UK session stored as an NPZ with `ts`, `cur`, and `pil` arrays, use `python replay/field_inputs.py uk SESSION.npz --clock arrival --output windows.npz`. Add `--first` to record the first eligible window. Both commands require NumPy and pandas.
