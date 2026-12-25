# Physical-Causal Interpretability

Six rounds of experiments investigate which physical causes a Transformer can distinguish in EV charging histories and whether manipulating a learned direction improves its next five-minute current forecast.

| Evaluation | Result | Scope |
| --- | --- | --- |
| Explicit shared physical state and coordinate exchange | OOD current MAE fell from 0.667 to 0.447 A against the output-difference Transformer, a 33.0% reduction. Joint diagnosis and forecast net wins increased by 3.76 percentage points against the shared-state model trained without exchange supervision. | Round 5, fixed updates, primary simulator law. A 256-candidate physics baseline achieved 0.446 A. |
| Public EV charging telemetry | On 631 held-out UK charging sessions, the recent-measurement residual model achieved 0.408 A versus 0.469 A for the previous learned model and 0.501 A for the taper rule. | Electric Nation. The measured outcome was current. |
| Frozen Transformer and causal specificity | The target rank-two adapter reduced challenge MAE from 3.308 to 2.811 A. A matched generic adapter reached 2.390 A. Erasure and independent restoration of the target direction changed MAE by 0.031 and 0.040 A, below the registered 0.10 A thresholds. | Round 6, 2,048 paired simulator roots. The four registered mechanism and adapter claims did not pass. |

## Reproduce the release checks

From a clean checkout, run the following with Python 3.12. The release checks use the standard library. The optional field replay tests skip when NumPy or pandas is missing.

```sh
python -m unittest discover -s tests -v
sha256sum --check reports/SHA256SUMS
```

The checks read the UK cohort and round 5 seed-level tables, recompute forecast MAE from both worlds of each round 6 root, reproduce the post-hoc common-level contribution, and check the original registered decisions. Each panel contains 1,024 distinct roots indexed in the same order as the archived arrays. A root is shared across three model seeds. The release checks replay saved results. Full training and inference use the pinned dependencies and archived inputs below.

## Source maintenance checks

The current source reuses deterministic projections, model fits, and comparator predictions, removes unused work, and computes only the distances needed by greedy sample selection. To include the field replay tests, use the same dependencies as the [verification workflow](.github/workflows/verify.yml).

```sh
python -m pip install numpy==2.3.5 "pandas>=2.2,<4"
python -m unittest discover -s tests/numeric -v
python -m unittest discover -s tests -p test_field_replay.py -v
python -m compileall -q rounds
```

These checks isolate selection and scoring functions with synthetic arrays. They check selection equivalence, output routing, and per-run model-cache behavior; they do not execute archived PyTorch checkpoints or retrain models.

The [v1.0.0 source](https://github.com/ReviveCoding/Physical-Causal-Interpretability/tree/v1.0.0) and the separately distributed archives retain the original experiment code. Published evidence, protocols, and the original `freeze.json` have not been rewritten. Use the original archives for sealed reproduction: the round 6 integrity checks deliberately reject source files whose hashes differ from that manifest. New runs with maintained code can have different timings and can reach different training steps under a time budget, so they are separate from the archived timing experiments.

## Research materials

- [Integrated Korean report](reports/Physical_Causal_Interpretability_All_Experiments_KO.pdf)
- [Experiment and model register](reports/Physical_Causal_Experiment_and_Model_Register.xlsx)
- [50 experiment families](evidence/experiments.psv) and [30 model and comparator families](evidence/models.psv)
- [Round-by-round research source and protocols](rounds/)

Some original protocols and Korean reports cite access-controlled workspace files. The release checks use the six local protocol files and verify their SHA-256 digests without following those links. Keep the citations intact to preserve the original files. Round 1 uses the published snapshot as its reference. Rounds 2 through 6 use the recorded protocol checksums, the [round 5 freeze](rounds/05/src/freeze5.py) and the [round 6 manifest](rounds/06/freeze.json).

Use the [round 6 archive guide](rounds/06/ARCHIVE.md) to identify the files required for a sealed replay. The original archives are access-controlled and distributed separately. The rounds 1 through 5 bundle separates the initial and confirmed round 5 runs. The round 6 bundle contains the checkpoints, simulator arrays and per-root predictions.

If you already have the archives, verify the [SHA-256 checksums](reports/ARCHIVE_SHA256SUMS) before extracting each one into its own directory. The public numerical tests above run without either archive.

Public telemetry sources are [ACN-Data](https://ev.caltech.edu/dataset), [Electric Nation](https://commercial.nationalgrid.co.uk/electric-nation-data), and [KIT controlled vehicle tests](https://doi.org/10.5281/zenodo.17866847). The recorded field sessions support current forecasting comparisons. They lack independently linked vehicle acceptance limits and maintenance diagnoses.

### Replaying field inputs

Use `python replay/field_inputs.py acn --help` to reproduce the round-six ACN inputs from the historical R1–R4 inventories, R5 session archives, and a local source Git repository. Choose a new output directory. The replay applies the prior-session exclusions before within-cohort duplicate detection. For a single UK session stored as an NPZ with `ts`, `cur`, and `pil` arrays, use `python replay/field_inputs.py uk SESSION.npz --clock arrival --output windows.npz`. Add `--first` to record the first eligible window. Both commands require NumPy and pandas.

## Pretrained weights and inference

Run the round 6 Transformer and its rank-one and rank-two interventions on an eight-step command and current history. The release includes final step-200 weights for seeds 17, 43 and 97.

[Download the weights](https://github.com/ReviveCoding/Physical-Causal-Interpretability/releases/tag/round6-weights-v1) · [Run inference and reproduce the checks](WEIGHTS.md) · [Inference code](infer_round6.py)
