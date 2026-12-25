# Round 6 Transformer weights and intervention adapters

Run the round 6 Transformer and its rank-one and rank-two interventions on an eight-step command and current history. The release includes final step-200 weights for seeds 17, 43 and 97.

## Files and integrity

The six PyTorch state dictionaries match the [pre-scoring manifest](rounds/06/freeze.json). `true` uses factual labels. `permuted` is the matched negative control. The scorer uses the factual trajectory for adapter inference. Each `interventions_SEED.npz` holds the frozen site and seven sets of numeric adapter parameters at each rank, exported from the corresponding verified `axis_SEED.pkl`. Arrays 0 through 6 contain the input basis, output basis, mean, standard deviation, scale, weight matrix and bias. The ZIP omits estimator pickles, input histories, training logs and intermediate steps.

Download [pci-round6-weights-v1.zip](https://github.com/ReviveCoding/Physical-Causal-Interpretability/releases/download/round6-weights-v1/pci-round6-weights-v1.zip) and [SHA256SUMS](https://github.com/ReviveCoding/Physical-Causal-Interpretability/releases/download/round6-weights-v1/SHA256SUMS) to a separate directory. From a clean checkout of this tag, run the following commands in a Linux shell. Set ASSETS to that directory and use an empty output directory.

~~~sh
ASSETS=/path/to/downloads
(cd "$ASSETS" && sha256sum -c SHA256SUMS) || exit 1
python -m zipfile -e "$ASSETS/pci-round6-weights-v1.zip" weights
(cd weights && sha256sum -c CHECKSUMS.txt) || exit 1
~~~

## Inference and evaluation

Use Python 3.12, PyTorch and NumPy. All values below are amperes. Eight recorded commands and eight observed currents precede the new request.

~~~sh
python -m pip install torch numpy
python infer_round6.py weights --seed 17 --rank 2 --commands 8 16 24 32 8 16 24 32 --currents 8 16 22 24 8 15 21 23 --request 32
~~~

The intact forecast is approximately 21.832 A. The target forecast is approximately 21.456 A. For prediction-level evaluation, extract the original round 6 archive and run `python infer_round6.py weights --replay /path/to/R6`. This reads `data/final_A.npz`, `data/final_B.npz` and the corresponding `results/rows/` files, checks every prediction within 0.0001 A and reports the mean of six panel-by-seed MAEs for each rank. The [archive guide](rounds/06/ARCHIVE.md) covers the other endpoints. The README describes the table checks available without those inputs.

## Verification scope

At a 32 A request, the three-seed challenge MAE was 3.308468 A for the intact model, 2.811394 A with the rank-two target adapter and 2.390364 A with the matched generic adapter. Replaying both panels and ranks reproduced all eight forecast paths within 0.000025 A of the archived predictions. The four registered mechanism and adapter claims still fail their acceptance tests.
