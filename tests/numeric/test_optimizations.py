"""Regression checks for archive-coupled kernels, using NumPy fixtures.

Load the actual function definitions without their archive-dependent imports.
These checks do not run archived PyTorch checkpoints or model training.
"""
import ast
from collections import Counter
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def functions(path, names, namespace):
    source = ROOT / path
    nodes = [node for node in ast.parse(source.read_text()).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in nodes} != set(names):
        raise ValueError(f"Missing function in {path}: {names}")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)
    return namespace


def dense_selection(z, score):
    """Original dense distance reference, retained only for small test inputs."""
    distances = np.sqrt(((z[:, None] - z[None, :]) ** 2).mean(2))
    picks = []
    for _ in range(7):
        rank = score.copy()
        if picks:
            rank += .7 * distances[:, picks].min(axis=1)
        rank[picks] = -np.inf
        picks.append(int(rank.argmax()))
    return picks


class SelectionTests(unittest.TestCase):
    def test_incremental_distances_match_dense_selection(self):
        select = functions("rounds/04/src/label4.py", ["diverse_picks"],
                           {"np": np})["diverse_picks"]
        for seed in range(40):
            for dtype in (np.float32, np.float64):
                with self.subTest(seed=seed, dtype=dtype):
                    rng = np.random.default_rng(seed)
                    z = rng.normal(size=(35, 44)).astype(dtype)
                    score = rng.normal(size=35).astype(dtype)
                    if seed % 4 == 0:
                        z[::2] = z[0]
                        score[:] = 0
                    self.assertEqual(select(z, score), dense_selection(z, score))
        self.assertEqual(select(np.zeros((35, 44)), np.zeros(35)), list(range(7)))


class ArrayTensor(np.ndarray):
    def numpy(self):
        return np.asarray(self)


class ScoringCacheTests(unittest.TestCase):
    def test_final_scoring_reuses_fits_and_refreshes_them_for_each_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "fit").mkdir()
            (root / "fit/selection.json").write_text('{"rank": 2}')
            (root / "freeze.json").touch()
            calls = Counter()
            saved = {}

            def model(seed, kind="erm"):
                calls["models"] += 1
                return seed, kind

            def load_fit(path):
                name = Path(path).name
                if name == "reg.pkl":
                    return {}
                if name == "support.pkl":
                    return {s: {1: 1, 2: 2} for s in (17, 43, 97)}
                calls["axes"] += 1
                return {k: {1: 1, 2: 2} for k in ("erm", "init")}

            def load_data(name):
                return dict(name=name, u=np.array([8, 32]), ok=np.array([True, False]))

            def dataset(data, command, variant="base"):
                return np.full((2, 2, 9, 3), len(data["name"]) + len(variant)), None, None

            def evaluate(m, mi, entry, initial, aux, data, command, variant, donors, ok):
                self.assertEqual(m[0], mi[0])
                self.assertEqual(entry, initial)
                return {"native": np.full((2, 2), m[0] + entry + len(data["name"]))}

            def save(path, **arrays):
                saved[Path(path).name] = {key: value.copy() for key, value in arrays.items()}

            namespace = dict(
                np=SimpleNamespace(ndarray=np.ndarray, savez_compressed=save),
                json=json, ROOT=root, DOUT=root / "rows", S=[17, 43, 97],
                joblib=SimpleNamespace(load=load_fit), model=model, load=load_data,
                dataset=dataset, get=lambda m, x: (x.mean(-2), x),
                out=lambda m, x: np.asarray(x.sum(-1) + m[0]).view(ArrayTensor),
                tt=lambda x: x, evaluate=evaluate,
                common=lambda data, u, v, regs: {"y": np.full((2, 2), len(data["name"]))},
            )
            run = functions("rounds/06/src/score.py", ["evaluate_main"], namespace)["evaluate_main"]
            for invocation in (1, 2):
                with redirect_stdout(io.StringIO()):
                    run("final")
                self.assertEqual(calls, Counter(models=9 * invocation, axes=3 * invocation))
                self.assertEqual(len(saved), 287)
                for name, arrays in saved.items():
                    parts = name.split("_")
                    panel = parts[0]
                    if parts[-1] == "common":
                        expected = len("final_" + panel)
                        np.testing.assert_array_equal(arrays["y"], np.full((2, 2), expected))
                    else:
                        seed, rank = map(int, parts[-2:])
                        expected = seed + rank + len("final_" + panel)
                        np.testing.assert_array_equal(arrays["native"], np.full((2, 2), expected))
                        self.assertIn("paired_reference", arrays)


if __name__ == "__main__":
    unittest.main()


class FieldSelectionTests(unittest.TestCase):
    def test_archived_reference_comparison_uses_only_selected_predictions(self):
        import pandas as pd

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for rel in ("fit", "data", "results", "field"):
                (root / rel).mkdir()
            folder = root / "field"
            predictor = SimpleNamespace(predict=lambda x: np.ones(len(x)))
            ns = functions(
                "rounds/06/src/field_extra6.py", ["selected_rank", "target_errors", "baselines"],
                dict(np=np, pd=pd, json=json, ROOT=root, R5=root, fielddir=folder, r3=root,
                     legacy_inputs=lambda x, m: (x, np.ones(len(x)), None, None, None),
                     joblib=SimpleNamespace(load=lambda path: ([predictor] * 4, None, None))),
            )
            for site in ("caltech", "jpl"):
                (root / "results" / f"us_model_{site}_example.joblib").touch()
                np.savez(root / "data" / f"acn_{site}.npz", meta_sid=["old"])
                np.savez(folder / f"acn_{site}.npz", meta_sid=["new"], meta_dev=["a"],
                         X=np.ones((1, 9)), mask=[True], Y=[0.0], time=np.array([1]), sid=[0])
            for rank in (2, 4):
                (root / "fit/selection.json").write_text(json.dumps({"rank":rank}))
                for site in ("caltech", "jpl"):
                    for track in ("observed_at_cut", "hold_last_history_pilot"):
                        np.savez(folder / f"ACN_{site}_{track}.npz", **{
                            f"target{r}_{s}": [r] for r in (1, rank) for s in (17, 43, 97)
                        })
                ns["baselines"]()
                out = pd.read_csv(folder / "archived_predictors_intervals.csv")
                self.assertEqual(set(out["rank"]), {1, rank})
                ridge = out[out.method.str.endswith("_ridge") & (out["rank"] == rank)]
                self.assertEqual(set(ridge.gain), {1 - rank})
