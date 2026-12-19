"""Replay published current errors using archived predictions and aggregate tables."""
import csv
import gzip
import hashlib
import json
import unittest
from collections import defaultdict
from pathlib import Path
from statistics import mean

EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"


def rows(name):
    with (EVIDENCE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class ReleaseResults(unittest.TestCase):
    def test_protocol_snapshots(self):
        rounds = EVIDENCE.parent / "rounds"
        # Round 1 is pinned to the public snapshot. Round 5 uses the freeze5.py digest.
        files = {
            "01/configs/Physical_Causal_Preregistration_v1.1.json":
                "8c8b35210ac4a782d6eaca3909bab8c1d2bab90a60b48e45d0828e4ef6c53219",
            "05/config/Physical_Causal_R5_Preregistration.json":
                "e5d0f6097d5dc408fc46dac8ad3fc361ef77918c20de24736d40154abae6c1ca",
        }
        for number in ("02", "03", "04"):
            receipt = (rounds / number / "protocol.sha256").read_text(encoding="utf-8")
            files[f"{number}/protocol.json"] = receipt.split()[0]
        freeze = json.loads((rounds / "06/freeze.json").read_text(encoding="utf-8"))
        files["06/protocol.json"] = freeze["sha256"]["protocol.json"]
        for name, expected in files.items():
            with self.subTest(protocol=name):
                self.assertEqual(hashlib.sha256((rounds / name).read_bytes()).hexdigest(), expected)

    def test_held_out_uk_chargers(self):
        cohort = {r["method"]: r for r in rows("round3_uk_metrics.csv")
                  if r["mode"] == "held_device_later" and r["regime"] == "all"}
        for method, expected in [("taper", .501), ("gate", .469), ("rich_residual", .408)]:
            self.assertEqual(int(cohort[method]["sessions"]), 631)
            self.assertAlmostEqual(float(cohort[method]["mae"]), expected, places=3)

    def test_round5_shared_swap(self):
        fixed = [r for r in rows("round5_metrics.csv") if
                 (r["budget"], r["law"], r["panel"]) == ("fixed", "nom", "OOD")]
        for arm, expected in [("LegacyAllEdges", .667), ("SharedEdges", .498), ("SharedSwap", .447)]:
            records = [r for r in fixed if r["arm"] == arm]
            self.assertEqual(sorted(int(r["seed"]) for r in records), [17, 43, 97])
            self.assertAlmostEqual(mean(float(r["mae"]) for r in records), expected, places=3)
        decision = json.loads((EVIDENCE / "round5_decisions.json").read_text())
        self.assertEqual(decision["fixed"]["gates"], dict(F=True, D=False, N=False, M=False, J=True))

    def test_frozen_model_and_adapters(self):
        methods = ("native", "target_adapter", "generic_adapter", "boost")
        errors = defaultdict(dict)
        with gzip.open(EVIDENCE / "round6_predictions.csv.gz", "rt", newline="") as stream:
            for r in csv.DictReader(stream):
                key = (r["panel"], int(r["root"]), int(r["seed"]))
                world = int(r["world"])
                self.assertNotIn(world, errors[key])
                errors[key][world] = [float(r[m]) - float(r["target"]) for m in methods]
        expected_keys = {(p, i, s) for p in ("A", "B") for i in range(1024) for s in (17,43,97)}
        self.assertEqual(set(errors), expected_keys)
        losses = [[] for _ in methods]
        level_gains = []
        for worlds in errors.values():
            self.assertEqual(set(worlds), {0, 1})
            coordinates = []
            for i, col in enumerate(losses):
                a, b = worlds[0][i], worlds[1][i]
                col.append((abs(a) + abs(b)) / 2)
                coordinates.append((abs((a + b) / 2), abs((a - b) / 2)))
            (m0,g0), (m1,g1) = coordinates[:2]
            level_gains.append((max(m0,g0)-max(m1,g0)+max(m0,g1)-max(m1,g1))/2)
        native, target, generic, boost = map(mean, losses)
        for predicted, expected in zip((native,target,generic,boost),(3.308,2.811,2.390,1.489)):
            self.assertAlmostEqual(predicted, expected, places=3)
        self.assertAlmostEqual(mean(level_gains)/(native-target), .974575, places=5)

    def test_round6_registered_conclusions(self):
        decision = json.loads((EVIDENCE / "round6_decisions.json").read_text())
        for rank, family, n, passed in [(1,"M",25,13),(2,"M",25,12),(1,"G",8,1),(2,"G",8,2)]:
            subset = [r["passed"] for r in decision if r["family"]==family and r["rank"]==rank]
            self.assertEqual((len(subset), sum(subset)), (n,passed))
            self.assertFalse(all(subset))
