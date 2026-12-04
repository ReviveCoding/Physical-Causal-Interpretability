import itertools
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    from replay import field_inputs as replay
except ModuleNotFoundError as exc:
    if exc.name not in {"pandas", "numpy"}:
        raise
    np = None


@unittest.skipIf(np is None, "field replay requires numpy and pandas")
class FieldReplayTests(unittest.TestCase):
    def test_exclusions_across_rounds_and_sites(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(1, 6):
                (root / f"r{i}").mkdir()
            np.savez(root / "r1/jpl_legacy.npz", session=["older"])
            np.savez(root / "r5/acn_caltech.npz", meta_sid=["newer"], meta_start=[100], meta_dev=["unit"])
            ids, times = replay.read_prior(root, root / "r5")
            self.assertTrue(replay.is_prior(ids, times, "jpl", "other", "older", 400))
            self.assertTrue(replay.is_prior(ids, times, "jpl", "other", "newer", 400))
            self.assertTrue(replay.is_prior(ids, times, "caltech", "unit", "x", 130))
            self.assertFalse(replay.is_prior(ids, times, "caltech", "unit", "x", 131))
            self.assertFalse(replay.is_prior(ids, times, "jpl", "unit", "x", 129))

    def test_first_valid_uk_window_after_invalid_start(self):
        ts = np.arange(0, 11000, 60)
        cur = np.full(len(ts), 12.0)
        pilot = np.full(len(ts), 30.0)
        pilot[:20] = np.nan
        rows = list(replay.iter_uk_windows(ts, cur, pilot, "arrival"))
        first = list(itertools.islice(replay.iter_uk_windows(ts, cur, pilot, "arrival"), 1))
        self.assertGreater(len(rows), 1)
        self.assertGreater(rows[0][0], 2400)
        for actual, expected in zip(first[0], rows[0]):
            np.testing.assert_array_equal(actual, expected)
