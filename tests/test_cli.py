import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from lab08_core import ShopParams, run_q_learning
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import Settings, Training, load_checkpoint


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.a = Path(self.tmp.name) / "a.json"
        self.b = Path(self.tmp.name) / "b.json"

    def cli(self, *args, ok=True):
        result = subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)],
                                capture_output=True, text=True)
        if ok:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertTrue(result.stderr.strip())
            self.assertNotIn("Traceback", result.stderr)
        return result.stdout

    def train(self, path, days, *extra, ok=True):
        return self.cli("train", "--fee", 200, "--seed", 7, "--days", days,
                        "--out", path, *extra, ok=ok)

    def test_resume_bitwise(self):
        for split in (1, 99, 100, 101):
            with self.subTest(split=split):
                self.train(self.a, split, "--alpha", 0.3, "--half-life", "inf", "--epsilon", 0.4)
                self.train(self.a, 220-split, "--resume", self.a)
                self.train(self.b, 220, "--alpha", 0.3, "--half-life", "inf", "--epsilon", 0.4)
                self.assertEqual(self.a.read_bytes(), self.b.read_bytes())
                result = json.loads(self.cli("evaluate", self.a))
                self.assertEqual(result["days_trained"], 220)
                q = load_checkpoint(self.a).q
                self.assertEqual(result["q_sha256"], hashlib.sha256(
                    np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest())

    def test_matches_reference(self):
        # Capture the actual table passed to the reference update.
        captured = []
        def update(q, *args):
            q_update(q, *args)
            captured[:] = [q.copy()]
        settings = Settings(200, 7)
        training = Training(settings)
        training.advance(237)
        ref = run_q_learning(ShopParams(order_fixed_cost=200), 0.95, 237, 7,
                             epsilon_greedy, update)
        self.assertTrue(np.array_equal(training.q, captured[0]))
        self.train(self.a, 237)
        result = json.loads(self.cli("evaluate", self.a))
        self.assertEqual(result["policy"], ref.policy.probs.argmax(axis=1).tolist())
        self.assertAlmostEqual(result["score"], ref.score)

    def test_errors(self):
        self.cli("evaluate", self.a, ok=False)
        self.train(self.b, 0, ok=False)
        self.assertFalse(self.b.exists())
        self.a.write_text("{")
        self.train(self.b, 1, "--resume", self.a, ok=False)
        self.assertFalse(self.b.exists())
        self.train(self.a, 100)
        original = self.a.read_bytes()
        self.train(self.a, 1, "--resume", self.a, "--epsilon", 0.9, ok=False)
        self.assertEqual(self.a.read_bytes(), original)
        self.train(self.b, 1, "--resume", self.a, "--alpha", "nan", ok=False)
        self.assertFalse(self.b.exists())
        payload = json.loads(original)
        payload["payload"]["version"] = 999
        self.a.write_text(json.dumps(payload))
        self.cli("evaluate", self.a, ok=False)

    def test_compare(self):
        result = json.loads(self.cli("compare", "--fee", 200, "--days", 10, "--n-seeds", 2))
        self.assertEqual({row["route"] for row in result["routes"]},
                         {"order-up-to sweep", "value iteration", "Q-learning"})
        self.cli("compare", "--fee", 0, "--days", 10, "--n-seeds", 1, ok=False)
