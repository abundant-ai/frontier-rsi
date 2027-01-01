"""GPU-free checks for the public task bundles. Run with python -m unittest discover -s tests."""
import json
from pathlib import Path
import runpy
import unittest


TASKS = Path(__file__).resolve().parents[1] / "tasks"


class PublicTasks(unittest.TestCase):
    def test_scoring(self):
        tasks = sorted(TASKS.glob("*/*/task.toml"))
        self.assertTrue(tasks)
        for task in tasks:
            with self.subTest(task=task.parent.name):
                root = task.parent / "tests"
                cfg = json.loads((root / "frontier_score.json").read_text())
                if cfg.get("calibration_status") == "to-be-calibrated":
                    self.assertIsNone(cfg["best_raw"])
                    continue
                scorer = runpy.run_path(str(root / "frontier_score.py"))
                points = scorer["points"]
                ref, base = cfg["best_raw"], cfg["baseline"]
                if cfg["direction"] == "maximize":
                    floor = ref * 0.7
                    if base is not None:
                        floor = max(floor, base)
                else:
                    self.assertEqual(cfg["direction"], "minimize")
                    floor = ref / 0.7
                    if base is not None:
                        floor = min(floor, base)
                self.assertAlmostEqual(cfg["cutoff"], floor)
                self.assertAlmostEqual(scorer["cutoff"](cfg), floor)
                for fraction, score in [(-0.1, 0), (0, 0), (0.5, 50), (1, 100), (1.2, 120), (2, 150)]:
                    self.assertAlmostEqual(points(floor + fraction * (ref - floor), cfg), score)
                for value in [base, None, True, float("nan"), float("inf")]:
                    self.assertEqual(points(value, cfg), 0)

    def test_interface_preservation(self):
        task = TASKS / "post-training/pt-interfaceport-easy-rl-qwen3-4b"
        params = {"task": "port", "interface": "api.py", "files": {"api.py": "original"}}
        for script in ["tests/evaluate.py", "environment/app/evaluate.py"]:
            with self.subTest(script=script):
                intact = runpy.run_path(str(task / script))["interface_intact"]
                self.assertTrue(intact(params, {"api.py": "original", "caller.py": "updated"}))
                self.assertFalse(intact(params, {"api.py": "modified"}))
                self.assertFalse(intact(params, {}))
                self.assertTrue(intact({"task": "repair"}, {}))
