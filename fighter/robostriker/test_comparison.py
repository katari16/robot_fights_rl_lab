"""Repeated scenarios must not masquerade as independent evaluation samples."""

import json
from pathlib import Path
import tempfile
import unittest
from compare import compare


class ComparisonTest(unittest.TestCase):
    def test_repeated_opponents_retain_starting_condition_uncertainty(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline, candidate = root/"baseline.pt", root/"candidate.pt"
            for checkpoint in (baseline, candidate):
                for opponent in range(4):
                    folder = root/f"{checkpoint.stem}-{opponent}"
                    folder.mkdir()
                    report = {"checkpoint": str(checkpoint), "candidate_side": 0, "censored": 0,
                              "seed": 1, "opponent": str(opponent), "result": {}}
                    bouts = []
                    for i in range(4):
                        outcome = "draw" if checkpoint == baseline else ("win" if i < 3 else "loss")
                        bouts.append({"env": i, "outcome_A": outcome,
                                      "termination": [{"falldone": outcome == "loss"}, {"falldone": outcome == "win"}]})
                    (folder/"report.json").write_text(json.dumps(report))
                    (folder/"first_bouts.json").write_text(json.dumps(bouts))
            report = compare(root, baseline)
            result = next(r for r in report["candidates"] if r["checkpoint"] == str(candidate))
            self.assertEqual(result["starting_condition_clusters"], 4)
            self.assertEqual(result["bouts"], 16)
            self.assertLessEqual(result["score_difference_95"][0], 0)
            self.assertFalse(result["passes_statistical_gate"])


if __name__ == "__main__":
    unittest.main()
