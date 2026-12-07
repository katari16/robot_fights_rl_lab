"""Repeated scenarios must not masquerade as independent evaluation samples."""

import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from compare import ROOT, compare
from publish import archive_evaluations


class ComparisonTest(unittest.TestCase):
    def test_published_bouts_reproduce_comparison_without_checkpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "example-evaluation"
            baseline = Path("fighter/output/example/baseline.pt")
            for name, outcome in (("baseline", "draw"), ("candidate", "win")):
                case = run / (("z-" if name == "baseline" else "a-") + name)
                case.mkdir(parents=True)
                report = {"checkpoint": str(ROOT / f"fighter/output/example/{name}.pt"),
                          "candidate_side": 0, "censored": 0, "seed": 1,
                          "opponent": "release", "result": {}}
                bouts = [{"env": i, "outcome_A": outcome if i < 3 else "loss",
                          "termination": [{"falldone": i == 3}, {"falldone": outcome == "win" and i < 3}]}
                         for i in ([3, 0, 1, 2] if name == "baseline" else [0, 1, 2, 3])]
                (case / "report.json").write_text(json.dumps(report))
                (case / "first_bouts.json").write_text(json.dumps(bouts))
            expected = compare(run, baseline)
            archive = root / "records.zip"
            archive_evaluations([run], archive)
            original_bytes = archive.read_bytes()
            archive_evaluations([run], archive)
            self.assertEqual(original_bytes, archive.read_bytes())
            with zipfile.ZipFile(archive) as source:
                source.extractall(root / "extracted")
            restored = compare(root / "extracted/example-evaluation", baseline)
            self.assertEqual({r["checkpoint"]: r for r in expected["candidates"]},
                             {r["checkpoint"]: r for r in restored["candidates"]})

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
