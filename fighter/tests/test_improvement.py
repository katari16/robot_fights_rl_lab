"""Checks for adaptive exploration, the opening search and recovery."""

import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fighter.league import (
    RUNS,
    TARGET_SECONDS,
    benchmark,
    manage,
    publish,
    response,
    search,
    train,
    training_complete,
)
from fighter.league.arena import (
    ACTIONS,
    WIDTH,
    Frozen,
    Opening,
    constant,
    exported,
    forward,
)


class ImprovementTests(unittest.TestCase):
    def test_chart_includes_regressions_and_ignores_partial_log_entries(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(publish, "STORE", Path(d)),
        ):
            root = Path(d)
            (root / "dev").mkdir()
            rows = []
            for step, score in ((1, 0.6), (2, 0.5)):
                rows.append(
                    json.dumps({"method": "ppo", "step": step, "bouts": 36 * step})
                )
                train.write_json(
                    root / f"dev/ppo_step_{step:06}.json",
                    {
                        "summary": {
                            "score": score,
                            "actions": {"left_punch": 5, "guard": 3},
                        }
                    },
                )
            (root / "ppo.log").write_text("Starting\n" + "\n".join(rows) + '\n{"step":')
            series = publish.history()["ppo"]
            self.assertEqual([x["score"] for x in series], [0.6, 0.5])
            self.assertEqual(series[1]["left_share"], 5 / 8)

    def test_extra_comparison_requires_every_side_and_opponent(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(response, "STORE", Path(d)),
            patch.object(response, "REPLICATION", [341001, 341002]),
        ):
            matches = [
                {
                    "seed": seed,
                    "rival": rival,
                    "side": side,
                    "outcome": 0,
                    "points": 1,
                    "against": 1,
                    "fell": False,
                    "ring_out": False,
                    "actions": [2],
                }
                for seed in response.REPLICATION
                for rival in response.OPPONENTS
                for side in range(2)
            ]
            path = Path(d) / "check_doubleq63.json"
            train.write_json(
                Path(d) / "replication_matches.json",
                {"left_punch": matches, "response": matches},
            )
            candidate = {"player": "doubleq/step_000063", "matches": matches}
            train.write_json(path, candidate)
            result = response.compare_leader()
            self.assertEqual(result["vs_left"][candidate["player"]]["delta"], 0)
            checkpoint = Path(d) / "paired/step_000696.npz"
            checkpoint.parent.mkdir()
            train.export(checkpoint, constant("left_punch"))

            def simulated(pool, policy, rivals, seeds):
                return {
                    "paired/step_000696": [r for r in matches if r["rival"] in rivals]
                }

            with patch.object(response, "play", side_effect=simulated) as play:
                joint = response.compare_leader(object(), include_paired=True)
                self.assertEqual(joint["vs_doubleq"]["delta"], 0)
                self.assertEqual(play.call_count, len(response.OPPONENTS))
                (Path(d) / "check_paired696.json").unlink()
                response.compare_leader(object(), include_paired=True)
                self.assertEqual(play.call_count, len(response.OPPONENTS))
            train.write_json(path, {**candidate, "matches": matches[1:] + matches[1:2]})
            with self.assertRaisesRegex(ValueError, "fixtures"):
                response.compare_leader()

    def test_distance_response_uses_only_visible_skill_and_range(self):
        state = np.zeros(WIDTH, np.float32)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "response.npz"
            train.export(path, response.response(0.5))
            policy = exported(path)
        for skill in ACTIONS:
            for distance in (0.25, 0.6):
                state.fill(0)
                state[response.OPPONENT_SKILL + ACTIONS.index(skill)] = 1
                state[response.FORWARD_DISTANCE] = distance
                selected = ACTIONS[int(forward(policy, state).argmax())]
                expected = (
                    "right_punch"
                    if skill == "right_kick" and distance > 0.5
                    else "left_punch"
                )
                self.assertEqual(selected, expected)
        used = set(benchmark.DEV) | set(benchmark.FINAL)
        for seeds in (response.CHECK, response.SCREEN, response.REPLICATION):
            self.assertTrue(used.isdisjoint(seeds))
            used.update(seeds)

    def test_incomplete_or_corrupt_run_cannot_open_holdout(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for method in RUNS:
                folder = root / method
                folder.mkdir()
                row = {
                    "method": method,
                    "active_seconds": TARGET_SECONDS,
                    "step": 42,
                    "bouts": 99,
                }
                marker = folder / "complete.json"
                train.write_json(marker, row)
                self.assertFalse(training_complete(root))
                train.export(folder / "step_000042.npz", constant("left_punch"))
            self.assertTrue(training_complete(root))
            for value in (0, TARGET_SECONDS - 1, "inf", None):
                train.write_json(marker, {**row, "active_seconds": value})
                self.assertFalse(training_complete(root))
            train.write_json(marker, {**row, "method": "ppo"})
            self.assertFalse(training_complete(root))
            marker.write_text("{")
            self.assertFalse(training_complete(root))

    def test_only_latest_development_results_change_exploration(self):
        for method in ("ppo", "doubleq", "paired"):
            learner = SimpleNamespace()
            latest = {
                "player": method + "/step_000050",
                "score": 0.81,
                "actions": {"left_punch": 95, "guard": 5},
            }
            board = {
                "latest": {method + "/step_000050": latest},
                "constant": {"score": 0.82},
            }
            tuned = train.adapt(learner, method, board)
            self.assertEqual(tuned["mode"], "explore")
            latest["score"] = 0.83
            normal = train.adapt(learner, method, board)
            self.assertEqual(normal["mode"], "standard")
            if method == "ppo":
                self.assertGreater(tuned["entropy"], learner.entropy)
            elif method == "doubleq":
                self.assertGreater(tuned["epsilon_floor"], learner.floor)
            else:
                self.assertGreater(
                    tuned["second_choice_probability"],
                    normal["second_choice_probability"],
                )

    def test_opening_only_advances_at_legal_decisions(self):
        opening = Opening((1, 3), constant("left_punch"))
        rival = Frozen(None, 0, opening)

        def request(ready):
            return rival.predict(np.zeros(108), action_masks=[True, ready])[0]

        self.assertEqual(request(True), 1)
        self.assertEqual(request(False), 0)
        self.assertEqual(request(True), 3)
        with patch("fighter.league.arena.state", return_value=np.zeros(218)):
            self.assertEqual(request(True), 2)

    def test_generation_is_repeatable_and_boundaries_are_disjoint(self):
        initial = search.proposals(0, {})
        self.assertEqual(len(set(initial)), len(ACTIONS) ** 2)
        previous = {"verify": [{"moves": list(p)} for p in initial[:4]]}
        children = search.proposals(1, previous)
        self.assertEqual(children, search.proposals(1, previous))
        self.assertTrue(set(initial[:4]) <= set(children))
        self.assertTrue(all(2 <= len(p) <= 5 for p in children))
        self.assertEqual(len(set(children)), 25)

    def test_search_filters_draws_and_falls_and_feeds_verified_counters(self):
        valid = {
            "score": 0.6,
            "points_per_bout": 1.3,
            "conceded_per_bout": 1.0,
            "fall_rate": 0.0,
            "ring_outs": 0,
            "moves": [2, 3],
        }
        self.assertTrue(search.qualify(valid))
        for key, value in (
            ("score", 0.5),
            ("points_per_bout", 1.0),
            ("fall_rate", 0.03),
            ("ring_outs", 1),
        ):
            self.assertFalse(search.qualify({**valid, key: value}))
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(train, "STORE", Path(d)),
            patch.object(search, "STORE", Path(d)),
        ):
            root = Path(d)
            (root / "search").mkdir()
            (root / "ppo").mkdir()
            net = constant("left_punch")
            train.export(root / "ppo/step_000001.npz", net)
            result = {
                "accepted": [valid],
                "verify": [valid],
                "generation": 0,
                "parent": "ppo/step_000001",
                "finished": 1,
            }
            train.write_json(root / "search/round_0000.json", result)
            search.sync_archive()
            search.sync_archive()
            self.assertEqual(
                len(json.loads((root / "counters.json").read_text())["archive"]), 1
            )
            rows = train.lineup(
                {"left_punch": 2, "scripted": None},
                net,
                {},
                np.random.default_rng(42),
                400,
                0,
            )
            counters = [p for name, p, *_ in rows if name == "counter"]
            self.assertGreater(len(counters), 0)
            self.assertEqual(counters[0].moves, (2, 3))
            self.assertNotIn("scripted", [r[0] for r in rows])

    def test_watchdog_ignores_unrelated_panes(self):
        pane = SimpleNamespace(returncode=0, stdout="1 unrelated")
        with (
            patch.object(manage.subprocess, "run", return_value=pane),
            patch.object(manage.os, "killpg") as kill,
        ):
            manage.recover_stalled("ppo", time.time())
            kill.assert_not_called()

    def test_watchdog_requires_stale_progress_and_an_old_trainer(self):
        pane = SimpleNamespace(returncode=0, stdout="555 trainer")
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(manage, "STORE", Path(d)),
            patch.object(manage, "RUNTIME_STORE", Path(d)),
            patch.object(manage.subprocess, "run", return_value=pane),
            patch.object(manage.subprocess, "check_output", return_value="10") as age,
            patch.object(manage.os, "getpgid", return_value=555),
            patch.object(manage.os, "killpg") as kill,
            patch.object(
                Path,
                "read_bytes",
                return_value=b"python\0-m\0fighter.league.train\0ppo\0",
            ),
        ):
            exe = manage.PYTHON.resolve()
            with patch.object(
                Path, "resolve", lambda path: manage.ROOT if path.name == "cwd" else exe
            ):
                root = Path(d)
                (root / "ppo").mkdir()
                status = root / "ppo/status.json"
                status.touch()
                now = status.stat().st_mtime
                manage.recover_stalled("ppo", now + 2000)
                age.return_value = "2001"
                manage.recover_stalled("ppo", now)
                (root / "STOP").touch()
                manage.recover_stalled("ppo", now + 2000)
                kill.assert_not_called()
                (root / "STOP").unlink()
                manage.recover_stalled("ppo", now + 2000)
                kill.assert_called_once_with(555, manage.signal.SIGTERM)
