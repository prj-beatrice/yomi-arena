import contextlib
import html
import io
import json
import tempfile
import unittest
import zipfile
from collections import Counter
from datetime import date
from pathlib import Path
from unittest.mock import patch

from tests.helpers import INITIAL_READERS, FakeVertex, answers_json, local_workers, prepare_experiment
from yomi_arena.cli import run
from yomi_arena.config import validate_config
from yomi_arena.io import read, rows
from yomi_arena.judge import VERDICTS
from yomi_arena.sampling import REV


class ConfigTests(unittest.TestCase):
    def test_valid_and_invalid_settings(self):
        readers = ["sudachi-core", "sudachi-small"]
        cfg = {"arena": {"readers": readers}, "judging": {"models": ["first", "second"]}}
        self.assertEqual(validate_config(cfg)["arena"]["readers"], readers)
        with self.assertRaises(ValueError):
            validate_config({**cfg, "unknown_option": 1})
        for section, key, values in [
            ("arena", "readers", [["sudachi-core"], ["sudachi-core"] * 2, ["sudachi-core", "unknown"]]),
            ("arena", "min_gain", [0, float("nan"), float("inf")]),
            ("arena", "max_rounds", [0, 2.5]), ("arena", "card_size", [-1, True]), ("arena", "cards_per_round", [0]),
            ("judging", "models", [[], ["first ", "first"]]),
        ]:
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    validate_config({**cfg, section: {**cfg[section], key: value}})


class PartialResultsVertex(FakeVertex):
    """バッチごとに 1 件欠落、1 件不正な応答を混ぜ、送信と逆順で返す。"""

    def outputs(self, label):
        for i, (row, sent) in enumerate(reversed(self.inputs[label].values())):
            if i == 0:
                continue
            value = "?" if i == 1 else answers_json(sent, VERDICTS[row["id"] % len(VERDICTS)])
            reply = {"finishReason": "STOP", "content": {"parts": [{"text": value}]}}
            usage = {"promptTokenCount": 100, "cachedContentTokenCount": 20, "thoughtsTokenCount": 8,
                     "candidatesTokenCount": 2, "totalTokenCount": 110}
            yield {**sent, "response": {"candidates": [reply], "usageMetadata": usage}}


class ArenaTests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def test_two_judges_with_partial_results(self):
        cfg = prepare_experiment(self.base, judges=("one", "two"))
        work = cfg.with_suffix("")
        service = PartialResultsVertex()
        run(cfg, factory=service.connect, poll_seconds=0)
        self.assertEqual(len(service.jobs), 2)
        results = rows(work / "results.jsonl")
        self.assertEqual(Counter(r["reason"] for r in results), {"identical": 12, "judged": 32, "unjudged": 4})
        for row in results:
            if row["reason"] == "judged":
                expected = VERDICTS[row["id"] % len(VERDICTS)]
                self.assertEqual({r["verdict"] for r in row["readings"]}, {expected})
                a, b = row["order"]
                self.assertEqual(row["winner"], {"A": a, "B": b}.get(expected))
            elif row["reason"] == "unjudged":
                self.assertTrue(row["judge_error"])
                self.assertIsNone(row["winner"])

        with zipfile.ZipFile(work / "results.zip") as z:
            usage = json.loads(z.read("manifest.json"))["token_usage"]
        page = (work / "index.html").read_text()
        requests = Counter(r["judge"] for r in results if r["order"])
        self.assertEqual(set(usage), {"one", "two"})
        for model, count in requests.items():
            n = count - 1
            self.assertEqual(usage[model], dict(requests=count, reported=n, input=100 * n, cached=20 * n,
                                                thinking=8 * n, output=2 * n, total=110 * n))
            self.assertIn(f"{n}/{count}", page)

    def test_public_results_preserve_evaluation_data_without_private_settings(self):
        cfg = self.base / "run.toml"
        cfg.write_text(f'[arena]\nreaders={json.dumps(INITIAL_READERS)}\nseed=20261206\ncard_size=4\nmax_rounds=1\n'
                       '[judging]\nmodels=["one","two"]\nthinking_level="LOW"\n'
                       '[workers]\ntimeout_seconds=120\n'
                       '[google_cloud]\nproject="internal-project"\ngcs_uri="gs://private-bucket"\n')
        work = cfg.with_suffix("")
        with local_workers(), patch("yomi_arena.cli.git_revision", return_value="abc1234-dirty"):
            run(cfg, factory=PartialResultsVertex().connect, poll_seconds=0)
        state = read(work / "experiment.json")
        page = html.unescape((work / "index.html").read_text())
        with zipfile.ZipFile(work / "results.zip") as z:
            manifest = json.loads(z.read("manifest.json"))
            public = [json.loads(line) for line in z.read("results.jsonl").splitlines()]
            self.assertEqual(z.read("summary.json"), (work / "summary.json").read_bytes())
            self.assertIn(b"opendatacommons.org/licenses/by/1-0/", z.read("DATA-NOTICE.md"))
            plan, = json.loads(z.read("cards.json"))
            for private in ("internal-project", "gs://private-bucket", state["token"]):
                self.assertNotIn(private, page)
                for name in z.namelist():
                    self.assertNotIn(private.encode(), z.read(name), name)
        self.assertEqual(manifest["git_revision"], "abc1234-dirty")
        self.assertEqual(manifest["judging"]["models"], ["one", "two"])
        self.assertEqual(manifest["interval_packages"], state["interval_packages"])
        self.assertEqual(manifest["dataset"], "HuggingFaceFW/fineweb-2")
        self.assertTrue(manifest["source"].endswith(REV))
        self.assertEqual((manifest["min_characters"], manifest["max_characters"]), (20, 256))
        self.assertEqual(manifest["arena"]["card_size"], 4)
        readers = plan["environment"]["readers"]
        self.assertCountEqual(readers, INITIAL_READERS)
        self.assertTrue(all(info["timeout_seconds"] == 120 for info in readers.values()))
        for value in ("abc1234-dirty", "test-reader", 'thinking_level = "LOW"', "seed = 20261206", "card_size = 4"):
            self.assertIn(value, page)
        for row, local in zip(public, rows(work / "results.jsonl"), strict=True):
            self.assertNotIn("judge_error", row)
            for key in ("id", "card_id", "text", "source_url", "doc_id", "shard", "start", "end", "sha256",
                        "has_url", "predictions", "readings", "order", "winner"):
                self.assertEqual(row[key], local[key], (local["id"], key))

    def test_export_after_interruption_keeps_the_scoring_date(self):
        cfg = prepare_experiment(self.base)
        with (patch("yomi_arena.cli.date") as clock, patch("yomi_arena.cli.export", side_effect=KeyboardInterrupt),
              self.assertRaises(KeyboardInterrupt)):
            clock.today.return_value = date(2026, 12, 1)
            run(cfg, factory=FakeVertex().connect, poll_seconds=0)
        run(cfg, factory=lambda *_: self.fail("採点済みのラウンドを再送"))
        work = cfg.with_suffix("")
        with zipfile.ZipFile(work / "results.zip") as z:
            self.assertEqual(json.loads(z.read("manifest.json"))["evaluated_on"], "2026-12-01")
        self.assertIn("2026-12-01", (work / "index.html").read_text())

    def test_round_limit_and_resume_during_second_round(self):
        cfg = self.base / "run.toml"
        cfg.write_text(f'[arena]\nreaders={json.dumps(INITIAL_READERS)}\nseed=42\ncard_size=7\nmax_rounds=3\n'
                       'cards_per_round=1\n[judging]\nmodels=["fixture"]\n')
        service = FakeVertex()
        work = cfg.with_suffix("")
        with local_workers():
            with patch.object(service, "state", side_effect=[("JOB_STATE_SUCCEEDED", ""), KeyboardInterrupt]), \
                    self.assertRaises(KeyboardInterrupt):
                run(cfg, factory=service.connect, poll_seconds=0)
            self.assertFalse((work / "completed.json").exists())
            run(cfg, factory=service.connect, poll_seconds=0)
        run(cfg, factory=lambda *_: self.fail("完了済みジョブの再送"))
        self.assertEqual(len(service.jobs), 3)
        data = rows(work / "results.jsonl")
        for key in ("id", "doc_id", "text"):
            self.assertEqual(len({r[key] for r in data}), len(data))
        with zipfile.ZipFile(work / "results.zip") as z:
            meta = json.loads(z.read("manifest.json"))
            plans = json.loads(z.read("cards.json"))
            self.assertEqual(len(z.read("results.jsonl").splitlines()), len(data))
        self.assertEqual((meta["rounds"], meta["stop_reason"]), (3, "max_rounds"))
        self.assertEqual([len(p["cards"]) for p in plans], [12, 2, 2])
        self.assertEqual(Counter(r["card_id"] for r in data), {c["card_id"]: 7 for p in plans for c in p["cards"]})

    def test_only_unconverged_division_runs_and_unjudged_cases_do_not_count(self):
        cfg = self.base / "both.toml"
        cfg.write_text('[arena]\nreaders=["sudachi-core","sudachi-small"]\ncard_size=4\nmin_gain=0.3\nmax_rounds=5\n'
                       '[judging]\nmodels=["fixture"]\n')
        service = FakeVertex()

        def outputs(label):
            for row, sent in service.inputs[label].values():
                # 文字種不問はすべて引き分け、漢字・かなは完全一致の1件だけが採点済みになる。
                reply = {"finishReason": "STOP", "content": {"parts": [{"text": answers_json(sent, "AB")}]}}
                if row["division"] == "kanji":
                    reply = {"finishReason": "MAX_TOKENS"}
                yield {**sent, "response": {"candidates": [reply]}}

        with local_workers(), patch.object(service, "outputs", outputs):
            run(cfg, prepare_only=True, factory=lambda *_: self.fail("準備中に審判を呼び出した"))
            run(cfg, factory=service.connect, poll_seconds=0)
        with zipfile.ZipFile(cfg.with_suffix("") / "results.zip") as z:
            plans = json.loads(z.read("cards.json"))
            self.assertEqual([[c["division"] for c in p["cards"]] for p in plans],
                             [["open", "kanji"], ["kanji"], ["kanji"]])
            self.assertEqual(json.loads(z.read("manifest.json"))["stop_reason"], "converged")
            stats = json.loads(z.read("summary.json"))
            self.assertEqual((stats["open"]["n"], stats["kanji"]["n"]), (4, 12))
            self.assertEqual(stats["kanji"]["reasons"]["unjudged"], 9)
