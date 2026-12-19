import contextlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from tests.helpers import FakeVertex, local_workers, prepare_experiment
from yomi_arena.cli import run
from yomi_arena.io import digest, read, rows, save, save_checkpoint, write_rows
from yomi_arena.prepare import PREPARED_FILES, validate_samples
from yomi_arena.publish import publish


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.service = FakeVertex()

    def interrupt_after_submission(self):
        path = prepare_experiment(self.base)
        with patch.object(self.service, "state", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            run(path, factory=self.service.connect, poll_seconds=0)
        return path

    def test_whole_job_failure_blocks_publication_then_resumes(self):
        path = prepare_experiment(self.base, judges=("judge1", "judge2"))
        work = path.with_suffix("")
        self.service.terminal = "JOB_STATE_FAILED"
        self.service.visible_ids = set()
        with self.assertRaisesRegex(ValueError, "JOB_STATE_FAILED"):
            run(path, factory=self.service.connect, poll_seconds=0)
        self.assertFalse((work / "completed.json").exists())
        self.assertFalse((work / "summary.json").exists())
        with self.assertRaisesRegex(ValueError, "完了"):
            publish(path)
        self.assertEqual(len(self.service.jobs), 2)
        self.service.terminal = "JOB_STATE_SUCCEEDED"
        self.service.visible_ids = None
        run(path, factory=self.service.connect, poll_seconds=0)
        self.assertTrue((work / "completed.json").exists())
        self.assertEqual(sum(r["reason"] == "judged" for r in rows(work / "results.jsonl")), 36)

    def test_resume_preserves_seed_and_requires_the_same_evaluation(self):
        path = self.base / "run.toml"
        path.write_text('[judging]\nmodels=["model"]\n[arena]\nreaders=["sudachi-small","sudachi-core"]\n')
        with local_workers():
            run(path, prepare_only=True)
        work = path.with_suffix("")
        seed = read(work / "experiment.json")["settings"]["arena"]["seed"]
        plan = read(work / "rounds/001/cards.json")
        self.assertEqual(plan["seed"], seed)
        run(path, prepare_only=True)
        config = '[judging]\nmodels=["model"]\n[arena]\nreaders=["sudachi-core","sudachi-small"]\n'
        path.write_text(config + f'seed={seed}\ncard_size=50\n[workers]\ntimeout_seconds=60\n')
        run(path, prepare_only=True)
        self.assertEqual(read(work / "rounds/001/cards.json"), plan)
        with patch("yomi_arena.cli.version", return_value="changed"), self.assertRaisesRegex(ValueError, "区間抽出"):
            run(path, factory=lambda *_: self.fail("辞書の変更後に審判を呼び出した"))
        for change in (f"seed={seed + 1}", "max_rounds=11"):
            path.write_text(config + change)
            with self.assertRaisesRegex(ValueError, "評価設定"):
                run(path, prepare_only=True)

    def test_incompatible_prepared_round_stops_before_submission(self):
        path = self.base / "two.toml"
        path.write_text('[arena]\nreaders=["sudachi-small","sudachi-core"]\ncard_size=2\nmax_rounds=2\n'
                        '[judging]\nmodels=["model"]\n')

        def first_round_only(cloud, judging):
            if self.service.jobs:
                raise KeyboardInterrupt
            return self.service.connect(cloud, judging)

        with local_workers(), self.assertRaises(KeyboardInterrupt):
            run(path, factory=first_round_only, poll_seconds=0)
        second = path.with_suffix("") / "rounds/002"
        env = read(second / "environment.json")
        env["readers"]["sudachi-core"]["packages"] = {"sudachipy": "changed"}
        save(second / "environment.json", env)
        save_checkpoint(second, "prepared.json", PREPARED_FILES)
        with self.assertRaisesRegex(ValueError, "sudachi-core: packages"):
            run(path, factory=lambda *_: self.fail("環境が違うラウンドを送信"))

    def test_saved_target_blocks_rebuilding_a_missing_prepared_checkpoint(self):
        path = self.interrupt_after_submission()
        folder = path.with_suffix("") / "rounds/001"
        (folder / "prepared.json").unlink()
        job, = self.service.jobs
        (folder / "jobs" / f"{job}.json").unlink()
        with self.assertRaisesRegex(ValueError, "prepared.json"):
            run(path, prepare_only=True)
        self.assertFalse((folder / "prepared.json").exists())

    def test_missing_round_identity_does_not_resubmit_job(self):
        path = self.interrupt_after_submission()
        file = path.with_suffix("") / "experiment.json"
        state = file.read_bytes()
        file.unlink()
        with self.assertRaisesRegex(ValueError, "experiment.json"):
            run(path, factory=lambda *_: self.fail("lost round identity"))
        save(file, {**json.loads(state), "token": "another-round"})
        with self.assertRaisesRegex(ValueError, "実行ID"):
            run(path, factory=lambda *_: self.fail("wrong round identity"))
        file.write_bytes(state)
        run(path, factory=self.service.connect, poll_seconds=0)
        self.assertEqual(len(self.service.jobs), 1)

    def test_changed_plan_during_batch_cannot_reach_export(self):
        path = prepare_experiment(self.base)
        work = path.with_suffix("")
        file = work / "rounds/001/cards.json"
        original = file.read_bytes()

        def change_plan(job):
            plan = read(file)
            plan["seed"] += 1
            save(file, plan)
            return "JOB_STATE_SUCCEEDED", ""

        with patch.object(self.service, "state", side_effect=change_plan), self.assertRaisesRegex(ValueError, "cards.json"):
            run(path, factory=self.service.connect, poll_seconds=0)
        self.assertFalse((work / "results.zip").is_file())
        file.write_bytes(original)
        run(path, factory=self.service.connect, poll_seconds=0)
        self.assertEqual(len(self.service.jobs), 1)

    def test_resume_after_editing_sampling_description_and_prompt(self):
        with patch.dict("yomi_arena.cli.SAMPLING", extraction="抽出方法の初稿"):
            path = prepare_experiment(self.base)
        prompt = "各区間の読みを判定してください。"
        self.service.lose_receipt = True
        with patch("yomi_arena.judge.PROMPT", prompt), self.assertRaises(ConnectionError):
            run(path, factory=self.service.connect, poll_seconds=0)
        run(path, factory=self.service.connect, poll_seconds=0)
        job, = self.service.jobs
        with zipfile.ZipFile(path.with_suffix("") / "results.zip") as z:
            manifest = json.loads(z.read("manifest.json"))
        self.assertEqual(manifest["judge_prompt"], prompt)
        self.assertEqual(manifest["extraction"], "抽出方法の初稿")
        _, sent = next(iter(self.service.inputs[job].values()))
        self.assertEqual(sent["request"]["systemInstruction"]["parts"][0]["text"], prompt)
        self.assertEqual(sent["request"]["generationConfig"], manifest["generation_config"])

    def test_retry_after_losing_receipt_does_not_repeat_paid_answers(self):
        path = prepare_experiment(self.base)
        self.service.visible_ids = {2}
        for state in ("JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"):
            self.service.terminal = state
            with self.assertRaisesRegex(ValueError, "未判定"):
                run(path, factory=self.service.connect, poll_seconds=0)
        self.service.lose_receipt = True
        self.service.visible_ids = None
        self.service.terminal = "JOB_STATE_SUCCEEDED"
        with self.assertRaises(ConnectionError):
            run(path, factory=self.service.connect, poll_seconds=0)
        run(path, factory=self.service.connect, poll_seconds=0)
        first, retry, last = self.service.inputs.values()
        self.assertIn(2, first)
        self.assertEqual(set(retry), set(first) - {2})
        self.assertEqual(set(last), set(retry))
        self.assertEqual(len(self.service.jobs), 3)

    def test_prepared_readings_cannot_hide_invalid_raw_or_mismatched_kana(self):
        cfg = prepare_experiment(self.base)
        source = cfg.with_suffix("") / "rounds/001"
        cases = rows(source / "cases.jsonl")
        prediction = next(iter(cases[0]["predictions"].values()))
        for raw, message in (("レイ含", "未変換の漢字"), ("ベツ", "正規化の結果")):
            with self.subTest(raw=raw):
                prediction["raw"] = raw
                write_rows(source / "cases.jsonl", cases)
                save_checkpoint(source, "prepared.json", PREPARED_FILES)
                with self.assertRaisesRegex(ValueError, message):
                    run(cfg, factory=lambda *_: self.fail("不正な読みで審判を呼び出した"))
                self.assertFalse((source / "scored.json").exists())

    def test_invalid_samples_are_rejected(self):
        card = dict(card_id="open-001", division="open", readers=["a", "b"])
        plan = dict(cards=[card], card_size=1)
        text = "木" * 20
        sample = dict(card, id=1, doc_id="doc", shard="s", row_group=0, row_in_group=0, source_url="url",
                      start=0, end=len(text), text=text, sha256=digest(text.encode()))
        validate_samples([sample], plan, [])
        for field, value in (("id", True), ("id", 2), ("shard", " "), ("row_in_group", -1),
                             ("source_url", ""), ("start", False)):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                validate_samples([{**sample, field: value}], plan, [])
        for text, error in (("木" * 19, "20〜256字"), ("木" * 19 + "\0", "NUL")):
            row = dict(sample, text=text, end=len(text), sha256=digest(text.encode()))
            with self.assertRaisesRegex(ValueError, error):
                validate_samples([row], plan, [])

    def test_changed_cases_block_reuse_of_submitted_job(self):
        path = self.interrupt_after_submission()
        work = path.with_suffix("")
        cases = rows(work / "rounds/001/cases.jsonl")
        next(c["order"] for c in cases if c["order"]).reverse()
        write_rows(work / "rounds/001/cases.jsonl", cases)
        with self.assertRaisesRegex(ValueError, "cases.jsonl"):
            run(path, factory=lambda *_: self.fail("unexpected Vertex call"))
        self.assertEqual(len(self.service.jobs), 1)

    def test_saved_answers_require_the_same_prepared_cases(self):
        path = prepare_experiment(self.base, judges=("judge1", "judge2"))
        work = path.with_suffix("")
        folder = work / "rounds/001"
        with patch("yomi_arena.cli.score", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            run(path, factory=self.service.connect, poll_seconds=0)
        original = (folder / "cases.jsonl").read_bytes()
        cases = rows(folder / "cases.jsonl")
        next(c["order"] for c in cases if c["order"]).reverse()
        write_rows(folder / "cases.jsonl", cases)
        save_checkpoint(folder, "prepared.json", PREPARED_FILES)
        with self.assertRaisesRegex(ValueError, "cases.jsonl"):
            run(path, factory=lambda *_: self.fail("保存済みの回答を別の準備データに使用"))
        self.assertFalse((folder / "scored.json").exists())
        (folder / "cases.jsonl").write_bytes(original)
        save_checkpoint(folder, "prepared.json", PREPARED_FILES)
        run(path, factory=lambda *_: self.fail("回答はすべて保存済み"))
        self.assertEqual(sum(r["reason"] == "judged" for r in rows(work / "results.jsonl")), 36)
