import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.helpers import FakeVertex, answers_json
from yomi_arena.io import read, save, save_checkpoint, write_rows
from yomi_arena.judge import judge_settings
from yomi_arena.vertex import Vertex, judge_batches


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.service = FakeVertex()
        self.cases = [dict(id=i, text=f"原文{i}", division="open", judge="model", reason="pending", order=["x", "y"],
                           readings=[dict(id=1, start=0, end=2, A="ヒト", B="ジン")]) for i in (1, 2)]

    def judge(self):
        write_rows(self.base / "cases.jsonl", self.cases)
        save_checkpoint(self.base, "prepared.json", ("cases.jsonl",))
        answers, _ = judge_batches(self.base, self.cases, {}, judge_settings({}), "token", self.service.connect, 0)
        return answers

    def test_identical_readings_need_no_cloud_connection(self):
        answers, usage = judge_batches(self.base, [{"reason": "identical"}], {}, {}, "token",
                                       factory=lambda *_: self.fail("予期しない接続"))
        self.assertEqual((answers, usage), ({}, {}))

    def test_gap_in_one_judges_records_stops_all_submissions(self):
        self.cases.append({**self.cases[0], "id": 3, "text": "別の審判の原文", "judge": "another"})
        self.service.terminal = "JOB_STATE_CANCELLED"
        for idx in (1, 2):
            self.service.visible_ids = {idx}
            with self.assertRaisesRegex(ValueError, "未判定"):
                self.judge()

        first = next(label for label, inputs in self.service.inputs.items() if len(inputs) == 2)
        file = self.base / "jobs" / f"{first}.json"
        backup = file.rename(self.base / "backup.json")
        with patch.object(self.service, "lookup", side_effect=AssertionError("欠番の確認前に Vertex に接続")):
            with self.assertRaises(ValueError) as stopped:
                self.judge()
        self.assertIn(file.name, str(stopped.exception))

        backup.rename(file)
        self.service.visible_ids = None
        self.service.terminal = "JOB_STATE_SUCCEEDED"
        self.assertEqual(len(self.judge()), 3)
        self.assertEqual(list(self.service.inputs[self.service.jobs[-1]]), [3])

    def test_quota_rejection_can_be_submitted_again(self):
        class Rejected(Exception):
            code = 429
        with patch.object(self.service, "submit", side_effect=Rejected()) as rejected, self.assertRaisesRegex(ValueError, "429"):
            self.judge()
        self.assertFalse(self.service.inputs)
        answers, _ = judge_batches(self.base, self.cases, {"gcs_uri": "gs://other"}, judge_settings({}), "token", self.service.connect, 0)
        self.assertIn("verdicts", answers[1])
        self.assertEqual(self.service.jobs, [rejected.call_args.args[0]])

    def test_only_the_row_with_swapped_readings_is_retried(self):
        outputs = self.service.outputs

        def swapped_first(label):
            for i, row in enumerate(outputs(label)):
                if label.endswith("-1") and i == 0:
                    part = row["request"]["contents"][0]["parts"][0]
                    data = json.loads(part["text"])
                    reading, = data["readings"]
                    reading["A"], reading["B"] = reading["B"], reading["A"]
                    part["text"] = json.dumps(data)
                    row["response"]["candidates"][0]["content"]["parts"][0]["text"] = answers_json(row, "B")
                yield row

        with patch.object(self.service, "outputs", swapped_first), self.assertRaisesRegex(ValueError, "id=1.*読み"):
            self.judge()
        answers = self.judge()
        self.assertEqual(answers[1]["verdicts"], ["A"])
        self.assertEqual([list(batch) for batch in self.service.inputs.values()], [[1, 2], [1]])

    def test_only_service_errors_and_duplicate_answers_are_retried(self):
        self.cases.extend({**self.cases[0], "id": i, "text": f"原文{i}"} for i in (3, 4))
        self.service.terminal = "JOB_STATE_PARTIALLY_SUCCEEDED"
        outputs = self.service.outputs

        def partial(label):
            valid, failed, duplicate, _ = outputs(label)
            yield {**valid, "status": {"code": 0}}
            yield {**failed, "status": {"code": 14, "message": "service unavailable"}}
            yield duplicate
            reply = {"finishReason": "STOP", "content": {"parts": [{"text": answers_json(duplicate, "B")}]}}
            yield {**duplicate, "response": {"candidates": [reply]}}

        with patch.object(self.service, "outputs", partial), self.assertRaisesRegex(ValueError, "service unavailable"):
            self.judge()
        answers = self.judge()
        self.assertEqual([list(batch) for batch in self.service.inputs.values()], [[1, 2, 3, 4], [2, 3]])
        self.assertEqual(answers[4], {"unjudged": "missing response"})
        self.assertTrue(all(answers[i]["verdicts"] == ["A"] for i in (1, 2, 3)))

    def test_filtered_and_truncated_answers_survive_restart_while_another_judge_finishes(self):
        self.cases.append({**self.cases[0], "id": 3, "text": "原文3", "judge": "other"})
        outputs = self.service.outputs

        def partial(label):
            for idx, row in zip(self.service.inputs[label], outputs(label), strict=True):
                if idx == 1:
                    row["response"] = {"promptFeedback": {"blockReason": "SAFETY"}}
                elif idx == 2:
                    row["response"]["candidates"][0]["finishReason"] = "MAX_TOKENS"
                yield row

        with patch.object(self.service, "outputs", partial), patch.object(
            self.service, "state", side_effect=[("JOB_STATE_PARTIALLY_SUCCEEDED", ""), KeyboardInterrupt]
        ), self.assertRaises(KeyboardInterrupt):
            self.judge()
        answers = self.judge()
        self.assertEqual(answers[1], {"unjudged": "SAFETY"})
        self.assertEqual(answers[2], {"unjudged": "finishReason: MAX_TOKENS"})
        self.assertEqual(answers[3]["verdicts"], ["A"])
        self.assertEqual(len(self.service.jobs), 2)

    def test_incomplete_job_history_cannot_redirect_a_batch(self):
        with patch.object(self.service, "state", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.judge()
        job, = self.service.jobs
        folder = self.base / "jobs"
        for file in (folder / "target.json", folder / f"{job}.json"):
            original = file.read_bytes()
            file.unlink()
            with self.subTest(file=file.name), self.assertRaisesRegex(ValueError, "target.json"):
                judge_batches(self.base, self.cases, {"gcs_uri": "gs://other"}, judge_settings({}), "token", factory=lambda *_: self.fail("予期しない接続"))
            file.write_bytes(original)
        receipt = folder / f"{job}.json"
        save(receipt, {"job": job})
        with self.assertRaisesRegex(ValueError, "原文ID"):
            self.judge()
        self.assertEqual(read(receipt), {"job": job})
        receipt.unlink()
        self.assertEqual(set(self.judge()), {1, 2})
        self.assertEqual(self.service.jobs, [job])

    def test_extra_unidentifiable_vertex_record_stops_even_when_every_case_has_a_verdict(self):
        valid_outputs = self.service.outputs

        def corrupted(label):
            yield from valid_outputs(label)
            yield {"request": {}}

        with patch.object(self.service, "outputs", corrupted), self.assertRaisesRegex(ValueError, "原文を特定"):
            self.judge()
        self.assertEqual(len(self.service.jobs), 1)
        self.assertEqual(set(self.judge()), {1, 2})
        self.assertEqual(len(self.service.jobs), 1)

    def test_missing_entire_batch_output_waits_for_explicit_rerun(self):
        self.service.visible_ids = set()
        with self.assertRaisesRegex(ValueError, "未判定 2 件"):
            self.judge()
        self.assertEqual(len(self.service.jobs), 1)
        self.service.visible_ids = None
        self.assertIn("verdicts", self.judge()[2])
        self.assertEqual(len(self.service.jobs), 2)


class VertexSdkTests(unittest.TestCase):
    def setUp(self):
        from google.cloud import storage

        client = self.enterContext(patch.object(storage, "Client")).return_value
        client.bucket.return_value.name = "bucket"
        self.blob = client.bucket.return_value.blob.return_value
        self.cfg = {"project": "demo", "location": "global", "gcs_uri": "gs://bucket/arena"}
        self.case = dict(text="人", readings=[dict(id=1, start=0, end=1, A="ヒト", B="ジン")])

    def test_upload_preserves_settings_and_checks_object_generation(self):
        from google.api_core.exceptions import PreconditionFailed

        settings = judge_settings({"max_output_tokens": 1024, "thinking_level": "LOW"})
        with patch("google.genai.Client"):
            service = Vertex(self.cfg, settings)
        self.blob.generation = 17
        generation = service.upload("test", [self.case])
        upload = self.blob.upload_from_string.call_args
        self.assertEqual(upload.kwargs["if_generation_match"], 0)
        config = json.loads(upload.args[0])["request"]["generationConfig"]
        self.assertEqual(config["maxOutputTokens"], 1024)
        self.assertEqual(config["thinkingConfig"], {"thinkingLevel": "LOW"})
        self.blob.upload_from_string.side_effect = PreconditionFailed("object already exists")
        with self.assertRaisesRegex(ValueError, "入力は既に"):
            service.upload("test", [self.case])
        service.discard_input("test", generation)
        self.blob.delete.assert_called_once_with(if_generation_match=17)

    def test_real_sdk_request_via_local_transport(self):
        import httpx
        from google import genai
        from google.oauth2.credentials import Credentials

        job_name = "projects/demo/locations/global/batchPredictionJobs/42"
        obj = {"name": job_name, "displayName": "test", "state": "JOB_STATE_SUCCEEDED"}

        def handle(req):
            if req.method == "POST":
                body = json.loads(req.content)
                self.assertEqual(body["inputConfig"]["gcsSource"]["uris"], ["gs://bucket/arena/test/input.jsonl"])
                self.assertEqual(body["outputConfig"]["gcsDestination"]["outputUriPrefix"], "gs://bucket/arena/test/out/")
                self.assertEqual(body["displayName"], "test")
                obj.update(inputConfig=body["inputConfig"], outputConfig=body["outputConfig"])
                return httpx.Response(200, json=obj)
            if req.url.path.endswith("batchPredictionJobs"):
                self.assertIn("test", req.url.params["filter"])
                return httpx.Response(200, json={"batchPredictionJobs": [obj]})
            self.assertTrue(req.url.path.endswith("/42"))
            return httpx.Response(200, json=obj)

        http = httpx.Client(transport=httpx.MockTransport(handle))
        client = genai.Client(vertexai=True, project="demo", location="global", credentials=Credentials("offline-test"),
                              http_options={"httpx_client": http})
        self.addCleanup(client.close)
        with patch.object(genai, "Client", return_value=client):
            service = Vertex(self.cfg, judge_settings({}))
        self.blob.download_as_bytes.return_value = service.input_jsonl([self.case]).encode()
        self.assertEqual(service.submit("test", "gemini-3.8-flash"), job_name)
        self.assertEqual(service.state(job_name), ("JOB_STATE_SUCCEEDED", ""))
        self.assertEqual(service.lookup("test", [self.case]), job_name)
        with self.assertRaisesRegex(ValueError, "採点対象"):
            service.lookup("test", [dict(self.case, text="別")])
        obj["outputConfig"]["gcsDestination"]["outputUriPrefix"] = "gs://other/test/out/"
        with self.assertRaisesRegex(ValueError, "入出力先"):
            service.lookup("test", [self.case])
