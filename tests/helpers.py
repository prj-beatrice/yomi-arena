import json
from contextlib import contextmanager
from unittest.mock import patch

from yomi_arena.cli import run
from yomi_arena.io import digest
from yomi_arena.judge import request


INITIAL_READERS = ("fugashi-ipadic", "sudachi-core", "pyopenjtalk-plus", "pyopenjtalk-plus-tsqyomi")


def answers_json(sent, verdict):
    readings = json.loads(sent["request"]["contents"][0]["parts"][0]["text"])["readings"]
    return json.dumps([{"id": r["id"], "verdict": verdict} for r in readings])


class FakeVertex:
    def __init__(self):
        self.inputs = {}
        self.jobs = []
        self.lose_receipt = False
        self.terminal = "JOB_STATE_SUCCEEDED"
        self.visible_ids = None

    def connect(self, cloud, judging):
        self.judging = judging
        return self

    def batch_inputs(self, batch):
        return {row["id"]: (row, request(row, self.judging)) for row in batch}

    def upload(self, label, batch):
        if label in self.inputs:
            raise AssertionError("既存の入力を上書き")
        self.inputs[label] = self.batch_inputs(batch)

    def discard_input(self, label, generation):
        del self.inputs[label]

    def submit(self, label, model):
        if label in self.jobs:
            raise AssertionError("duplicate job")
        self.jobs.append(label)
        if self.lose_receipt:
            self.lose_receipt = False
            raise ConnectionError("lost receipt")
        return label

    def state(self, job):
        return self.terminal, "test"

    def lookup(self, label, cases):
        if label not in self.jobs:
            return None
        if self.inputs[label] != self.batch_inputs(cases):
            raise ValueError("送信した入力が異なります")
        return label

    def outputs(self, label):
        for row, sent in self.inputs[label].values():
            if self.visible_ids is None or row["id"] in self.visible_ids:
                value = answers_json(sent, "A")
                reply = {"finishReason": "STOP", "content": {"parts": [{"text": value}]}}
                yield {**sent, "response": {"candidates": [reply]}}


@contextmanager
def local_workers():
    def draw(totals, seed, docs, texts):
        samples = []
        for division, count in totals.items():
            for i in range(count):
                idx = len(docs) + len(samples)
                text = f"この文章では「{chr(0x4e00 + idx)}」の読み方を取り上げます。"
                linked = division == "open" and i == 0
                if linked:
                    text += "https://example.org/"
                samples.append(dict(division=division, doc_id=f"doc-{idx}", text=text, sha256=digest(text.encode()),
                                    source_url=f"https://example.org/{idx}", has_url=linked,
                                    shard="test.parquet", row_group=0, row_in_group=idx,
                                    start=0, end=len(text)))
        return samples

    def reader(name, cfg, base, dest, samples, expected):
        predictions = []
        for s in samples:
            kana = "レイ" if s["id"] % 4 == 1 or name == s["readers"][0] else "タメシ"
            predictions.append(dict(raw=kana, normalized=kana, ms=1.0, cpu_ms=2.0))
        metadata = {"cpu": "テスト用CPU", "platform": "Linux", "python": "3.12",
                    "packages": {"test-reader": "1.2.3"}, "asset_sha256": {}, "code_sha256": {},
                    "timeout_seconds": cfg["timeout_seconds"]}
        return predictions, metadata

    with patch("yomi_arena.prepare.draw_samples", draw), patch("yomi_arena.prepare.run_reader", reader):
        yield


def prepare_experiment(base, judges=("model",)):
    path = base / "round.toml"
    path.write_text(f'[arena]\nreaders={json.dumps(INITIAL_READERS)}\nseed=20261206\ncard_size=4\nmax_rounds=1\n'
                    f'[judging]\nmodels={json.dumps(judges)}\n')
    with local_workers():
        run(path, prepare_only=True)
    return path
