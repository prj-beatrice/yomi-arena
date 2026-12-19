import json
from collections import Counter

from .io import checked_file, checked_rows, checkpoint_hashes, digest, read, rows, save, save_checkpoint, write_rows
from .judge import prepare_cases
from .matching import DIVISIONS, assign_samples
from .readers._warmup import WARMUP_TEXTS
from .sampling import MAX_CHARS, MIN_CHARS, draw_samples, kanji_class
from .vertex import has_job_history
from .worker import check_environment, prediction_result, run_reader


PREPARED_FILES = ("cards.json", "environment.json", "samples.jsonl", "cases.jsonl")


def validate_source(sample):
    if type(sample.get("id")) is not int:
        raise ValueError("原文の id には整数が必要です")
    for key in ("doc_id", "shard", "source_url"):
        if not isinstance(sample.get(key), str) or not sample[key].strip():
            raise ValueError(f"原文 {sample['id']}: {key} が必要です")
    for key in ("row_group", "row_in_group", "start", "end"):
        value = sample.get(key)
        if type(value) is not int or value < 0:
            raise ValueError(f"原文 {sample['id']}: {key} には0以上の整数が必要です")
    if not isinstance(sample.get("text"), str) or sample["end"] - sample["start"] != len(sample["text"]):
        raise ValueError(f"原文とオフセットが不整合です: {sample['id']}")
    if "\0" in sample["text"]:
        raise ValueError(f"原文 {sample['id']} に NUL 文字が含まれています")
    if sample["division"] == "kanji" and not kanji_class(sample["text"]):
        raise ValueError(f"原文 {sample['id']} が「漢字・かな」部門の条件に合いません")


def validate_samples(samples, plan, previous):
    cards = {c["card_id"]: c for c in plan["cards"]}
    samples_per_card = Counter()
    for expected_id, s in enumerate(samples, start=len(previous) + 1):
        validate_source(s)
        if s["id"] != expected_id:
            raise ValueError("原文の id が実験内の連番と一致しません")
        card = cards.get(s["card_id"])
        if not card or any(card[k] != s[k] for k in ("division", "readers")):
            raise ValueError(f"カード割当が不整合です: {s['id']}")
        text = s["text"]
        if not MIN_CHARS <= len(text) <= MAX_CHARS:
            raise ValueError(f"原文 {s['id']} は{MIN_CHARS}〜{MAX_CHARS}字である必要があります")
        if digest(text.encode()) != s["sha256"]:
            raise ValueError(f"原文 {s['id']} のハッシュが一致しません")
        samples_per_card[s["card_id"]] += 1
    for key in ("doc_id", "text"):
        current = {s[key] for s in samples}
        if len(current) != len(samples):
            raise ValueError(f"ラウンド内で {key} が重複しています")
        if not current.isdisjoint(s[key] for s in previous):
            raise ValueError(f"以前のラウンドと {key} が重複しています")
    if samples_per_card != dict.fromkeys(cards, plan["card_size"]):
        raise ValueError(f"各カードに原文が{plan['card_size']}件必要です")


def collect_samples(work, plan, previous):
    cached = (work / "samples.jsonl").exists()
    if cached:
        if read(work / "cards.json") != plan:
            raise ValueError("保存済みの対戦表が設定と一致しません")
        samples = rows(work / "samples.jsonl")
    else:
        docs = {s["doc_id"] for s in previous}
        texts = set(WARMUP_TEXTS).union(s["text"] for s in previous)
        cards_per_division = Counter(c["division"] for c in plan["cards"])
        totals = {division: n * plan["card_size"] for division, n in cards_per_division.items()}
        samples = assign_samples(plan, draw_samples(totals, plan["seed"], docs, texts), offset=len(previous))
    validate_samples(samples, plan, previous)
    if not cached:
        save(work / "cards.json", plan)
        write_rows(work / "samples.jsonl", samples)
    return samples


def generate_readings(cfg, base, work, samples, expected_readers=None):
    dest = work / "predictions"
    dest.mkdir(exist_ok=True)
    cases = [{**s, "predictions": {}} for s in samples]
    readers = {}
    for name in cfg["arena"]["readers"]:
        batch = [s for s in cases if name in s["readers"]]
        if not batch:
            continue
        expected = expected_readers[name] if expected_readers is not None else None
        predictions, metadata = run_reader(name, cfg["workers"], base, dest, batch, expected)
        for sample, prediction in zip(batch, predictions, strict=True):
            sample["predictions"][name] = prediction
        readers[name] = metadata
    save(work / "environment.json", {"readers": readers})
    return cases


def load_cases(work, hashes):
    cases = checked_rows(work, "cases.jsonl", hashes)
    for case in cases:
        validate_source(case)
        for name in case["readers"]:
            saved = case["predictions"][name]
            if prediction_result(saved, name, case)["normalized"] != saved["normalized"]:
                raise ValueError(f"{name} (id={case['id']}): 保存した読みと正規化の結果が一致しません")
    return cases


def load_round_plan(work, hashes, expected_plan, expected_readers):
    plan = json.loads(checked_file(work, "cards.json", hashes))
    if plan != expected_plan:
        raise ValueError(f"保存済みの対戦表が計画と一致しません: {work}")
    environment = json.loads(checked_file(work, "environment.json", hashes))
    if expected_readers is not None:
        for name, metadata in environment["readers"].items():
            check_environment(name, metadata, expected_readers[name])
    return {**plan, "environment": environment}


def prepare(cfg, base, work, plan, previous, expected_readers=None):
    if (work / "prepared.json").is_file():
        hashes = checkpoint_hashes(work, "prepared.json")
        load_round_plan(work, hashes, plan, expected_readers)
        checked_file(work, "samples.jsonl", hashes)
        cases = load_cases(work, hashes)
    else:
        if (work / "scored.json").exists() or has_job_history(work / "jobs"):
            raise ValueError("採点に使った prepared.json を復元してください")
        samples = collect_samples(work, plan, previous)
        candidates = generate_readings(cfg, base, work, samples, expected_readers)
        cases = prepare_cases(candidates, cfg["judging"]["models"], plan["seed"])
        write_rows(work / "cases.jsonl", cases)
        save_checkpoint(work, "prepared.json", PREPARED_FILES)
    for division in DIVISIONS:
        counts = Counter(row["reason"] for row in cases if row["division"] == division)
        if counts:
            print(f"{division}: 原文 {counts.total()} 件、一致 {counts['identical']} 件、"
                  f"審判対象 {counts['pending']} 件")
    return cases
