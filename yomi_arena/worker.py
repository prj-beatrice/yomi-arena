import json
import math
import os
import select
import signal
import subprocess
import time
import unicodedata
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from .io import atomic, digest, dump, read, rows, save
from .provision import prepare_reader
from .readers._kana import is_han, normalize_input, normalized, unread_char


WORKER_DIR = Path(__file__).parent


def reply(process, timeout):
    deadline = time.monotonic() + timeout
    line = bytearray()
    # ワーカーは起動時も各リクエストにも、JSON を1行ずつ返す。
    while not line.endswith(b"\n"):
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([process.stdout], [], [], remaining)[0]:
            raise TimeoutError(f"timeout ({timeout:g} s)")
        chunk = os.read(process.stdout.fileno(), 65536)
        if not chunk:
            raise EOFError(f"worker exited ({process.poll()})")
        line.extend(chunk)
    return json.loads(line)


def stop(process):
    # 解析器が起動した子プロセスも、次の原文に持ち越さない。
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()
    process.stdin.close()
    process.stdout.close()


def prediction_result(row, name, sample):
    try:
        if "error" in row:
            raise ValueError(f"ワーカーのエラー: {row['error']}")
        raw = row["raw"]
        if not isinstance(raw, str):
            raise ValueError("読み raw には文字列が必要です")
        for key in ("ms", "cpu_ms"):
            value = row[key]
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} には0以上の有限な処理時間が必要です")
        kana = normalized(raw)
        omitted = row.get("omitted", [])
        if not isinstance(omitted, list) or not all(isinstance(s, str) and any(map(unread_char, s)) for s in omitted):
            raise ValueError("omitted には読み落とした語の配列が必要です")
        if not kana:
            def kanji_counts(text):
                return Counter(unicodedata.normalize("NFC", c) for c in normalize_input(text) if is_han(c))
            if kanji_counts(sample["text"]) - kanji_counts("".join(omitted)):
                raise ValueError("漢字を含む原文の読みが空です")
        result = {"raw": raw, "normalized": kana, "ms": row["ms"], "cpu_ms": row["cpu_ms"]}
        if omitted:
            result["omitted"] = omitted
        return result
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} (id={sample['id']}, 原文={sample['text']!r}): {exc}") from exc


def check_environment(name, actual, expected):
    if expected is not None:
        for key in ("python", "packages", "asset_sha256"):
            if key not in actual or actual[key] != expected.get(key):
                raise ValueError(f"{name}: {key} が保存済みの実行環境と異なります。実行環境を元に戻してください")


def load_predictions(name, output, samples):
    predictions = []
    for sample, row in zip(samples, rows(output), strict=True):
        if (type(row["id"]) is not int or row["id"] != sample["id"]
                or row.get("source_sha256") != sample["sha256"]):
            raise ValueError(f"{name}: 読みの id または原文のハッシュが一致しません (id={sample['id']})")
        predictions.append(prediction_result(row, name, sample))
    return predictions


@contextmanager
def reader_process(name, cfg, base):
    python = prepare_reader(name, base)
    cmd = [python, "-u", "-m", "readers", name, str(cfg["timeout_seconds"])]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    env.pop("PYTHONPATH", None)
    process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0,
                               cwd=WORKER_DIR, env=env, start_new_session=True)
    try:
        try:
            metadata = reply(process, cfg["startup_seconds"])
        except (EOFError, TimeoutError, ValueError) as exc:
            raise ValueError(f"{name} の初期化失敗: {exc}") from exc
        yield process, metadata
    finally:
        stop(process)


def run_reader(name, cfg, base, work, samples, expected=None):
    output = work / f"{name}.jsonl"
    env_file = work / f"{name}.env.json"
    if output.is_file():
        saved = read(env_file)
        predictions = load_predictions(name, output, samples)
        if expected is None:
            # 初回ラウンドの途中再開では、保存済みの環境を現在のワーカーと照合する。
            with reader_process(name, cfg, base) as (_, current):
                check_environment(name, current, saved)
        else:
            check_environment(name, saved, expected)
        return predictions, saved

    predictions = []
    timeout = cfg["timeout_seconds"]
    with reader_process(name, cfg, base) as (process, metadata):
        check_environment(name, metadata, expected)
        metadata["timeout_seconds"] = timeout
        with atomic(output) as f:
            for sample in samples:
                try:
                    process.stdin.write((dump(sample["text"]) + "\n").encode("utf-8"))
                    row = reply(process, timeout)
                except (TimeoutError, EOFError, BrokenPipeError, ValueError) as exc:
                    raise ValueError(f"{name} (id={sample['id']}, 原文={sample['text']!r}): {exc}") from exc
                predictions.append(prediction_result(row, name, sample))
                print(dump({**row, "id": sample["id"], "source_sha256": digest(sample["text"].encode())}), file=f)
            save(env_file, metadata)
    return predictions, metadata
