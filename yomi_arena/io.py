"""実験設定の読み込み、実験単位のロック、結果ファイルの読み書きを扱う。"""
import fcntl
import hashlib
import json
import os
import tempfile
import tomllib
from contextlib import contextmanager
from pathlib import Path


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


@contextmanager
def atomic(path, mode="w"):
    kwargs = {} if "b" in mode else {"encoding": "utf-8"}
    with tempfile.NamedTemporaryFile(mode, dir=path.parent, delete=False, **kwargs) as tmp:
        try:
            yield tmp
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def save(path, value):
    with atomic(path) as f:
        print(dump(value), file=f)


def write_rows(path, records):
    with atomic(path) as f:
        for row in records:
            print(dump(row), file=f)


def save_checkpoint(work, marker, files, **metadata):
    hashes = {name: digest((work / name).read_bytes()) for name in files}
    save(work / marker, {"files": hashes, **metadata})


def checkpoint_hashes(work, marker):
    checkpoint = read(work / marker)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("files"), dict):
        raise ValueError(f"ファイルのハッシュ一覧が不正です: {work / marker}")
    return checkpoint["files"]


def checked_file(work, name, hashes):
    data = (work / name).read_bytes()
    if digest(data) != hashes.get(name):
        raise ValueError(f"記録したハッシュと一致しません: {work / name}")
    return data


def checked_rows(work, name, hashes):
    return [json.loads(line) for line in checked_file(work, name, hashes).splitlines() if line.strip()]


@contextmanager
def open_experiment(config):
    config = config.absolute()
    if config.suffix != ".toml":
        raise ValueError("設定ファイルには .toml 拡張子を指定してください")
    with config.open("rb") as f:
        cfg = tomllib.load(f)
    opts = cfg.get("publish", {})
    if not isinstance(opts, dict) or opts.keys() - {"repository", "tag"} or not all(isinstance(v, str) for v in opts.values()):
        raise ValueError("[publish] に指定できるのは repository と tag (文字列) のみです")
    work = config.with_suffix("")
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"別のプロセスが実行中です: {work}") from exc
        yield cfg, work
