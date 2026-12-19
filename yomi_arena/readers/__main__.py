"""各構成の Python 環境で読みを生成し、標準ライブラリだけで1行ずつ JSON を送受信する。"""
import hashlib
import json
import os
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

from . import WorkerArgs, reader_module
from ._kana import normalize_input, normalized
from ._warmup import WARMUP_TEXTS


def reader(module, args: WorkerArgs):
    convert = module.reader(args)

    def read(text):
        args.omitted.clear()
        return convert(normalize_input(text))
    return read


def environment(module, args: WorkerArgs):
    # 各ワーカーは1構成専用。その構成が実際に読み込んだ共通処理も記録する。
    root = Path(__file__).parents[1]
    package = module.__package__
    sources = {Path(m.__file__) for name, m in tuple(sys.modules.items())
               if name == package or name.startswith(package + ".")}
    sources.add(Path(__file__))
    code_hashes = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sources)}
    packages = module.native_versions(args) if hasattr(module, "native_versions") else {}
    packages.update({name: version(name) for name in module.PACKAGES})
    hashes = {}
    for key, path in sorted(args.assets.items()):
        with path.open("rb") as f:
            hashes[key] = hashlib.file_digest(f, "sha256").hexdigest()
    cpu = next((line.partition(":")[2].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.machine())
    return {"cpu": cpu, "platform": platform.platform(), "python": sys.version.split()[0],
            "packages": packages, "asset_sha256": hashes, "code_sha256": code_hashes}


def worker_cpu_clock():
    # 初期化時に起動した常駐解析器 (JUMAN++) は、親の process_time_ns に含まれない。
    children = Path("/proc/thread-self/children").read_text().split()
    if not children:
        return time.process_time_ns
    # Linux のプロセス CPU クロック ID は PID のビット反転と CPUCLOCK_SCHED (2) で表す。
    child_clocks = [(~int(pid) << 3) | 2 for pid in children]
    return lambda: time.process_time_ns() + sum(map(time.clock_gettime_ns, child_clocks))


def main():
    # ライブラリの標準出力が応答に混ざらないよう、応答用のファイル記述子を確保する。
    reply = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    name, timeout = sys.argv[1:]
    module = reader_module(name)
    args = WorkerArgs(cache=Path(sys.prefix).parent, timeout_seconds=float(timeout))
    convert = reader(module, args)
    metadata = environment(module, args)
    for text in WARMUP_TEXTS:
        normalized(convert(text))
    print(json.dumps(metadata), file=reply, flush=True)
    cpu_time_ns = worker_cpu_clock()
    for line in sys.stdin:
        text = json.loads(line)
        try:
            cpu_start = cpu_time_ns()
            start = time.perf_counter_ns()
            raw = convert(text)
            ms = (time.perf_counter_ns() - start) / 1e6
            cpu_ms = (cpu_time_ns() - cpu_start) / 1e6
            row = dict(raw=raw, ms=ms, cpu_ms=cpu_ms)
            if args.omitted:
                row["omitted"] = args.omitted
        except Exception as exc:
            print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), file=reply, flush=True)
            return 1
        print(json.dumps(row), file=reply, flush=True)


if __name__ == "__main__":
    sys.exit(main())
