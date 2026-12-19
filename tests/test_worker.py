import io
import os
import select
import subprocess
import sys
import tempfile
import unittest
import venv
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from yomi_arena.io import digest, rows
from yomi_arena.provision import envs_dir, prepare_reader
from yomi_arena.readers import yomikata_unidic
from yomi_arena.readers.__main__ import worker_cpu_clock
from yomi_arena.readers._warmup import WARMUP_TEXTS
from yomi_arena.worker import run_reader, stop


class WorkerTests(unittest.TestCase):
    def test_worker_uses_its_managed_library_and_dictionary(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            venv.EnvBuilder(symlinks=True).create(base / "venv")
            site = next((base / "venv/lib").glob("python*/site-packages"))
            metadata = site / "pyopenjtalk-1.dist-info"
            metadata.mkdir()
            (metadata / "METADATA").write_text("Name: pyopenjtalk\nVersion: 1\n")
            (site / "pyopenjtalk.py").write_text(
                'import os\n'
                'assert "OPEN_JTALK_DICT_DIR" not in os.environ\n'
                'OPEN_JTALK_DICT_DIR = os.fsencode(os.path.dirname(__file__))\n'
                f'warmup = iter({WARMUP_TEXTS!r})\n'
                'def run_frontend(text):\n'
                '    assert text == next(warmup, "雨")\n'
                '    return [dict(read="アメ", string=text, pron="アメ", pos_group1="*", pos_group2="*")]\n'
            )
            (site / "sys.dic").write_bytes(b"open-jtalk")
            config = {"timeout_seconds": 5, "startup_seconds": 5}
            text = "雨"
            samples = [dict(id=1, text=text)]
            (base / "pyopenjtalk.py").write_text("raise RuntimeError('外部の PYTHONPATH を使用')")
            with (patch.dict(os.environ, {"PYTHONPATH": str(base), "OPEN_JTALK_DICT_DIR": "/external"}),
                  patch("yomi_arena.worker.prepare_reader", return_value=base / "venv/bin/python")):
                run_reader("pyopenjtalk", config, base, base, samples)
            result, = rows(base / "pyopenjtalk.jsonl")
            self.assertEqual(result["raw"], "アメ")
            self.assertGreater(result["cpu_ms"], 0)
            self.assertEqual(result["source_sha256"], digest(text.encode()))
            metadata, = rows(base / "pyopenjtalk.env.json")
            self.assertEqual(metadata["asset_sha256"]["dic/sys.dic"], digest(b"open-jtalk"))
            self.assertTrue(metadata["code_sha256"])

    def test_cached_readings_require_matching_text_and_environment(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        name = "sudachi-core"
        sample = dict(id=1, text="雨", sha256=digest("雨".encode()))
        env = dict(python="3.12", packages={"sudachipy": "1"}, asset_sha256={"sys.dic": "original"})
        cfg = {"timeout_seconds": 30}

        def generate(expected=None):
            return run_reader(name, cfg, work, work, [sample], expected)

        process = SimpleNamespace(stdin=io.BytesIO())
        with patch("yomi_arena.worker.reader_process", return_value=nullcontext((process, env.copy()))), \
                patch("yomi_arena.worker.reply", return_value=dict(raw="アメ", ms=1, cpu_ms=1)):
            with self.assertRaisesRegex(ValueError, "asset_sha256"):
                generate(dict(env, asset_sha256={}))
            self.assertFalse((work / f"{name}.jsonl").exists())
            saved = generate()

        # 初回の途中再開では現在の環境と、次のラウンドでは初回の記録と照合する。
        current = dict(env, packages={"sudachipy": "2"})
        with patch("yomi_arena.worker.reader_process", return_value=nullcontext((None, current))):
            with self.assertRaisesRegex(ValueError, "packages"):
                generate()
        with patch("yomi_arena.worker.reader_process", return_value=nullcontext((None, dict(env, cpu="別の CPU")))):
            self.assertEqual(generate(), saved)
        with patch("yomi_arena.worker.reader_process", side_effect=AssertionError("保存済みの構成を起動")):
            self.assertEqual(generate(env), saved)
            with self.assertRaisesRegex(ValueError, "asset_sha256"):
                generate(dict(env, asset_sha256={}))
            with self.assertRaisesRegex(ValueError, "ハッシュ"):
                run_reader(name, cfg, work, work, [dict(sample, sha256="another-source")], env)

    def test_worker_failures_leave_no_partial_predictions(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("yomi_arena.worker.prepare_reader", return_value=sys.executable))
        self.enterContext(patch("yomi_arena.worker.WORKER_DIR", base))
        (base / "readers.py").write_text("""
import json, os, sys, time
mode = sys.argv[1]
if mode == "init":
    sys.exit(2)
print("{}", flush=True)
for i, line in enumerate(sys.stdin):
    if mode == "pipe":
        os.close(0)
    if i == 1 and mode == "partial":
        print('{"raw":', end="", flush=True)
        time.sleep(5)
    if i == 1 and mode == "crash":
        sys.exit(1)
    print(json.dumps({"raw": json.loads(line), "ms": 1, "cpu_ms": 1}), flush=True)
    if mode == "pipe":
        break
""")
        config = {"startup_seconds": 5, "timeout_seconds": 0.2}
        for mode, error in (("init", "初期化失敗"), ("pipe", "id=1"), ("partial", "id=1.*timeout"),
                            ("crash", "id=1.*exited"), ("invalid", "id=1.*未変換")):
            samples = [dict(id=0, text="ア"), dict(id=1, text="漢字" if mode == "invalid" else "イ")]
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, error):
                run_reader(mode, config, base, base, samples)
            self.assertFalse((base / f"{mode}.jsonl").exists())

    def test_stopping_a_worker_also_stops_its_analyzer(self):
        analyzer = 'import time; print("ready", flush=True); time.sleep(5)'
        worker = 'import subprocess, sys; subprocess.run([sys.executable, "-c", sys.argv[1]])'
        process = subprocess.Popen([sys.executable, "-c", worker, analyzer], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, start_new_session=True)
        with os.fdopen(os.dup(process.stdout.fileno()), "rb") as output:
            try:
                self.assertEqual(output.readline(), b"ready\n")
            finally:
                stop(process)
            self.assertTrue(select.select([output], [], [], 2)[0])
            self.assertEqual(output.read(), b"")

    def test_worker_cpu_time_includes_a_running_analyzer(self):
        analyzer = """
import sys, time
for line in sys.stdin:
    start = time.process_time()
    while time.process_time() - start < 0.03:
        pass
    print("done", flush=True)
"""
        with subprocess.Popen([sys.executable, "-c", analyzer], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
            clock = worker_cpu_clock()
            start = clock()
            child.stdin.write(b"read\n")
            child.stdin.flush()
            self.assertEqual(child.stdout.readline(), b"done\n")
            self.assertGreaterEqual(clock() - start, 30_000_000)


class ProvisionTests(unittest.TestCase):
    def test_yomikata_dependencies_determine_its_environment(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with (patch("yomi_arena.provision.envs_dir", return_value=root),
              patch("yomi_arena.provision.shutil.which", return_value="uv"),
              patch("yomi_arena.provision.subprocess.run") as run,
              patch("yomi_arena.provision.Installation.install_archive") as archive):
            python = prepare_reader("yomikata-unidic", root)
            archive.assert_called_once_with(yomikata_unidic.YOMIKATA, yomikata_unidic.MODEL_DIR)
            changed = (*yomikata_unidic.PIP_INSTALLS, ("extra-package",))
            with patch.object(yomikata_unidic, "PIP_INSTALLS", changed):
                self.assertNotEqual(prepare_reader("yomikata-unidic", root), python)
            self.assertTrue(any("extra-package" in call.args[0] for call in run.call_args_list))

    def test_failed_install_is_retried_and_success_is_reused(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("yomi_arena.provision.envs_dir", return_value=root))
        name = "sudachi-small"

        installs = []

        def uv(command, **kwargs):
            if command[1] == "venv":
                python = command[-1] / "bin/python"
                python.parent.mkdir(parents=True, exist_ok=True)
                python.touch()
            else:
                self.assertIn("sudachidict-small", command)
                installs.append(command)
                if len(installs) == 1:
                    raise subprocess.CalledProcessError(1, command)

        with (patch("yomi_arena.provision.shutil.which", return_value="uv"),
              patch("yomi_arena.provision.subprocess.run", side_effect=uv)):
            with self.assertRaisesRegex(RuntimeError, name):
                prepare_reader(name, root)
            python = prepare_reader(name, root)
            self.assertTrue(python.is_file())
            self.assertEqual(prepare_reader(name, root), python)
            self.assertEqual(len(installs), 2)
            python.unlink()
            self.assertTrue(prepare_reader(name, root).is_file())

    def test_installed_wheel_finds_checkout_from_config_or_working_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            project = base / "checkout"
            (project / "yomi_arena").mkdir(parents=True)
            (project / "yomi_arena/provision.py").touch()
            (project / "pyproject.toml").touch()
            config_dir = project / "runs"
            config_dir.mkdir()
            installed = base / "site-packages/yomi_arena/provision.py"
            with patch("yomi_arena.provision.__file__", str(installed)), patch.object(Path, "cwd", return_value=base):
                self.assertEqual(envs_dir(config_dir), project / "envs")
                self.assertEqual(envs_dir(base), base / "envs")
            with patch("yomi_arena.provision.__file__", str(installed)), patch.object(Path, "cwd", return_value=project):
                self.assertEqual(envs_dir(base), project / "envs")
