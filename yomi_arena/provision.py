"""参加構成ごとに専用の Python 環境を用意し、同じセットアップ内容なら再利用する。"""
import fcntl
import hashlib
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

from .readers import reader_module


class Installation:
    def __init__(self, uv, cache, tmp, pip_installs):
        self.cache = cache
        self.venv = cache / "venv"
        self.python = self.venv / "bin/python"
        self.tmp = tmp
        self.pip_command = (uv, "pip", "install", "--python", self.python)
        self.pip_installs = pip_installs

    def pip(self, *, env=None):
        for args in self.pip_installs:
            subprocess.run([*self.pip_command, *args], check=True, env=env)

    def sync(self, directory):
        # 上流の uv.lock と指定の Python に対応する uv で専用環境を作る。
        env = dict(os.environ, UV_PROJECT_ENVIRONMENT=str(self.venv),
                   UV_PYTHON_INSTALL_DIR=str(self.cache / "python"), UV_PYTHON_BIN_DIR=str(self.cache / "bin"))
        env.pop("VIRTUAL_ENV", None)
        subprocess.run(["uv", "tool", "run", "--from", "uv==0.14.0", "uv", "sync", "--frozen",
                        "--no-dev", "--project", self.cache / directory], env=env, check=True)

    def native_build_env(self):
        subprocess.run([*self.pip_command, "ninja"], check=True)
        return dict(os.environ, PATH=str(self.venv / "bin") + os.pathsep + os.environ["PATH"],
                    CMAKE_GENERATOR="Ninja", CMAKE_POLICY_VERSION_MINIMUM="3.5")

    def unpack(self, asset):
        url, expected = asset
        archive = self.tmp / "download"
        checksum = hashlib.sha256()
        with urlopen(Request(url, headers={"User-Agent": "yomi-arena"}), timeout=120) as response, archive.open("wb") as out:
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                out.write(chunk)
                checksum.update(chunk)
        if checksum.hexdigest() != expected:
            raise ValueError(f"ダウンロードの SHA-256 不一致: {url}")
        with tarfile.open(archive) as bundle:
            bundle.extractall(self.tmp, filter="data")

    def install_archive(self, asset, directory):
        dest = self.cache / directory
        if not dest.is_dir():
            self.unpack(asset)
            (self.tmp / directory).rename(dest)


def install_reader(module, cache, pip_installs):
    uv = shutil.which("uv")
    if not uv:
        raise ValueError("worker の自動セットアップには uv が必要です")
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        setup = Installation(uv, cache, Path(tmp), pip_installs)
        project = getattr(module, "UV_PROJECT", None)
        if project is not None:
            setup.install_archive(project, module.DIRECTORY)
            setup.sync(module.DIRECTORY)
        else:
            subprocess.run([uv, "venv", "--no-project", "--allow-existing", "--python", "3.12", setup.venv], check=True)
        if hasattr(module, "install"):
            module.install(setup)
        elif project is None:
            setup.pip()


def envs_dir(config_dir):
    for start in (config_dir.resolve(), Path.cwd(), Path(__file__).resolve().parents[1]):
        for root in (start, *start.parents):
            if (root / "pyproject.toml").is_file() and (root / "yomi_arena/provision.py").is_file():
                return root / "envs"
    return config_dir.resolve() / "envs"


def prepare_reader(name, base):
    module = reader_module(name)
    pip_installs = getattr(module, "PIP_INSTALLS", (module.PACKAGES,))
    recipe = repr(module.VERSION if hasattr(module, "UV_PROJECT") else pip_installs).encode()
    cache = envs_dir(base) / f"{name}-{hashlib.sha256(recipe).hexdigest()[:12]}"
    python = cache / "venv/bin/python"
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ready = cache / "ready"
        if not (ready.exists() and python.is_file()):
            ready.unlink(missing_ok=True)
            print(f"{name} の実行環境を準備: {cache}", flush=True)
            try:
                install_reader(module, cache, pip_installs)
                ready.touch()
            except (subprocess.CalledProcessError, OSError) as exc:
                raise RuntimeError(f"{name} のセットアップに失敗: {exc}") from exc
    return python
