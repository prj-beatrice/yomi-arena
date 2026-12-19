import os
import subprocess

from ._pyopenjtalk import plus_reader

PACKAGES = ("pyopenjtalk-plus", "onnxruntime", "sudachipy", "sudachidict-core", "tokenizers")
PIP_INSTALLS = (("pyopenjtalk-plus[onnxruntime,tsqyomi]==0.4.1.post10",),)
LABEL = "pyopenjtalk-plus (w/ tsqyomi)"


def install(setup):
    setup.pip()
    subprocess.run([setup.python, "-I", "-c", "from pyopenjtalk import tsqyomi; import sys; "
                    "tsqyomi.load_model(cache_dir=sys.argv[1], onnx_providers=['CPUExecutionProvider'])",
                    setup.cache / "tsqyomi"], check=True)


def reader(args):
    os.environ["HF_HUB_OFFLINE"] = "1"
    cache = args.cache / "tsqyomi"
    read = plus_reader(args, tsqyomi_cache=cache)
    args.assets.update({str(p.relative_to(cache)): p for p in cache.glob("*/snapshots/*/**/*") if p.is_file()})
    return read
