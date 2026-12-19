import fcntl
import os
import subprocess
import sys
from pathlib import Path

from ._mecab import dictionary_files
from ._pyopenjtalk import initialize_plus, join_readings

LABEL = "AivisSpeech Engine"
VERSION = "1.3.1"
DIRECTORY = f"AivisSpeech-Engine-{VERSION}"
UV_PROJECT = (f"https://codeload.github.com/Aivis-Project/AivisSpeech-Engine/tar.gz/refs/tags/{VERSION}",
              "ed2eaba13db0eb4581c875db59cfe8189347e37af8d26d0cf18a7b34b5e2cdd9")
PACKAGES = ("style-bert-vits2", "pyopenjtalk-plus", "sudachipy", "sudachidict-core", "tokenizers")


def install(setup):
    # 初回のモデル取得はワーカーの起動タイムアウトに含めない。
    subprocess.run([setup.python, "-m", "readers.aivisspeech_engine"], cwd=Path(__file__).parents[1], check=True)


def native_versions(args):
    import onnxruntime

    return {LABEL: VERSION, "onnxruntime": onnxruntime.__version__}


@initialize_plus()
def load_engine(cache):
    os.environ.update(XDG_DATA_HOME=str(cache / "data"), HF_HOME=str(cache / "hf"))
    sys.path.insert(0, str(cache / DIRECTORY))
    from pyopenjtalk import tsqyomi
    from voicevox_engine.tts_pipeline.style_bert_vits2_tts_engine import StyleBertVITS2TTSEngine

    engine = StyleBertVITS2TTSEngine(aivm_manager=None, bert_model_cache_dir=cache / "models")
    if not tsqyomi.is_model_loaded():
        raise RuntimeError("AivisSpeech Engine が tsqyomi を読み込めませんでした")
    return engine


def reader(args):
    os.environ["HF_HUB_OFFLINE"] = "1"
    engine = load_engine(args.cache)
    import pyopenjtalk
    from voicevox_engine.user_dict.user_dict_manager import DEFAULT_DICT_DIR_PATH, UserDictionary

    # 内蔵辞書は Engine 本体の辞書管理を通して読み込む。
    shared = list(DEFAULT_DICT_DIR_PATH.glob("**/*.dic"))
    if len(shared) != 38:
        raise RuntimeError("AivisSpeech Engine の内蔵辞書が揃っていません")
    user_dict = args.cache / "user_dict.json"
    # 初期化時に同じディレクトリ内の辞書用一時ファイルが削除される。
    with (args.cache / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        UserDictionary(user_dict_path=user_dict)
    args.assets = dictionary_files(os.fsdecode(pyopenjtalk.OPEN_JTALK_DICT_DIR))
    args.assets[user_dict.name] = user_dict
    args.assets.update({f"shared/{p.name}": p for p in shared})
    models = args.cache / "models"
    args.assets.update({str(p.relative_to(models)): p for p in models.glob("*/snapshots/*/**/*") if p.is_file()})

    # Engine の出力は発音表記なので、解析時に一度だけ生成される読み仮名を取得する。
    frontend = pyopenjtalk.run_frontend

    def read(text):
        readings = []

        def capture(*a, **kw):
            nodes = frontend(*a, **kw)
            readings.append(join_readings(nodes, args))
            return nodes

        pyopenjtalk.run_frontend = capture
        try:
            engine.create_accent_phrases(text, 0, True)
        finally:
            pyopenjtalk.run_frontend = frontend
        result, = readings
        return result

    return read


if __name__ == "__main__":
    os.environ.update(HF_HUB_DISABLE_XET="1", HF_HUB_DOWNLOAD_TIMEOUT="180")
    load_engine(Path(sys.prefix).parent)
