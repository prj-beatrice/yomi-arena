import sys
from types import SimpleNamespace

from ._pyopenjtalk import install_dictionary, join_readings, standard_frontend

LABEL = "VOICEVOX ENGINE"
VERSION = "0.26.2"
DIRECTORY = f"voicevox_engine-{VERSION}"
UV_PROJECT = (f"https://codeload.github.com/VOICEVOX/voicevox_engine/tar.gz/refs/tags/{VERSION}",
              "d6f3978c77a12bc1dc48ff9fe492a4e7b39a2dbf649ed443c6a6785373af7511")
PACKAGES = ("pyopenjtalk", "kanalizer")


def install(setup):
    install_dictionary(setup, f"{DIRECTORY}/resources/default.csv")


def native_versions(args):
    return {LABEL: VERSION}


def reader(args):
    analyze = standard_frontend(args)
    sys.path.insert(0, str(args.cache / DIRECTORY))
    import pyopenjtalk
    from voicevox_engine.tts_pipeline import njd_feature_processor as processor

    args.assets["default.dic"] = args.cache / "default.dic"
    pyopenjtalk.update_global_jtalk_with_user_dict(str(args.assets["default.dic"]))
    # 英単語の読みを補正した後、音素ラベルに変換する直前の読み仮名を取り出す。
    processor.pyopenjtalk = SimpleNamespace(run_frontend=analyze, make_label=lambda nodes: nodes)

    def read(text):
        nodes = processor.text_to_full_context_labels(text, enable_katakana_english=True)
        return join_readings(nodes, args)

    return read
