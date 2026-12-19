import os
import re
import subprocess
from contextlib import contextmanager

from ._kana import expand_printed_forms, unread_char, unread_surface
from ._mecab import dictionary_files


def install_dictionary(setup, user_csv=None):
    # 追加辞書を作る場合も、pyopenjtalk が標準辞書を自動取得する。
    env = os.environ.copy()
    env.pop("OPEN_JTALK_DICT_DIR", None)
    cmd = [setup.python, "-I", "-c"]
    if user_csv is None:
        cmd.append("import pyopenjtalk; pyopenjtalk._lazy_init()")
    else:
        cmd.extend(["import pyopenjtalk, sys; pyopenjtalk.mecab_dict_index(sys.argv[1], 'default.dic')", user_csv])
    subprocess.run(cmd, cwd=setup.cache, env=env, check=True)


def load_frontend(args):
    import pyopenjtalk

    args.assets = dictionary_files(os.fsdecode(pyopenjtalk.OPEN_JTALK_DICT_DIR))
    # Open JTalk の辞書には「㎗」にデシリットルという読みがある。
    return lambda text, **kwargs: pyopenjtalk.run_frontend(expand_printed_forms(text, keep="㎗"), **kwargs)


def standard_frontend(args):
    os.environ.pop("OPEN_JTALK_DICT_DIR", None)
    analyze = load_frontend(args)
    return lambda text: analyze(re.sub(r"\r\n|[\r\n\u0085\u2028\u2029]", " ", text))


@contextmanager
def initialize_plus():
    # pyopenjtalk-plus は import 時に辞書を選ぶ。同梱辞書を使う。
    os.environ.pop("OPEN_JTALK_DICT_DIR", None)
    import onnxruntime

    # plus は「何」のモデルを import 時に、tsqyomi を load_model 時に生成する。
    # セッション設定を渡す引数がないため、この初期化中だけ待機方法を指定する。
    session = onnxruntime.InferenceSession
    original_init = session.__init__

    def passive_init(self, path_or_bytes, sess_options=None, *args, **kwargs):
        if sess_options is None:
            sess_options = onnxruntime.SessionOptions()
        sess_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        original_init(self, path_or_bytes, sess_options, *args, **kwargs)

    session.__init__ = passive_init
    try:
        yield
    finally:
        session.__init__ = original_init


def plus_reader(args, *, tsqyomi_cache=None):
    with initialize_plus():
        frontend = load_frontend(args)
        if tsqyomi_cache is not None:
            from pyopenjtalk import tsqyomi
            tsqyomi.load_model(cache_dir=tsqyomi_cache, onnx_providers=["CPUExecutionProvider"])
    return lambda text: join_readings(frontend(text, use_tsqyomi=tsqyomi_cache is not None), args)


def counter_reading(read, pron):
    # NJD は「一本」の「イッ」「ポン」のような助数詞による音変化を pron に反映する。
    kana = pron.replace("’", "")
    if kana in ("", "*"):
        return read
    if "ー" not in kana:
        return kana
    # 「一票」のピョーは、長音の位置だけ辞書読みのヒョウに従ってピョウとする。
    if len(kana) == len(read) and all(r in "アイウエオー" for p, r in zip(kana, read) if p == "ー"):
        return "".join(r if p == "ー" else p for p, r in zip(kana, read))
    return read


def njd_reading(surface, read, pron, group1, group2, args):
    if group1 == "数" or group2 == "助数詞":
        read = counter_reading(read, pron)
    if read in {"", "*"}:
        return unread_surface(surface, args)
    # Open JTalk は読めない文字にも句読点と同じ「、」を返す。
    if read == "、" and any(map(unread_char, surface)):
        args.omitted.append(surface)
    return read


def join_readings(nodes, args):
    return "".join(njd_reading(node["string"], node["read"], node["pron"], node["pos_group1"], node["pos_group2"], args)
                   for node in nodes)
