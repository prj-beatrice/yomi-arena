import math
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

from ._kana import FULLWIDTH_ASCII, dictionary_kana, omit_copied_chars, unread_char

PACKAGES = ("rhoknp",)
PIP_INSTALLS = (("rhoknp", "cmake<4"),)
LABEL = "JUMAN++"
JUMANPP = ("https://github.com/ku-nlp/jumanpp/releases/download/v2.0.0-rc4/jumanpp-2.0.0-rc4.tar.xz",
           "ab2cb499306b1f7cbc3812155ee4c720357e01b408bc2200eebce16c8d9bf32f")


def install(setup):
    build_env = setup.native_build_env()
    setup.pip(env=build_env)
    setup.unpack(JUMANPP)
    env, tmp = setup.venv, setup.tmp
    src, build = tmp / "jumanpp-2.0.0-rc4", tmp / "build"
    cmake = env / "bin/cmake"
    subprocess.run([cmake, "-S", src, "-B", build, "-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={env}/bin/ninja",
                    "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_INSTALL_PREFIX={env}",
                    "-DJPP_ENABLE_TESTS=OFF", "-DJPP_USE_PROTOBUF=OFF"], check=True, env=build_env, cwd=tmp)
    subprocess.run([cmake, "--build", build, "--target", "jumanpp_v2", "--parallel", "4"], check=True, env=build_env, cwd=tmp)
    subprocess.run([cmake, "--install", build], check=True, env=build_env, cwd=tmp)


def executable():
    return str(Path(sys.executable).with_name("jumanpp"))


def native_versions(args):
    output = subprocess.check_output([executable(), "--version"], text=True)
    return {"JUMAN++": output.strip().removeprefix("Juman++ Version: ")}


def morpheme_reading(m, args):
    reading = m.reading
    if any(map(unread_char, reading)):
        head, _, kana = (m.canon or "").partition("/")
        # 代表表記は基本形の読み。「来る」には使えるが「来て」には使えない。
        if (reading == m.text == m.lemma and head in (m.text, kana)
                and re.fullmatch(r"[ぁ-ゖァ-ヺー]+", kana)):
            return kana
        # 「ぴり辛な」は語尾を除いて辞書の読み「ぴり辛だ」と照合する。
        stem = re.sub(r"[ぁ-ゖ]+$", "", reading)
        if (reading in (m.text, m.lemma) or "読み不明" in m.semantics
                or stem in kana):
            return omit_copied_chars(m.text, reading, args)
    return dictionary_kana(m.text, reading, args)


def reader(args):
    from rhoknp import Jumanpp

    analyzer = Jumanpp(executable=executable())
    # rhoknp は秒数を整数で受け取る。端数は切り上げ、ワーカー側の制限時間を優先する。
    timeout = math.ceil(args.timeout_seconds)

    def read(text):
        # 辞書には「Ｃ＋＋」や「ＡＢＣマート」のような全角表記が登録されている。
        text = text.translate(FULLWIDTH_ASCII)
        text = re.sub(r"[｡-ﾟ]+", lambda m: unicodedata.normalize("NFKC", m[0]), text)
        # JUMAN++ は1行ずつ受け取る。文末記号がすでに語を区切るので、直後の改行は除く。
        text = re.sub(r"(?<=[。！？])[\r\n\u0085\u2028\u2029]+", "", text)
        text = re.sub(r"\s+", "　", text)
        sentence = analyzer.apply_to_sentence(text, timeout=timeout)
        return "".join(morpheme_reading(m, args) for m in sentence.morphemes)

    return read
