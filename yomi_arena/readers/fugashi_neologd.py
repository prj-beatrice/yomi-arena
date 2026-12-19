import re
import shutil
import subprocess
import unicodedata
from itertools import accumulate

from ._fugashi import HALFWIDTH_ASCII, ipadic_reading
from ._kana import FULLWIDTH_ASCII, dictionary_kana, is_han, unread_surface
from ._mecab import open_tagger

PACKAGES = ("fugashi",)
LABEL = "Fugashi (NEologd)"
DICTIONARY = "neologd"
NEOLOGD_VERSION = "0.0.7-20200820"
NEOLOGD = (f"https://lindera.dev/mecab-ipadic-neologd-{NEOLOGD_VERSION}.tar.gz",
           "d55c02c204932858b179050554276a33364a9deffe15380ce7ac53edeb6a8ea2")
NARROW = HALFWIDTH_ASCII | str.maketrans("￥￠￡￦", "¥¢£₩")


def install(setup):
    setup.pip()
    dest = setup.cache / DICTIONARY
    if dest.is_dir():
        return
    setup.unpack(NEOLOGD)
    python, tmp = setup.python, setup.tmp
    src = tmp / f"mecab-ipadic-neologd-{NEOLOGD_VERSION}"
    output = tmp / "compiled"
    output.mkdir()
    subprocess.run([python, "-I", "-c", "from fugashi import build_dictionary; "
                    "build_dictionary('mecab-dict-index -d . -o ../compiled -f utf-8 -t utf-8')"],
                   cwd=src, check=True, stdout=subprocess.DEVNULL)
    shutil.copyfile(src / "dicrc", output / "dicrc")
    subprocess.run([python, "-I", "-c", "import fugashi; fugashi.GenericTagger('-r /dev/null -d .')"],
                   cwd=output, check=True)
    (output / "yomi-arena-version").write_text(NEOLOGD_VERSION + "\n")
    output.rename(dest)


def native_versions(args):
    return {"mecab-ipadic-NEologd": (args.dic / "yomi-arena-version").read_text().strip()}


def reader(args):
    import fugashi

    args.dic = args.cache / DICTIONARY
    tagger = open_tagger(args, fugashi.GenericTagger)

    def is_face(token):
        return token.feature[0] == "記号" and ipadic_reading(token) == "カオモジ"

    def expression(match):
        # 「（笑）」のように、全角括弧で顔文字として登録された見出しを半角化で分解しない。
        word = match[1]
        if any(map(is_han, word)):
            wide = f"（{word}）"
            nodes = tagger(wide)
            if len(nodes) == 1 and nodes[0].surface == wide and is_face(nodes[0]):
                return wide
        return match[0]

    def entries(text):
        return [(w.white_space, w.surface, ipadic_reading(w), is_face(w)) for w in tagger(text)]

    def spelling(surface, reading):
        # ™ のように原字に読みがある記号を保ち、未知の単位や「…。」のような約物は展開する。
        if reading not in (None, surface) and any(unicodedata.category(c)[0] != "P" for c in surface):
            return surface.translate(NARROW)
        return unicodedata.normalize("NFKC", surface).translate(NARROW)

    def words(text):
        original = entries(text)
        forms = [space + spelling(surface, reading) for space, surface, reading, _ in original]
        query = re.sub(r"\(([^()\s]+)\)", expression, "".join(forms))
        if query == text:
            yield from original
            return

        # 原文と幅変換後の両方で区切れる位置ごとに選ぶ。「㎏」の展開も変換後の長さで照合する。
        original_ends = {end: i for i, end in enumerate(accumulate(map(len, forms)), 1)}
        alternate = entries(query)
        offset = original_start = alternate_start = 0
        lengths = (len(space) + len(surface) for space, surface, _, _ in alternate)
        for alternate_end, end in enumerate(accumulate(lengths), 1):
            if end not in original_ends:
                continue
            original_end = original_ends[end]
            group = original[original_start:original_end]
            variant = alternate[alternate_start:alternate_end]
            source = "".join(space + surface for space, surface, _, _ in group)
            # 同じ表記、幅を変える前から読めた一語、辞書がそのまま返した記号列は原文を優先する。
            _, surface, reading, _ = group[0]
            known_word = len(group) == 1 and reading not in (None, surface) and len(source) == end - offset
            literal_symbols = not any(c.isalnum() for c in source) and all(s == r for _, s, r, _ in group)
            if source == query[offset:end] or known_word or literal_symbols:
                yield from group
            else:
                yield from variant
            offset, original_start, alternate_start = end, original_end, alternate_end
        yield from original[original_start:]

    def read(text):
        parts = []
        for space, surface, reading, face in words(text):
            if face:
                reading = unread_surface(surface, args, artwork=True)
            elif not reading and surface.isascii() and (surface.isalnum() or len(surface) == 1):
                reading = "".join(ipadic_reading(t) or t.surface for t in tagger(surface.translate(FULLWIDTH_ASCII))
                                  if not is_face(t))
            parts.append(space + dictionary_kana(surface, reading, args))
        return "".join(parts)

    return read
