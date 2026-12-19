import re
import string

from ._fugashi import ipadic_reading, width_tokens
from ._kana import FULLWIDTH_ASCII, dictionary_kana
from ._mecab import open_tagger

PACKAGES = ("fugashi", "ipadic")
LABEL = "Fugashi (IPADIC)"
# IPADIC に読みのある記号も全角にする。URL のドットなど、未知語の区切りは保つ。
IPADIC_WIDTH = {ord(c): FULLWIDTH_ASCII[ord(c)] for c in string.ascii_letters + string.digits + "$%&+@"}
IPADIC_NARROW = {v: k for k, v in IPADIC_WIDTH.items()}


def reader(args):
    import fugashi
    from ipadic import DICDIR

    args.dic = DICDIR
    tagger = open_tagger(args, fugashi.GenericTagger)

    def read(text):
        words = width_tokens(tagger, text, ipadic_reading, IPADIC_WIDTH, IPADIC_NARROW)
        # 同じ解析器で辞書を引き直すと、直前の解析で得たノードは参照できなくなる。
        tokens = [(token.white_space, token.surface, ipadic_reading(token)) for token in words]
        parts = []
        for space, surface, reading in tokens:
            if not reading and len(tokens) > 1 and re.fullmatch(r"[a-zA-Z0-9Ａ-Ｚａ-ｚ０-９]+", surface):
                reading = "".join(ipadic_reading(part) or part.surface for part in tagger(surface.translate(IPADIC_WIDTH)))
            parts.append(space + dictionary_kana(surface, reading, args))
        return "".join(parts)

    return read
