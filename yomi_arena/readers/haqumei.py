import os

from ._kana import expand_printed_forms, omit_copied_chars, unread_char
from ._pyopenjtalk import njd_reading

PACKAGES = ("haqumei",)
LABEL = "Haqumei"


def reader(args):
    os.environ["XDG_CACHE_HOME"] = str(args.cache.parent / ".cache")
    from haqumei import Haqumei, UnicodeNormalization

    analyzer = Haqumei(normalize_unicode=UnicodeNormalization.Nfc, revert_long_vowels=True, revert_yotsugana=True)

    def read(text):
        nodes, morphs = analyzer.run_frontend_detailed(expand_printed_forms(text, keep="㎗"))
        parts = []
        for node in nodes:
            reading = njd_reading(node.string, node.read, node.pron, node.pos_group1, node.pos_group2, args)
            # 文脈規則が「等」をトーに決めると read にも発音が入る。元の辞書候補はナドの場合もある。
            if node.string == "等" and reading == "トー":
                reading = "トウ"
            elif any(map(unread_char, reading)):
                # 未知語を部分的に変換した場合、辞書読みのない形態素から複写された文字だけを記録する。
                fields = [m.feature.split(",") for m in morphs if m.surface == node.string]
                if fields and all(len(f) <= 8 or f[8] in {"", "*"} for f in fields):
                    reading = omit_copied_chars(node.string, reading, args)
            parts.append(reading)
        return "".join(parts)

    return read
