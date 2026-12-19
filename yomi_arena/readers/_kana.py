"""原文の表記と、採点に使う読み仮名を整える。"""
import re
import unicodedata
from itertools import groupby


FULLWIDTH_ASCII = {code: code + 0xFEE0 for code in range(ord("!"), ord("~") + 1)}
HALF_KANA = re.compile(r"[｡-ﾟ]+")
KANA_READING = re.compile(r"[ァ-ヺㇰ-ㇿ][\u3099\u309a]?|ー")
ITERATION = re.compile(r"([ァ-ヺ])([ゝゞヽヾ])(?![ゝゞヽヾ])")
# 括弧の中が仮名の注記なら踊り字を読む。ヽ(^o^) や ヽ(ツ)ノ の腕は読まない。
FACE_ARM = re.compile(r"[ヽヾ][(（](?:$|[^ァ-ヺー]|[ァ-ヺー][)）][ノ/／])")
KANA_VOICING = re.compile(r"([ぁ-ゖゝァ-ヺヽｦ-ﾝ])([\u3099\u309a゛゜ﾞﾟ])")
COMBINING_MARKS = str.maketrans("゛゜ﾞﾟ", "\u3099\u309a\u3099\u309a")
KANGXI_RADICAL = re.compile(r"[⼀-⿕]")
VARIANT = re.compile(r"(.)[\ufe00-\ufe0f\U000e0100-\U000e01ef]")


def is_han(c):
    return unicodedata.name(c, "").startswith(("CJK UNIFIED IDEOGRAPH", "CJK COMPATIBILITY IDEOGRAPH"))


def is_supplementary_kana(c):
    return ord(c) > 0xFFFF and unicodedata.name(c, "").startswith(("HIRAGANA LETTER ", "KATAKANA LETTER ", "HENTAIGANA LETTER "))


def unread_char(c):
    return is_han(c) or c in "々〆〇〻" or is_supplementary_kana(c)


def unread_surface(surface, args, *, artwork=False):
    # 辞書の読み欄が空、または解析器が原文をそのまま返したと確認できた箇所だけで使う。
    if any(map(unread_char, surface)):
        if not artwork and any(map(is_supplementary_kana, surface)):
            return omit_copied_chars(surface, surface, args)
        args.omitted.append(surface)
        return " "
    # 省いた位置を空白にし、前後の仮名と踊り字がつながるのを防ぐ。
    return " " if artwork else surface


def dictionary_kana(surface, reading, args):
    # 読み欄に明記された補助平面の仮名は、原字と同じでも出力検査に渡す。
    if reading in (None, "", "*") or (reading == surface and not any(map(is_supplementary_kana, surface))):
        return unread_surface(surface, args)
    return reading


def omit_copied_chars(surface, reading, args):
    """部分的に読めた語では、表記から複写された未変換文字だけを記録する。"""
    parts = []
    offset = 0
    for unknown, group in groupby(reading, unread_char):
        span = "".join(group)
        if unknown:
            start = surface.find(span, offset)
            if start < 0:
                raise ValueError(f"読みの未変換文字 {span!r} が表記 {surface!r} と対応しません")
            offset = start + len(span)
            args.omitted.append(span)
            parts.append(" ")
        else:
            parts.append(span)
    return "".join(parts)


def expand_printed_forms(text, *, keep=""):
    def expand(c):
        if "㈠" <= c <= "㉃":
            return unicodedata.normalize("NFKC", c).replace("(", "（").replace(")", "）")
        if c not in keep and (c == "℡" or unicodedata.decomposition(c).startswith("<square>")):
            return unicodedata.normalize("NFKC", c)
        return c
    return "".join(map(expand, text))


def expand_iteration(match):
    kana, mark = match.groups()
    base = unicodedata.normalize("NFD", kana)[0]
    if base in "ァィゥェォッャュョヮヵヶ" or FACE_ARM.match(match.string, match.start(2)):
        return match[0]
    repeated = base if mark in "ゝヽ" else unicodedata.normalize("NFC", base + "\u3099")
    return kana + repeated if len(repeated) == 1 else match[0]


def compose_voicing(match):
    kana, mark = match.groups()
    composed = unicodedata.normalize("NFC", unicodedata.normalize("NFKC", kana) + mark.translate(COMBINING_MARKS))
    return composed if len(composed) == 1 else match[0]


def normalized(raw):
    for i, char in enumerate(raw):
        if is_supplementary_kana(char):
            raise ValueError(f"読みに補助平面の仮名 {char!r} が含まれています (出力位置 {i})")
        if unread_char(char):
            raise ValueError(f"読みに未変換の漢字 {char!r} が残っています（出力位置 {i}: {raw[max(0, i-8):i+9]!r}）")
    s = HALF_KANA.sub(lambda m: unicodedata.normalize("NFKC", m[0]), raw)
    katakana = "".join(chr(ord(c) + 96) if "ぁ" <= c <= "ゖ" else c for c in s)
    katakana = katakana.translate(COMBINING_MARKS).replace("ゟ", "ヨリ").replace("ヿ", "コト")
    katakana = unicodedata.normalize("NFC", katakana)
    # 句読点などを取り除く前に、踊り字がどの仮名を繰り返すかを確定する。
    katakana = ITERATION.sub(expand_iteration, katakana)
    return "".join(KANA_READING.findall(katakana))


def normalize_input(text):
    # 「平⽇」の部首字形と「葛󠄀飾」の異体字指定が辞書の語を分断するのを防ぐ。
    text = KANGXI_RADICAL.sub(lambda m: unicodedata.normalize("NFKC", m[0]), text)
    text = VARIANT.sub(lambda m: m[1] if is_han(m[1]) else m[0], text)
    return KANA_VOICING.sub(compose_voicing, text)
