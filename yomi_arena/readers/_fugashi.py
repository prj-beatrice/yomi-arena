import re
import unicodedata
from pathlib import Path

from ._kana import FULLWIDTH_ASCII, HALF_KANA, dictionary_kana, expand_printed_forms, unread_surface
from ._mecab import open_tagger

HALFWIDTH_ASCII = {v: k for k, v in FULLWIDTH_ASCII.items()}
WIDTH_RUN = re.compile(r"[!-~！-～]+")


def mecab_text(text):
    # 辞書の見出しに合わせて半角カナと組文字を展開する。①のような独立した見出しは保つ。
    return HALF_KANA.sub(lambda m: unicodedata.normalize("NFKC", m[0]), expand_printed_forms(text))


def ipadic_reading(token):
    fields = token.feature
    if len(fields) > 7 and fields[7] not in {"", "*"}:
        return fields[7]
    return None


def word_spans(words):
    end = 0
    for word in words:
        start = end + len(word.white_space)
        end = start + len(word.surface)
        yield start, end, word


def width_tokens(tagger, text, reading, wide, narrow):
    # 元の表記で引けた語を残し、読みのない英数字・記号の幅を同じ向きにそろえて文ごと引き直す。
    text = mecab_text(text)
    current = text
    words = tagger(text)
    for width in (wide, narrow):
        if text.translate(width) == text:
            continue
        chars = list(current)
        for match in WIDTH_RUN.finditer(text):
            span = match[0]
            variant = span.translate(width)
            # 記号だけの並びを半角に戻すと、辞書で引けていた顔文字が分かれることがある。
            if variant != span and (width is wide or any(c.isalnum() for c in span)):
                chars[match.start():match.end()] = variant
        for start, end, word in word_spans(words):
            if reading(word) not in (None, "", "*", word.surface):
                chars[start:end] = word.surface
        candidate = "".join(chars)
        if candidate != current:
            words = tagger(candidate)
            current = candidate
    return words


def unidic_versions(args):
    marker = Path(args.dic) / "version"
    return {"UniDic dictionary": marker.read_text(encoding="utf-8").strip()} if marker.is_file() else {}


def unidic_tagger(args):
    import fugashi

    tagger = open_tagger(args, fugashi.Tagger)
    return lambda text: width_tokens(tagger, text, lambda w: w.feature.kana, FULLWIDTH_ASCII, HALFWIDTH_ASCII)


def read_unidic_tokens(tagger, text, args):
    parts = []
    for word in tagger(text):
        parts.append(word.white_space)
        feature = word.feature
        if feature.kana in (None, "", "*") and feature.pos1 == "補助記号" and feature.pos2 == "ＡＡ":
            parts.append(unread_surface(word.surface, args, artwork=True))
        else:
            parts.append(dictionary_kana(word.surface, feature.kana, args))
    return "".join(parts)


def unidic_reader(args):
    tagger = unidic_tagger(args)
    return lambda text: read_unidic_tokens(tagger, text, args)
