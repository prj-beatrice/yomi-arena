import re
import unicodedata

from ._kana import dictionary_kana, expand_printed_forms, is_supplementary_kana, normalized, unread_char, unread_surface

PACKAGES = ("pykakasi",)
VARIATION_SELECTORS = re.compile(r"[\ufe00-\ufe0f\U000e0100-\U000e01ef]")


def reader(args):
    from pykakasi import kakasi

    converter = kakasi()

    def token_reading(token):
        surface, kana = token["orig"], token["kana"]
        # 「𛅧」のように、カタカナ欄は原字のままでもひらがな欄には読みがある。
        if kana == surface and any(map(is_supplementary_kana, kana)):
            kana = token["hira"]
        return dictionary_kana(surface, kana, args)

    def read(text):
        # 漢字の末尾に異体字セレクターがあると、kakasi の辞書検索で IndexError が起きることがある。
        text = unicodedata.normalize("NFC", expand_printed_forms(VARIATION_SELECTORS.sub("", text)))
        readings = []
        while text:
            offset = 0
            for token in converter.convert(text):
                # 未知の文字に続いて、kakasi が直前の語をもう一度出力することがある。
                if not token["orig"]:
                    raise ValueError("pykakasi が表記の空のトークンを返しました")
                if not text.startswith(token["orig"], offset):
                    break
                readings.append(token_reading(token))
                offset += len(token["orig"])
            if not offset:
                char = text[0]
                single = converter.convert(char)
                if single:
                    if "".join(t["orig"] for t in single) != char:
                        raise ValueError(f"pykakasi の解析結果が原文 {char!r} に対応しません")
                    readings.extend(token_reading(t) for t in single)
                elif unread_char(char):
                    readings.append(unread_surface(char, args))
                elif normalized(char):
                    raise ValueError(f"pykakasi が仮名 {char!r} の読みを返しませんでした")
                offset = 1
            text = text[offset:]
        return "".join(readings)

    return read
