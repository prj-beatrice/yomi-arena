"""原文上の語境界と両候補の読みを照合し、判定する区間を切り出す。"""
import re
from functools import cache
from itertools import chain, pairwise

from sudachipy import dictionary

from .readers._kana import normalized, unread_char
from .sampling import URL


ASCII_URL = re.compile(URL.pattern, re.IGNORECASE | re.ASCII)
URL_COMPONENT = re.compile(
    r"(?<=[./?#&=;])[\w%-]+(?=[./?#&=;][\w%])"
    # 末尾の「/東京の大学」なども、空白か文末までを含める。「/topにあります」の本文は含めない。
    r"|(?<=[/?#=])(?<!//)(?![\x00-\x7f])[\w%-]+(?=\s|$)"
)
# 品番・電話番号など、区切り記号でつながる英数字は途中で切らない。
IDENTIFIER = re.compile(r"[a-zA-Zａ-ｚＡ-Ｚ0-9０-９]+(?:[-./:_@~－．／：＿＠～〜]+[a-zA-Zａ-ｚＡ-Ｚ0-9０-９]+)*")
# 語尾を伸ばす表記は、直前の仮名と一緒に判定する。
ELONGATION = re.compile(r"(?<=[ぁ-ゖァ-ヺｦ-ﾝ])[ーｰ〜～]+")
SMALL_KANA = tuple("ァィゥェォャュョヮ")
PUNCTUATION = re.compile(r"[\s。、，,．.「」『』（）()【】\[\]［］！？!?：:；;・･｢｣｡､…‥“”‘’〈〉《》〔〕]+")


@cache
def tokenizer():
    return dictionary.Dictionary(dict="full").tokenizer()


def edit_costs(source, target):
    """各接頭辞どうしの編集距離。"""
    table = [list(range(len(target) + 1))]
    for i, x in enumerate(source, 1):
        prev = table[-1]
        row = [i]
        for j, y in enumerate(target):
            row.append(min(row[-1] + 1, prev[j + 1] + 1, prev[j] + (x != y)))
        table.append(row)
    return table


def boundary_positions(guide, candidate, edges):
    forward = edit_costs(guide, candidate)
    backward = edit_costs(guide[::-1], candidate[::-1])
    total = forward[-1][-1]
    result = {}
    for edge in edges:
        # 最小編集距離を与えるすべての経路で位置が一意になる境界だけを使う。
        suffix = reversed(backward[len(guide) - edge])
        possible = [j for j, (p, q) in enumerate(zip(forward[edge], suffix)) if p + q == total]
        if len(possible) == 1:
            result[edge] = possible[0]
    return result


def source_guide(text):
    """辞書読み、原文の境界から読みの境界への対応、原文を分割しない位置を返す。"""
    words = []
    offsets = {0: 0}
    end = 0
    # 日本語を含む URL の成分は、原文中の位置を保ったまま ASCII に置き換える。
    url_text = URL_COMPONENT.sub(lambda m: "".join(c if c.isascii() else "_" for c in m[0]), text)
    elongation_marks = {i for m in ELONGATION.finditer(text) for i in range(m.start(), m.end())}
    protected = chain(ASCII_URL.finditer(url_text), IDENTIFIER.finditer(text))
    inside_word = elongation_marks | {i for m in protected for i in range(m.start() + 1, m.end())}
    previous_number = False
    for token in tokenizer().tokenize(text):
        pos = token.part_of_speech()
        surface = token.surface()
        if surface and previous_number and ("助数詞可能" in pos or pos[0] == "接尾辞"):
            inside_word.add(token.begin())
        previous_number = pos[1] == "数詞"
        reading = token.reading_form()
        if surface and all(c.isspace() or c in "。、，,「」『』（）()【】" for c in surface):
            kana = ""
        elif (reading == "キゴウ" and pos[0] in {"空白", "補助記号", "記号"}) or any(map(unread_char, reading)):
            kana = "\0"
        else:
            kana = normalized(reading) or "\0"
        # 「ね〜」→ネ、「ーー」→ーのような辞書の省略で、残りの音を次の句読点に割り当てない。
        if surface and token.end() - 1 in elongation_marks and kana != "\0":
            marks = len(surface) - len(surface.rstrip("ーｰ〜～"))
            kana = kana.rstrip("ー") + "ー" * marks
        words.append(kana)
        end += len(kana)
        offsets[token.end()] = end

    return "".join(words), offsets, inside_word


def word_cuts(text, a, b):
    guide, offsets, inside_word = source_guide(text)
    edges = set(offsets.values())
    pa = boundary_positions(guide, a, edges)
    pb = boundary_positions(guide, b, edges)
    trusted = set()
    # 「㋀」のように複数トークンに展開される文字も、原文の境界ごとにまとめて照合する。
    for left, right in pairwise(offsets.values()):
        kana = guide[left:right]
        if (kana and left in pa and right in pa and left in pb and right in pb
                and a[pa[left]:pa[right]] == b[pb[left]:pb[right]] == kana):
            trusted.update((left, right))
    cuts = [(0, 0, 0)]
    for index, offset in offsets.items():
        if 0 < index < len(text) and index not in inside_word and offset in trusted:
            cuts.append((index, pa[offset], pb[offset]))
    cuts.append((len(text), len(a), len(b)))

    # 「國枝）：」の「）」のような無音の文字をまたぐため、両者の読みの位置で境界を除く。
    skip = set()
    for (start, x, y), (end, u, v) in pairwise(cuts):
        # 「ジュ」を「ジ」と「ュ」に分けない。「って」のように語頭に来る「ッ」は対象外。
        if a.startswith(SMALL_KANA, x) or b.startswith(SMALL_KANA, y):
            skip.add((x, y))
        # 句読点だけに付いた読みの差は前後どちらの語に由来するか分からないため、両方を含める。
        if a[x:u] != b[y:v] and PUNCTUATION.fullmatch(text, start, end):
            skip.add((x, y))
            skip.add((u, v))
    yield cuts[0]
    yield from (cut for cut in cuts[1:-1] if cut[1:] not in skip)
    yield cuts[-1]


def differing_readings(text, a, b):
    readings = []
    for (start, x, y), (end, u, v) in pairwise(word_cuts(text, a, b)):
        if a[x:u] != b[y:v]:
            readings.append(dict(id=len(readings) + 1, start=start, end=end, A=a[x:u], B=b[y:v]))
    return readings
