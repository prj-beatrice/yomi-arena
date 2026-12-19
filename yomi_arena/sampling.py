"""FineWeb-2 の日本語シャードから、必要な範囲だけを取得して原文を抽出する。"""
import hashlib
import json
import math
import random
import re
import struct
import tempfile
import time
import unicodedata
from bisect import bisect_right
from collections import Counter
from http.client import IncompleteRead
from itertools import chain
from urllib.request import Request, urlopen

import pyarrow.parquet as pq

from .readers._kana import is_han, is_supplementary_kana

REV = "af9c13333eb981300149d5ca60a8e9d659b276b9"
BASE = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-2"
SOURCE_COLUMNS = ("id", "text", "url")
MIN_CHARS = 20
MAX_CHARS = 256
END = re.compile(r"(?:[。｡！？!?]|(?<!\d)．|．(?!\d))+[」｣』）)】〉》”’]*|\.[」｣』）)】〉》”’]*(?!\S)")
SOFT = re.compile(r"[、､；;\r\n]|(?<!\d)[，,：:]|[，,：:](?!\d)")
LINE = re.compile(r"[^\r\n]*(?:\r\n|[\r\n])|[^\r\n]+$")
STRUCTURAL = re.compile(
    r"^(?:#{1,6}(?:\s|$)|[-+*](?:\s|$)|[・･●○■□◆◇▶※＊①-⑳]"
    r"|\d{1,3}(?:[.．](?!\d)|[)）、､])|[（(]\d{1,3}[)）]"
    r"|第[\d一二三四五六七八九十百]+[章節部](?:\s|[:：]|$))"
)
SHORT_TITLE = re.compile(
    r"[^。｡！？!?、､，,]{1,32}[：:]|【[^】]+】|はじめに|おわりに|目次"
    r"|[^。｡！？!?、､，,]{0,24}(?:概要|使い方|注意点|まとめ|手順|方法|について)"
)
MARKER_ONLY = re.compile(r"[-+*＊#・･●○■□◆◇▶※\s]+")
PUNCT = set("、。！？・「」『』､｡!?･｢｣")
# URL の直後にある文末の「!」「?」などは区切りとして残す。
URL = re.compile(r"(?:https?://|www\.)[\w.~:/?#\[\]@!$&'()*+,;=%-]*[\w/~#%=&-]", re.I)


SAMPLING = {
    "dataset": "HuggingFaceFW/fineweb-2", "subset": "jpn_Jpan/train", "source": f"{BASE}/tree/{REV}",
    "dataset_license": "ODC-By-1.0", "terms": "https://commoncrawl.org/terms-of-use",
    "min_characters": MIN_CHARS, "max_characters": MAX_CHARS,
    "extraction": "One excerpt per document from random shards, split with yomi_arena.sampling.chunks.",
}


def kanji_class(s):
    def eligible(i, c):
        if is_supplementary_kana(c):
            return False
        name = unicodedata.name(c, "")
        return (is_han(c) or name.startswith(("HIRAGANA ", "KATAKANA ")) or "ｦ" <= c <= "ﾟ"
                or c in "々〆〇ー゙゚゛゜" or c in PUNCT or c.isspace()
                or (name.startswith("VARIATION SELECTOR-") and i > 0 and is_han(s[i - 1])))
    return any(is_han(c) for c in s) and all(eligible(i, c) for i, c in enumerate(s))


def text_blocks(s):
    """本文の連続する行をまとめ、見出しと箇条書きの項目は個別に切り出す。"""
    start = None
    end = 0
    for match in LINE.finditer(s):
        line = match[0].rstrip("\r\n")
        text = line.strip()
        separator = not text or MARKER_ONLY.fullmatch(text)
        is_boundary = separator or STRUCTURAL.match(text) or SHORT_TITLE.fullmatch(text)
        if is_boundary:
            if start is not None:
                yield start, end
                start = None
            if not separator:
                yield match.start(), match.start() + len(line)
        else:
            if start is None:
                start = match.start()
            end = match.start() + len(line)
    if start is not None:
        yield start, end


def chunks(s):
    """途中の改行も含めて256字以内に収まる、原文の開始位置と終了位置を返す。"""
    # URL 内の区切り記号だけを隠すと、切り出し位置をそのまま原文に使える。
    boundaries = URL.sub(lambda m: re.sub(r"[!?,;:]", "_", m[0]), s)
    for pos, end in text_blocks(s):
        stops = [m.end() for m in END.finditer(boundaries, pos, end)] + [end]
        while pos < end:
            if s[pos].isspace():
                pos += 1
                continue
            limit = min(pos + MAX_CHARS, end)
            # 抜粋の末尾から除く空白・改行の分だけ、区切りを探す範囲を延ばす。
            while limit < end and s[limit].isspace():
                limit += 1
            i = bisect_right(stops, limit)
            if i and stops[i - 1] > pos:
                nxt = stops[i - 1]
            else:
                # 上限にあるカンマ・コロンも、原文の次の文字を見て数値の途中か判定する。
                soft = [m for m in SOFT.finditer(boundaries, pos, limit + 1) if m.end() <= limit]
                if not soft:
                    # 区切りのない長い行を読み飛ばすときも、後続の行は残す。
                    newline = re.search(r"[\r\n]", s[limit:stops[i]])
                    pos = limit + newline.end() if newline else stops[i]
                    continue
                nxt = soft[-1].end()
            stop = nxt
            while s[stop - 1].isspace():
                stop -= 1
            yield pos, stop
            pos = nxt


def fetch(url, span):
    lo, hi = span.split("-")
    for attempt in range(3):
        try:
            req = Request(url + "?range=" + span, headers={"Range": "bytes=" + span})
            with urlopen(req, timeout=90) as resp:
                if resp.status != 206:
                    raise ValueError("Range request was not honored")
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", resp.headers.get("Content-Range", ""))
                if not match:
                    raise ValueError("Invalid Content-Range")
                start, stop, total = map(int, match.groups())
                expected = (int(lo), int(hi)) if lo else (total - int(hi), total - 1)
                if (start, stop) != expected or not 0 <= start <= stop < total:
                    raise ValueError(f"Unexpected Content-Range for bytes={span}: {match[0]}")
                data = resp.read()
            if len(data) != stop - start + 1:
                raise OSError("Incomplete byte range")
            return start, total, data
        except (OSError, IncompleteRead):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def sample_division(table, path, idx, rows, division, rng, used_docs, used_texts, count):
    selected = []
    for row in rows:
        doc_id = table["id"][row].as_py()
        if doc_id in used_docs:
            continue
        document = table["text"][row].as_py()
        choices = []
        for a, b in chunks(document):
            if b - a < MIN_CHARS:
                continue
            text = document[a:b]
            if "\0" in text or text in used_texts or (division == "kanji" and not kanji_class(text)):
                continue
            choices.append((a, b))
        if not choices:
            continue
        a, b = rng.choice(choices)
        text = document[a:b]
        selected.append(dict(
            division=division, shard=path, row_group=idx, row_in_group=row, doc_id=doc_id,
            start=a, end=b, text=text, sha256=hashlib.sha256(text.encode()).hexdigest(),
            source_url=table["url"][row].as_py(), has_url=bool(URL.search(text)),
        ))
        used_docs.add(doc_id)
        used_texts.add(text)
        if len(selected) == count:
            return selected
    return selected


def fetch_group(f, url, group):
    received = 0
    for j in range(group.num_columns):
        col = group.column(j)
        if col.path_in_schema in SOURCE_COLUMNS:
            lo = col.dictionary_page_offset if col.has_dictionary_page else col.data_page_offset
            _, _, data = fetch(url, f"{lo}-{lo + col.total_compressed_size - 1}")
            f.seek(lo)
            received += f.write(data)
    f.flush()
    return received


def sample_shard(seq, path, used_docs, used_texts, targets, seed):
    rng = random.Random(seed + 1 + seq)
    url = f"{BASE}/resolve/{REV}/{path}"
    _, total, tail = fetch(url, "-8")
    footer_size, magic = struct.unpack("<I4s", tail)
    if magic != b"PAR1" or not 0 < footer_size <= total - 12:
        raise ValueError(f"Parquet フッターが不正です: {path}")
    footer_start = total - footer_size - 8
    _, _, footer = fetch(url, f"{footer_start}-{total-1}")
    received = len(tail) + len(footer)
    result = []
    with tempfile.TemporaryFile() as f:
        f.write(magic)
        f.seek(footer_start)
        f.write(footer)
        f.flush()
        parquet = pq.ParquetFile(f)
        meta = parquet.metadata
        groups = [i for i in range(meta.num_row_groups) if meta.row_group(i).num_rows]
        group_count = len(groups)
        downloaded = []

        def get_group(i):
            nonlocal received
            if i == len(downloaded):
                idx = rng.choices(groups, [meta.row_group(g).num_rows for g in groups])[0]
                groups.remove(idx)
                received += fetch_group(f, url, meta.row_group(idx))
                downloaded.append(idx)
            idx = downloaded[i]
            return idx, parquet.read_row_group(idx, columns=SOURCE_COLUMNS, use_threads=False)

        # 候補が限られる漢字・かなを先に確保する。最初は最大4グループに分散し、
        # 不足分は取得済みのグループの残りから補い、必要なときだけ次を取得する。
        for division in ("kanji", "open"):
            remaining = targets[division]
            spread = min(4, group_count, remaining)
            for n, cap in ((spread, math.ceil(remaining / max(1, spread))), (group_count, remaining)):
                for i in range(n):
                    if not remaining:
                        break
                    idx, table = get_group(i)
                    order = list(range(len(table)))
                    rng.shuffle(order)
                    batch = sample_division(table, path, idx, order, division, rng, used_docs,
                                            used_texts, min(cap, remaining))
                    remaining -= len(batch)
                    result.extend(batch)
    print(path, received, "bytes", flush=True)
    return result


def draw_samples(totals, seed, used_docs, used_texts):
    with urlopen(f"https://huggingface.co/api/datasets/HuggingFaceFW/fineweb-2/revision/{REV}", timeout=90) as resp:
        files = json.load(resp)["siblings"]
    paths = sorted(f["rfilename"] for f in files if f["rfilename"].startswith("data/jpn_Jpan/train/") and f["rfilename"].endswith(".parquet"))
    if not paths:
        raise ValueError("日本語の Parquet シャードが見つかりません")
    rng = random.Random(seed)
    selected = rng.sample(paths, min(5, len(paths), max(totals.values())))
    quotas = {division: divmod(totals.get(division, 0), len(selected)) for division in ("open", "kanji")}
    remaining = {division: totals.get(division, 0) for division in quotas}
    spare = sorted(set(paths) - set(selected))
    spare = rng.sample(spare, min(len(selected), len(spare)))
    rows = []
    exhausted = set()
    # 不足分は最初のシャードに残っている候補から補い、必要なら新しいシャードを読む。
    for seq, path in enumerate(chain(selected, selected, spare)):
        if seq < len(selected):
            targets = {d: count + (seq < extra) for d, (count, extra) in quotas.items()}
        else:
            targets = {d: 0 if (path, d) in exhausted else count for d, count in remaining.items()}
        if not any(targets.values()):
            continue
        batch = sample_shard(seq, path, used_docs, used_texts, targets, seed)
        rows.extend(batch)
        counts = Counter(row["division"] for row in batch)
        for division, target in targets.items():
            remaining[division] -= counts[division]
            if counts[division] < target:
                exhausted.add((path, division))
        if not any(remaining.values()):
            return rows
    raise ValueError(f"選んだ{len(selected) + len(spare)}シャードでは原文が不足しています: {remaining}")
