import contextlib
import io
import json
import random
import unittest
from collections import Counter
from http.client import IncompleteRead
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from yomi_arena.sampling import chunks, draw_samples, fetch, kanji_class, sample_division, sample_shard


def excerpts(text):
    return [text[start:end] for start, end in chunks(text)]


def source_table(ids, texts):
    return pa.table({"id": ids, "text": texts, "url": [f"https://example.org/{i}" for i in range(len(ids))]})


def parquet_ranges(texts, group_size):
    buffer = io.BytesIO()
    pq.write_table(source_table(texts, texts), buffer, row_group_size=group_size)
    parquet = buffer.getvalue()

    def fetch_range(url, span):
        lo, hi = span.split("-")
        start, end = (int(lo), int(hi) + 1) if lo else (len(parquet) - int(hi), len(parquet))
        return start, len(parquet), parquet[start:end]
    return fetch_range


class DivisionTests(unittest.TestCase):
    def test_kanji_division_character_set(self):
        for text in ("｢ｶｰﾄﾞ｣を使う｡", "カードを使う。", "カ゛ラスを買う。", "𠮷野", "葛\U000e0100飾区"):
            self.assertTrue(kanji_class(text), text)
        for text in ("｢ｶｰﾄﾞ｣", "価格３円", "㌔を使う", "Ａを使う", "葛😀"):
            self.assertFalse(kanji_class(text), text)
        self.assertTrue(kanji_class("日本語、。！？・「」『』､｡!?･｢｣"))
        for mark in "…‥〜～―—（）()【】〈〉《》〔〕［］“”‘’：；，．:;,.":
            self.assertFalse(kanji_class("日本語" + mark), mark)

    def test_supplementary_kana_and_ellipsis_are_only_sampled_in_open(self):
        texts = ["この文章では小書きの「𛅧」について説明します。", "本当にこれで良かったのか…今でも考えています。"]
        table = source_table(["a", "b"], texts)
        for division, expected in (("kanji", []), ("open", texts)):
            with self.subTest(division=division):
                samples = sample_division(table, "test", 0, range(2), division, random.Random(0), set(), set(), 2)
                self.assertEqual([s["text"] for s in samples], expected)

    def test_byte_ranges_retry_short_reads_and_reject_a_different_range(self):
        def response(header):
            result = io.BytesIO(b"abcd")
            result.status = 206
            result.headers = {"Content-Range": header}
            return result

        with patch("yomi_arena.sampling.time.sleep"), patch("yomi_arena.sampling.urlopen", side_effect=[
            IncompleteRead(b"ab", 2), response("bytes 6-9/10"), response("bytes 2-5/10")
        ]):
            self.assertEqual(fetch("https://example.org/data", "-4"), (6, 10, b"abcd"))
            with self.assertRaisesRegex(ValueError, "Content-Range"):
                fetch("https://example.org/data", "0-3")

    def test_round_totals_are_spread_evenly_across_shards(self):
        texts = [f"この文章では「{chr(0x4E00 + i)}」の読み方を取り上げます。" for i in range(400)]
        paths = [f"data/jpn_Jpan/train/{i}.parquet" for i in range(5)]
        listing = {"siblings": [{"rfilename": path} for path in paths]}

        for totals in ({"open": 100, "kanji": 50}, {"open": 14, "kanji": 7}, {"kanji": 1}):
            with self.subTest(totals=totals), patch("yomi_arena.sampling.urlopen", return_value=io.BytesIO(json.dumps(listing).encode())), \
                    patch("yomi_arena.sampling.fetch", side_effect=parquet_ranges(texts, 100)), contextlib.redirect_stdout(io.StringIO()):
                rows = draw_samples(totals, 42, set(), set())
                self.assertEqual(Counter(r["division"] for r in rows), totals)
                self.assertEqual(len({r["doc_id"] for r in rows}), sum(totals.values()))
                for r in rows:
                    self.assertEqual(r["source_url"], f"https://example.org/{100 * r['row_group'] + r['row_in_group']}")
                self.assertEqual(len({r["shard"] for r in rows}), min(5, max(totals.values())))
                for division in totals:
                    counts = Counter(r["shard"] for r in rows if r["division"] == division)
                    self.assertLessEqual(max(counts[p] for p in paths) - min(counts[p] for p in paths), 1)

    def test_sparse_groups_supply_both_divisions_without_refetching_ranges(self):
        kanji = [chr(0x4E00 + i) * 20 for i in range(4)]
        opened = [f"原文{i}" * 8 for i in range(4)]
        targets = {"open": 4, "kanji": 4}
        for texts in (kanji + opened, ["短"] * 16 + kanji + opened + ["短"] * 8):
            with self.subTest(texts=texts), contextlib.redirect_stdout(io.StringIO()), patch(
                "yomi_arena.sampling.fetch", side_effect=parquet_ranges(texts, 8)
            ) as fetched:
                selected = sample_shard(0, "test", set(), set(), targets, 42)
                self.assertEqual({r["text"] for r in selected if r["division"] == "kanji"}, set(kanji))
                self.assertEqual({r["text"] for r in selected if r["division"] == "open"}, set(opened))
                spans = [call.args[1] for call in fetched.call_args_list]
                self.assertEqual(len(set(spans)), len(spans))

    def test_short_shards_can_be_supplemented_without_reusing_documents(self):
        listing = {"siblings": [{"rfilename": f"data/jpn_Jpan/train/{i}.parquet"} for i in range(6)]}
        docs = [chr(0x4e00 + i) * 20 for i in range(5)]
        # 最初の 5 シャード内で補える場合と、予備の 6 番目が必要な場合。
        for rich in (1, 6):
            shards = {}

            def ranges(url, span):
                number = shards.setdefault(url, len(shards) + 1)
                return parquet_ranges(docs if number == rich else ["短"], 5)(url, span)

            with (self.subTest(rich=rich), contextlib.redirect_stdout(io.StringIO()),
                  patch("yomi_arena.sampling.urlopen", return_value=io.BytesIO(json.dumps(listing).encode())),
                  patch("yomi_arena.sampling.fetch", side_effect=ranges)):
                result = draw_samples({"kanji": 5}, 42, set(), set())
                self.assertCountEqual((r["text"] for r in result), docs)
                self.assertEqual(len(shards), max(5, rich))

    def test_insufficient_samples_do_not_trigger_a_corpus_wide_download(self):
        paths = [f"data/jpn_Jpan/train/{i}.parquet" for i in range(100)]
        listing = {"siblings": [{"rfilename": p} for p in paths]}
        with (patch("yomi_arena.sampling.urlopen", return_value=io.BytesIO(json.dumps(listing).encode())),
              patch("yomi_arena.sampling.sample_shard", return_value=[]) as draw,
              self.assertRaisesRegex(ValueError, "10シャード")):
            draw_samples({"kanji": 5}, 42, set(), set())
        self.assertEqual(draw.call_count, 10)

    def test_divisions_share_neither_documents_nor_texts(self):
        first = "今日は近くの公園へ行って大きな木を見た。"
        second = "次の日は海まで出かけてきれいな貝を拾った。"
        table = source_table(["a", "a", "b", "c"], [first, "別の文章です。" * 4, first, second])
        docs, texts = set(), set()
        rng = random.Random(0)
        opened = sample_division(table, "file", 0, [0], "open", rng, docs, texts, 1)
        kanji = sample_division(table, "file", 0, [1, 2, 3], "kanji", rng, docs, texts, 1)
        self.assertEqual([(r["doc_id"], r["text"]) for r in opened + kanji], [("a", first), ("c", second)])

    def test_invalid_excerpts_do_not_disqualify_the_document(self):
        good = "木" * 20
        for bad in (" " + "木" * 19 + " ", "木" * 19 + "\0"):
            table = source_table(["bad", "mixed"], [bad, bad + "\n\n" + good])
            for division in ("open", "kanji"):
                with self.subTest(bad=bad, division=division):
                    selected = sample_division(table, "file", 0, range(2), division, random.Random(0), set(), set(), 2)
                    self.assertEqual([(r["doc_id"], r["text"]) for r in selected], [("mixed", good)])


class ChunkTests(unittest.TestCase):
    def test_wraps_preserve_original_text(self):
        for newline in ("\n", "\r\n", "\r"):
            paragraph = f"昨日は学校へ{newline}行った。今日は休みだ。"
            text = paragraph + newline + "　" + newline + "短い文。"
            self.assertEqual(excerpts(text), [paragraph, "短い文。"])

    def test_headings_and_list_items_are_isolated(self):
        for marker in ("# 結果", "【実験】", "登録の方法", "・項目", "･項目", "- 手順", "１．申請", "②確認"):
            with self.subTest(marker=marker):
                self.assertEqual(excerpts(f"本文。\n{marker}\n続き。"), ["本文。", marker, "続き。"])
        self.assertEqual(excerpts("1.5倍になった。\n次も増える。"), ["1.5倍になった。\n次も増える。"])
        self.assertEqual(excerpts("本文。\n-\n・\n---\n続き。"), ["本文。", "続き。"])

    def test_cap_includes_newlines_and_uses_natural_boundaries(self):
        first = "あ" * 246 + "。\r\n「短い。」"
        self.assertEqual(excerpts(first + "次の文章です。"), [first, "次の文章です。"])
        self.assertEqual(excerpts("あ" * 200 + "\n" + "い" * 100), ["あ" * 200, "い" * 100])
        self.assertEqual(excerpts("あ" * 255 + "、次の節。"), ["あ" * 255 + "、", "次の節。"])
        self.assertEqual(excerpts("あ" * 257 + "\n次の文。"), ["次の文。"])
        halfwidth = "｢" + "ｶ" * 248 + "｡｣"
        self.assertEqual(excerpts(halfwidth + "続く文章です。"), [halfwidth, "続く文章です。"])
        for ending, space in (("．」", ""), (".", " "), (".」", " ")):
            first = "前" * 240 + ending
            second = "後" * 30 + "。"
            self.assertEqual(excerpts(first + space + second), [first, second])

    def test_numbers_at_the_cap_are_not_split(self):
        for number, separator in (("1,234", ","), ("12:30", ":"), ("１２：３０", "："), ("１．５", "．"), ("1.5", ".")):
            lead = "あ" * (254 - number.index(separator)) + "、"
            self.assertEqual(excerpts(lead + number + "です。"), [lead, number + "です。"])

    def test_whitespace_after_an_excerpt_does_not_count_toward_the_cap(self):
        for length, separator in ((255, "\r\n"), (256, "\n"), (256, "\r\n"), (251, "　" * 6 + "\n")):
            with self.subTest(length=length, separator=separator):
                line = "山" * length
                self.assertEqual(excerpts(line + separator + "次の文。"), [line, "次の文。"])
        self.assertEqual(excerpts("山" * 251 + " " * 6), ["山" * 251])

    def test_url_punctuation_at_the_cap_stays_with_the_url(self):
        for address, char in [("https://example.org:8080/資料", ":"), ("www.abc.jp/path?a=1", "?"),
                              ("http://abc.jp/a,b", ","), ("https://abc.jp/a;b!", ";"), ("https://abc.jp/a!b", "!")]:
            with self.subTest(address=address):
                lead = "あ" * (254 - address.rindex(char)) + "、"
                self.assertEqual(excerpts(lead + address + "。"), [lead, address + "。"])
        first = "詳しくはこちら https://example.org:8080/資料;a,b!c?q=1!"
        second = "続" * 245 + "。"
        self.assertEqual(excerpts(first + " " + second), [first, second])
