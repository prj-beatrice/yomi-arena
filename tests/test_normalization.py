import unittest

from yomi_arena.readers._kana import normalize_input, normalized
from yomi_arena.worker import prediction_result


class ReadingNormalizationTests(unittest.TestCase):
    def test_dictionary_input_preserves_emoji_variation_and_semantic_symbols(self):
        self.assertEqual(normalize_input("平⽇ 葛\U000e0100飾区 東\ufe00京 ☎️ 5℃ ①"), "平日 葛飾区 東京 ☎️ 5℃ ①")

    def test_normalized_readings(self):
        for raw, expected in [
            ("（てすと）URL/1.5😀", "テスト"), ("㌔-99%", ""),
            ("イチ．ゴバイ", "イチゴバイ"), ("イチテンゴバイ", "イチテンゴバイ"),
            ("シー++", "シー"), ("シープラスプラス", "シープラスプラス"),
            ("ｶﾞｯｺｳ へ。", "ガッコウヘ"), ("う\u3099ぃー", "ヴィー"), ("ゟ ヿヽ", "ヨリコトト"),
            ("カ゛ラス は゜ん ｳ゛", "ガラスパンヴ"), ("゛カ。゛ハ ゜ア゛㌔", "カハア\u3099"),
            ("せㇷ゜", "セㇷ\u309a"), ("せㇷﾟ", "セㇷ\u309a"), ("せㇷ\u309a", "セㇷ\u309a"),
        ]:
            with self.subTest(raw=raw):
                self.assertEqual(normalized(raw), expected)

    def test_unconverted_characters_raise_before_filtering(self):
        for chars, error in (("含𠮷神々〇", "未変換の漢字"), ("𛅧𛀁𛀂", "補助平面の仮名")):
            for char in chars:
                with self.subTest(char=char), self.assertRaisesRegex(ValueError, f"{error} '{char}'.*出力位置 1"):
                    normalized("コ" + char)

    def test_empty_reading_counts_written_kanji_and_skips_enclosed_symbols(self):
        text = "㊗ 10th Anniversary!!"
        result = prediction_result({"raw": text, "ms": 0, "cpu_ms": 0}, "test", {"id": 1, "text": text})
        self.assertEqual(result["normalized"], "")

        sample = {"id": 1, "text": "㊗神⽇"}
        self.assertEqual(prediction_result({"raw": "", "ms": 0, "cpu_ms": 0, "omitted": ["神日"]}, "test", sample)["normalized"], "")
        with self.assertRaisesRegex(ValueError, "読みが空"):
            prediction_result({"raw": "", "ms": 0, "cpu_ms": 0, "omitted": ["神"]}, "test", sample)

        with self.assertRaisesRegex(ValueError, "id=7.*読みが空"):
            prediction_result({"raw": "", "ms": 0, "cpu_ms": 0}, "test", {"id": 7, "text": "金運"})

    def test_expands_only_unambiguous_kana_iteration(self):
        self.assertEqual(normalized("すゞき・コゝチ・ヅヽ"), "スズキココチヅツ")
        self.assertEqual(normalized("ス。ゞ・あゞ・きゃゝ・トヽヽ"), "スアキャト")
        self.assertEqual(normalized("おはようヽ(´▽｀)/"), "オハヨウ")
        self.assertEqual(normalized("イスゞ（メーカー）とすゝ(スス)"), "イスズメーカートスススス")
        self.assertEqual(normalized("イスヾ（メーカー）"), "イスズメーカー")
        self.assertEqual(normalized("おはようヽ(ツ)ノ"), "オハヨウツノ")
        self.assertEqual(normalized("アリガトヾ(^▽^)ノ"), "アリガトノ")
        self.assertEqual(normalized("ゝゞヽヾ"), "")

    def test_invalid_worker_results(self):
        record = dict(raw="かな", ms=1, cpu_ms=1)
        for key, value in (("error", "失敗"), ("raw", None), ("ms", float("nan")), ("cpu_ms", -1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                prediction_result({**record, key: value}, "test", {"id": 1, "text": "かな"})
