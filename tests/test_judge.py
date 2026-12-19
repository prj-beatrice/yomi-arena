import json
import unittest

from yomi_arena.intervals import differing_readings
from yomi_arena.judge import judge_input, judge_settings, parse_output, prepare_cases, request, score


class JudgeTests(unittest.TestCase):
    def test_judge_markers_are_distinct_from_literal_text(self):
        text = "⟦1:東京⟧と⟦#1:大阪#⟧の書式"
        case = dict(text=text, readings=[dict(id=1, start=0, end=6, A="トウキョウ", B="トウケイ")])
        req = request(case, judge_settings({}))["request"]
        payload = json.loads(req["contents"][0]["parts"][0]["text"])
        self.assertEqual(payload["text"], "⟦##1:⟦1:東京⟧##⟧と⟦#1:大阪#⟧の書式")
        self.assertIn("⟦##id:判定箇所##⟧", req["systemInstruction"]["parts"][0]["text"])

    def test_interval_ids_match_even_when_returned_out_of_order(self):
        case = dict(id=5, text="上下", readings=[dict(id=1, start=0, end=1, A="ウエ", B="ジョウ"),
                                                dict(id=2, start=1, end=2, A="シタ", B="カ")],
                    reason="pending", order=["right", "left"], winner=None)

        def answer(values):
            part = {"text": json.dumps([dict(id=i, verdict=v) for i, v in values])}
            reply = {"finishReason": "STOP", "content": {"parts": [part]}}
            return parse_output({**request(case, judge_settings({})), "response": {"candidates": [reply]}})[1]

        for labels, winner in [(("A", "AB"), "right"), (("NONE", "B"), "left"), (("A", "B"), None), (("UNKNOWN", "AB"), None)]:
            result, = score([case], {5: answer([(2, labels[1]), (1, labels[0])])})
            self.assertEqual([r["verdict"] for r in result["readings"]], list(labels))
            self.assertEqual(result["winner"], winner)

        for values in [[], [(1, "A")], [(1, "A"), (1, "B")], [(1, "A"), (3, "AB")],
                       [(True, "A"), (2, "B")], [(1, "A"), (2, "bad")]]:
            with self.subTest(values=values):
                result, = score([case], {5: answer(values)})
                self.assertEqual((result["reason"], result["winner"]), ("unjudged", None))

    def test_scoring_requires_a_valid_verdict_for_each_interval(self):
        case = dict(id=5, reason="pending", readings=[{}, {}, {}], order=["left", "right"], winner=None)
        result, = score([case], {5: {"verdicts": ["A", "B", "B"]}})
        self.assertEqual(result["winner"], "right")
        for verdicts in ("ABB", ["A", "B"], ["A", "B", "invalid"]):
            with self.subTest(verdicts=verdicts), self.assertRaisesRegex(ValueError, "id=5.*区間判定"):
                score([case], {5: {"verdicts": verdicts}})

    def test_only_disagreements_are_sent_anonymously_in_balanced_order(self):
        names = ["reader-left", "reader-right"]
        samples = [dict(id=i, text="明日", card_id="open-001", readers=names,
                        predictions={names[0]: {"normalized": "アス"}, names[1]: {"normalized": "アシタ" if i else "アス"}})
                   for i in range(11)]
        orders = set()
        for seed in range(5):
            same, *pending = prepare_cases(samples, ["first", "second"], seed)
            self.assertEqual((same["reason"], same["order"]), ("identical", None))
            self.assertEqual(len({c["judge"] for c in pending}), 1)
            order = tuple(c["order"] == names for c in pending)
            self.assertEqual(sum(order), 5)
            orders.add(order)
            for case in pending:
                sent = request(case, judge_settings({}))
                for name in names:
                    self.assertNotIn(name, json.dumps(sent))
                payload = json.loads(sent["request"]["contents"][0]["parts"][0]["text"])
                a, b = (case["predictions"][name]["normalized"] for name in case["order"])
                self.assertEqual(payload, {"text": "⟦1:明日⟧", "readings": [dict(id=1, A=a, B=b)]})
        # 先頭だけをランダムに決めて交互に並べると、順序は 2 通りにしかならない。
        self.assertGreater(len(orders), 2)


class IntervalTests(unittest.TestCase):
    def test_only_differing_readings_are_marked_and_a_b_are_interchangeable(self):
        text = "電話は03-1234。紙を3枚買う。"
        a = "デンワハゼロサンイチニサンヨンカミヲサンマイカウ"
        b = "デンワハレイサンイチニサンヨンカミヲサンバイカウ"
        readings = differing_readings(text, a, b)
        payload = judge_input({"text": text, "readings": readings})
        self.assertEqual(payload, {"text": "電話は⟦1:03-1234⟧。紙を⟦2:3枚⟧買う。",
                                   "readings": [dict(id=1, A="ゼロサンイチニサンヨン", B="レイサンイチニサンヨン"),
                                                dict(id=2, A="サンマイ", B="サンバイ")]})
        self.assertEqual(differing_readings(text, b, a), [{**r, "A": r["B"], "B": r["A"]} for r in readings])
        self.assertEqual(differing_readings("明日", "", "アス"), [dict(id=1, start=0, end=2, A="", B="アス")])

    def test_interval_boundaries(self):
        cases = [
            ("22時00分まで", "ニジュウニジマデ", "ニジュウニジゼロゼロフンマデ",
             "22時00分", "ニジュウニジ", "ニジュウニジゼロゼロフン"),
            ("新着：入りたての豆", "シンチャクハイリタテノマメ", "シンチャクイリタテノマメ",
             "新着：入り", "シンチャクハイリ", "シンチャクイリ"),
            ("以下 國枝）：現在は", "イカクニエゲンザイハ", "イカクニエダゲンザイハ",
             "國枝）：現在", "クニエゲンザイ", "クニエダゲンザイ"),
            ("[井上玲音]『バースデー』", "イノウエレイバースデー", "イノウエレイネバースデー",
             "井上玲音]『バースデー", "イノウエレイバースデー", "イノウエレイネバースデー"),
            ("：東京は都", "トウキョウハミヤコ", "ウトウキョウハミヤコ", "：東京", "トウキョウ", "ウトウキョウ"),
            ("以下 國枝）：", "イカクニエ", "イカクニエダ", "國枝）：", "クニエ", "クニエダ"),
            ("朝食＆夕食", "チョウショクアンドユウショク", "チョウショクユウショク", "＆", "アンド", ""),
            ("それはね〜・・・？次です。", "ソレハネエツギデス", "ソレハネツギデス", "ね〜・・・？", "ネエ", "ネ"),
            ("それはくるーー！！次です。", "ソレハクルーツギデス", "ソレハクルーーツギデス", "くるーー！！", "クルー", "クルーー"),
            ("スーパー！ [Blu-ray]です。", "スーパーデス", "スーパーレイデス", "！ [Blu-ray]", "", "レイ"),
            ("申請の際は⑴の書類", "シンセイノサイハイチノショルイ", "シンセイノサイハノショルイ", "⑴", "イチ", ""),
        ]
        for span in ("11:30〜15:00", "11:30～15:00"):
            a = "イチイチサンゼロイチゴゼロゼロ"
            b = a.replace("ゼロ", "レイ")
            cases.append((f"営業時間は{span}です。", f"エイギョウジカンハ{a}デス", f"エイギョウジカンハ{b}デス", span, a, b))
        for text, a, b, span, left, right in cases:
            with self.subTest(text=text):
                interval, = differing_readings(text, a, b)
                self.assertEqual((text[interval["start"]:interval["end"]], interval["A"], interval["B"]), (span, left, right))

    def test_url_is_one_interval_and_excludes_following_prose(self):
        for url, reading, after in [
            ("https://abc.jp/?id=4&tag=7", "アイディーヨンアンドタグナナ", "にあります"),
            ("www.abc.jp/?id=4&tag=7#top", "アイディーヨンアンドタグナナ", "にあります"),
            ("https://abc.jp/資料?id=4&tag=7", "シリョウアイディーヨンアンドタグナナ", "にあります"),
            ("https://abc.jp/?地域=4&番号=7", "チイキヨンアンドバンゴウナナ", "にあります"),
            ("https://abc.jp/東京の大学", "トウキョウノダイガク", " にあります"),
            ("https://abc.jp/?q=東京の大学", "トウキョウノダイガク", ""),
        ]:
            with self.subTest(url=url):
                text = f"詳細は{url}{after}"
                a = "エービーシージェイピー" + reading
                b = a.replace("ヨン", "シ").replace("ナナ", "シチ").replace("トウキョウノダイガク", "トウケイノオオガク")
                suffix = "ニアリマス" if after else ""
                interval, = differing_readings(text, "ショウサイハ" + a + suffix, "ショウサイハ" + b + suffix)
                self.assertEqual(text[interval["start"]:interval["end"]], url)
                self.assertEqual((interval["A"], interval["B"]), (a, b))

    def test_shared_word_or_symbol_separates_differences(self):
        for text, a, b, expected in [
            ("この資料の欄名は「氏名」「記号」「所属」の順です。",
             "コノシリョウノランメイハシメイキゴウショゾウノジュンデス",
             "コノシリョウノランメイハウジナキゴウショソクノジュンデス",
             [("氏名", "シメイ", "ウジナ"), ("所属", "ショゾウ", "ショソク")]),
            ("予定表には「来年㋀開催」と記載されていました。",
             "ヨテイヒョウニハライネンイチガツカイザイトキサイサレテイマシタ",
             "ヨテイヒョウニハキネンイチガツカイシトキサイサレテイマシタ",
             [("来年", "ライネン", "キネン"), ("開催", "カイザイ", "カイシ")]),
        ]:
            with self.subTest(text=text):
                spans = [(text[r["start"]:r["end"]], r["A"], r["B"]) for r in differing_readings(text, a, b)]
                self.assertEqual(spans, expected)
