import json
import random
import re
import unittest

from yomi_arena.export import public_record, summarize
from yomi_arena.judge import score
from yomi_arena.report import pair_data, render, version_rows


class ExportTests(unittest.TestCase):
    def test_release_dataset_keeps_only_public_fields_from_successful_rows(self):
        source = "この原文は例外の詳細に含まれる。"
        diagnostic = f"RuntimeError: {source}"
        reading = {"omitted": ["鍼灸"], "raw": "カ", "normalized": "カ", "ms": 1, "cpu_ms": 2}
        row = {"reason": "identical", "diagnostic": diagnostic, "text": source, "readers": ["x", "y"],
               "predictions": {name: {**reading, "note": source} for name in ("x", "y")}}
        self.assertEqual(public_record(row), {"reason": "identical", "text": source, "readers": ["x", "y"],
                                              "predictions": {"x": reading, "y": reading}})

    def test_unjudged_texts_count_towards_timing_but_not_ratings(self):
        def result(reason, ms):
            return dict(division="open", text="上下", readers=["a", "b"], winner="a" if reason == "judged" else None,
                        reason=reason, has_url=False, predictions={n: dict(ms=ms, cpu_ms=2 * ms) for n in "ab"})

        valid = [result("identical", 1), result("judged", 2)]
        group = summarize(valid + [result("unjudged", 6)])["open"]
        self.assertEqual(group["mean_ms"], {"a": 3, "b": 3})
        self.assertEqual(group["mean_cpu_ms"], {"a": 6, "b": 6})
        self.assertEqual(group["pairs"], [dict(readers=["a", "b"], left=1, right=0, identical=1, draw=1, unjudged=1)])
        expected = summarize(valid)["open"]
        for key in ("ratings", "standard_errors", "los"):
            self.assertEqual(group[key], expected[key])


class ReportTests(unittest.TestCase):
    def test_distinct_package_versions_are_attributed_to_their_readers(self):
        env = {"readers": {name: {"packages": {"fugashi": version, "ipadic": "1.0"}}
                           for name, version in (("a", "1.5"), ("b", "1.6"))}}
        self.assertCountEqual(version_rows([env], {"a": "A", "b": "B"}),
                              [("fugashi · A", "1.5"), ("fugashi · B", "1.6"), ("ipadic", "1.0")])

    def test_table_excludes_unjudged_texts_and_shares_examples_in_both_directions(self):
        readers = ["haqumei", "pykakasi"]
        base = dict(division="open", readers=readers, order=readers, judge="m", model_version=None,
                    text="明日</script>", source_url="https://example.org/", has_url=False, winner=None,
                    predictions={n: dict(ms=1, cpu_ms=1) for n in readers})
        results = [dict(base, id=0, reason="identical")]
        for i, verdict in enumerate(["B", "B", "NONE"], 1):
            reading = dict(id=1, start=0, end=2, A="", B="アス", verdict=verdict)
            results.append(dict(base, id=i, reason="judged", readings=[reading],
                                model_version="m-02" if i == 1 else None,
                                winner="pykakasi" if verdict == "B" else None))
        results.append(dict(base, id=4, reason="unjudged"))
        page = render(summarize(results), [], results, evaluated_on="2026-12-10",
                      settings={"arena": {"seed": 0, "readers": readers}}, token_usage={})
        self.assertEqual(page.count("<td>4</td>"), 2)  # Texts は 5 件から未判定 1 件を除く。
        self.assertIn("+2-0=2(1,1)U1", page)
        self.assertIn("+0-2=2(1,1)U1", page)
        self.assertIn("m-02 (1 件)", page)
        # 1 ペアの両方向で判定例を共有し、表示用のスクリプトも HTML に含める。
        first, second = re.findall(r'<button [^>]*data-pair="[^"]+"[^>]*>', page)
        self.assertIn("data-reverse", first)
        self.assertNotIn("data-reverse", second)
        self.assertRegex(page, r"<script>\s*[^<\s]")
        (pair, payload), = re.findall(r'<script [^>]*id="([^"]+)"[^>]*>(.*?)</script>', page, re.S)
        for button in (first, second):
            self.assertIn(f'data-pair="{pair}"', button)
        data = json.loads(payload)
        self.assertEqual((data["texts"], data["intervals"]), (3, 3))
        self.assertEqual(data["counts"], {"B": 2, "NONE": 1})
        examples = data["examples"]
        self.assertEqual([e["id"] for e in examples], [1, 2, 3])
        self.assertEqual([e["judge"] for e in examples], ["m-02", "m", "m"])
        self.assertEqual(examples[0]["url"], "https://example.org/")
        self.assertEqual(examples[0]["text"], "⟦1:明日⟧</script>")
        self.assertEqual(examples[0]["readings"], [[1, "", "アス", "B"]])

    def test_examples_sample_ten_distinct_texts_with_the_experiment_seed(self):
        records = [dict(id=i, readers=["a", "b"], order=["a", "b"], text="上", source_url="",
                        judge="m", model_version=None,
                        readings=[dict(id=1, start=0, end=1, A="ウエ", B="シタ", verdict="A")])
                   for i in range(20)]

        def examples(seed):
            data = pair_data(records, random.Random(seed))
            self.assertEqual(data["counts"], {"A": 20})
            return [example["id"] for example in data["examples"]]

        selected = examples(0)
        self.assertEqual(len(selected), 10)
        self.assertEqual(len(set(selected)), 10)
        self.assertEqual(selected, sorted(selected))
        self.assertEqual(selected, examples(0))
        self.assertNotEqual(set(selected), set(examples(1)))

    def test_identical_and_unjudged_texts_show_counts_without_an_empty_examples_panel(self):
        names = ["pykakasi", "pyopenjtalk"]
        base = dict(division="open", readers=names, text="同じ原文", has_url=False, order=None, readings=[], winner=None,
                    predictions={n: dict(ms=1, cpu_ms=1) for n in names})
        records = [{**base, "reason": reason} for reason in ("identical", "unjudged")]
        page = render(summarize(records), [], records, evaluated_on="2026-12-10",
                      settings={"arena": {"seed": 0, "readers": names}}, token_usage={})
        self.assertEqual(page.count("+0-0=1(1,0)U1"), 2)
        self.assertNotIn("data-pair=", page)
        self.assertNotIn("<script", page)

    def test_confidence_intervals_and_rating_ranges_by_division(self):
        ratings = {"haqumei": 1490, "pykakasi": 1510}
        times = dict.fromkeys(ratings, 1)
        group = dict(ratings=ratings, mean_ms=times, mean_cpu_ms=times, mean_chars=100, pairs=[], los={})
        stats = {d: dict(group, standard_errors=dict.fromkeys(ratings, se))
                 for d, se in (("kanji", 10), ("open", 25))}
        page = render(stats, [], [], evaluated_on="2026-12-10",
                      settings={"arena": {"seed": 0, "readers": list(ratings)}}, token_usage={})
        self.assertEqual(page.count("±20"), 2)
        self.assertEqual(page.count("±49"), 2)
        # 同じ 2 つのレーティングでも、部門ごとに目盛りが変わるので点の位置は 4 通りになる。
        self.assertEqual(len(set(re.findall(r"--center:[\d.]+%", page))), 4)

    def test_example_score_includes_shared_points_in_display_order(self):
        names = ("left", "right")
        case = dict(id=1, division="open", text="上下", source_url="", readers=names, order=names[::-1], judge="m",
                    winner=None, reason="pending", readings=[dict(id=1, start=0, end=1, A="ウエ", B="ジョウ"),
                                                            dict(id=2, start=1, end=2, A="シタ", B="カ")])
        results = score([case, {**case, "id": 2, "order": names}, {**case, "id": 3}, {**case, "id": 4}],
                        {1: {"verdicts": ["AB", "A"]}, 2: {"verdicts": ["A", "UNKNOWN"]},
                         3: {"verdicts": ["A", "B"]}, 4: {"verdicts": ["NONE", "NONE"]}})
        data = pair_data(results, random.Random(0))
        self.assertEqual((data["texts"], data["intervals"]), (4, 8))
        self.assertEqual(data["counts"], {"A": 2, "B": 2, "AB": 1, "NONE": 2, "UNKNOWN": 1})
        examples = data["examples"]
        self.assertEqual([e["score"] for e in examples],
                         [{"A": 1, "B": 2}, {"A": 1, "B": 0}, {"A": 1, "B": 1}, {"A": 0, "B": 0}])
        self.assertEqual(examples[0]["readings"], [[1, "ジョウ", "ウエ", "AB"], [2, "カ", "シタ", "B"]])
        self.assertEqual(examples[1]["readings"][1], [2, "シタ", "カ", "UNKNOWN"])
