import os
import shlex
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from yomi_arena.io import digest
from yomi_arena.readers import (WorkerArgs, reader_module, fugashi_ipadic, fugashi_neologd, fugashi_unidic, haqumei,
                                jumanpp, pykakasi, yomikata_unidic)
from yomi_arena.readers.__main__ import environment, reader
from yomi_arena.readers._kana import normalized
from yomi_arena.worker import prediction_result


def worker_args(cache=Path("/cache"), timeout_seconds=30):
    return WorkerArgs(cache, timeout_seconds)


def node(surface, reading, pos="名詞", space=""):
    return SimpleNamespace(surface=surface, white_space=space, feature=(pos,) + ("*",) * 6 + (reading,))


class FugashiTests(unittest.TestCase):
    def test_unidic_omits_unread_ascii_art_and_keeps_dictionary_kana(self):
        from yomi_arena.readers._fugashi import read_unidic_tokens

        words = [("（笑）", "*", "ＡＡ"), ("(ーー;)", "", "ＡＡ"), ("ノ", None, "ＡＡ"),
                 ("％", "パーセント", "一般"), ("ノシ", "ノシ", "ＡＡ")]
        tokens = [SimpleNamespace(surface=w, white_space="", feature=SimpleNamespace(kana=k, pos1="補助記号", pos2=p))
                  for w, k, p in words]
        args = worker_args()
        self.assertEqual(normalized(read_unidic_tokens(lambda _: tokens, "", args)), "パーセントノシ")
        self.assertEqual(args.omitted, ["（笑）"])

    def test_dictionary_omission_is_per_text_and_cannot_hide_a_bad_reading(self):
        words = {"鍼灸": None, "館": "カン", "誤": "ゴ錯", "ア𛅧ゝ": None}

        def tags(text):
            return [SimpleNamespace(surface=w, white_space="", feature=("*",) * 7 + ((r,) if r else ()))
                    for w, r in words.items() if w in text]

        args = worker_args()
        fugashi = SimpleNamespace(GenericTagger=lambda _: tags)
        with patch.dict(sys.modules, {"ipadic": SimpleNamespace(DICDIR="/dict"), "fugashi": fugashi}):
            read_text = reader(fugashi_ipadic, args)
            raw = read_text("鍼灸館")
            pred = prediction_result(dict(raw=raw, omitted=args.omitted.copy(), ms=1, cpu_ms=1),
                                     "ipadic", dict(text="鍼灸館", id=1))
            self.assertEqual((pred["normalized"], pred["omitted"]), ("カン", ["鍼灸"]))
            self.assertEqual(read_text("館"), "カン")
            self.assertEqual(args.omitted, [])
            with self.assertRaisesRegex(ValueError, "未変換の漢字 '錯'"):
                normalized(read_text("鍼灸誤"))
            self.assertEqual(normalized(read_text("ア𛅧ゝ")), "ア")
            self.assertEqual(args.omitted, ["𛅧"])

    def test_fugashi_preserves_a_separator_before_an_iteration_mark(self):
        tokens = [node("は", "ハ"), node("ヽ", "*", "記号", space="\n")]
        fugashi = SimpleNamespace(GenericTagger=lambda _: lambda text: tokens)
        with patch.dict(sys.modules, {"ipadic": SimpleNamespace(DICDIR="/dic"), "fugashi": fugashi}):
            for module in (fugashi_ipadic, fugashi_neologd):
                with self.subTest(module=module.__name__):
                    read = reader(module, worker_args())
                    self.assertEqual(normalized(read("は\nヽ")), "ハ")

    def test_unidic_retries_unread_words_without_changing_known_entries_or_spaces(self):
        readings = {"ABC": "トウロクゴ", "Mr.": "ミスター", "Ｍｒ．": "ミスター", "ＣＤ": "シーディー", "ＰＤＦ": "ピーディーエフ"}

        def tag(text):
            if text == "Ｍｒ.":
                return [SimpleNamespace(surface=w, white_space="", feature=SimpleNamespace(kana=None)) for w in ("Ｍｒ", ".")]
            return [SimpleNamespace(surface=w, white_space=" " if i else "",
                                    feature=SimpleNamespace(kana=readings.get(w), pos1="名詞", pos2="普通名詞"))
                    for i, w in enumerate(text.split())]
        fugashi = SimpleNamespace(Tagger=lambda _: tag)
        with patch.dict(sys.modules, {"unidic": SimpleNamespace(DICDIR="/dic"), "fugashi": fugashi}):
            read = fugashi_unidic.reader(worker_args())
            self.assertEqual(read("ABC Mr. PDF CD"), "トウロクゴ ミスター ピーディーエフ シーディー")
            self.assertEqual(read("Ｍｒ."), "ミスター")

    def test_unidic_defaults_select_and_record_the_requested_dictionary(self):
        with tempfile.TemporaryDirectory() as tmp:
            full, lite = (Path(tmp) / name for name in ('full "辞書"', "lite's 辞書"))
            modules = {"unidic": SimpleNamespace(DICDIR=full), "unidic_lite": SimpleNamespace(DICDIR=lite)}
            for path, version in ((full, "3.1.0"), (lite, "2.1.2")):
                path.mkdir()
                (path / "version").write_text(version)
                (path / "sys.dic").write_bytes(version.encode())
            for name, path in (("fugashi-unidic", full), ("fugashi-unidic-lite", lite)):
                factory = Mock()
                module = reader_module(name)
                args = worker_args()
                with self.subTest(name=name), patch.dict(sys.modules, {**modules, "fugashi": SimpleNamespace(Tagger=factory)}):
                    reader(module, args)
                    options = shlex.split(factory.call_args.args[0])
                    self.assertEqual(options[options.index("-d") + 1], str(path))
                    with patch("yomi_arena.readers.__main__.version", return_value="1"):
                        info = environment(module, args)
                    self.assertEqual(info["packages"]["UniDic dictionary"], (path / "version").read_text())
                    self.assertEqual(info["asset_sha256"]["dic/sys.dic"], digest((path / "sys.dic").read_bytes()))

    def test_ipadic_reads_fullwidth_in_context_and_retries_only_unread_tokens(self):
        tokens = {
            "12月:SSHが": [("12", "*"), ("月", "ツキ"), (":", "*"), ("SSH", "*"), ("が", "ガ")],
            "１２月:ＳＳＨが": [("１２月", "ジュウニガツ"), (":", "*"), ("ＳＳＨ", "*"), ("が", "ガ")],
            "１２月:SSHが": [("１２月", "ジュウニガツ"), (":", "*"), ("SSH", "*"), ("が", "ガ")],
            "ＳＳＨ": [("ＳＳ", "エスエス"), ("Ｈ", "エイチ")],
            "qzx": [("qzx", "*")],
            "ｑｚｘ": [("ｑｚｘ", "*")],
            "3%": [("3", "*"), ("%", "*")],
            "３％": [("３", "サン"), ("％", "パーセント")],
            "YomiArenaを3%": [("YomiArena", "ヨミアリーナ"), ("を", "ヲ"), ("3", "*"), ("%", "*")],
            "YomiArenaを３％": [("YomiArena", "ヨミアリーナ"), ("を", "ヲ"), ("３", "サン"), ("％", "パーセント")],
        }

        def tag(text):
            return [node(s, r) for s, r in tokens[text]]

        fugashi = SimpleNamespace(GenericTagger=lambda args: tag)
        with patch.dict(sys.modules, {"fugashi": fugashi, "ipadic": SimpleNamespace(DICDIR="/dictionary")}):
            read = fugashi_ipadic.reader(worker_args())
            for text in ("12月:SSHが", "１２月:ＳＳＨが"):
                self.assertEqual(read(text), "ジュウニガツ:エスエスエイチガ")
            self.assertEqual(read("qzx"), "ｑｚｘ")
            self.assertEqual(read("3%"), "サンパーセント")
            self.assertEqual(read("YomiArenaを3%"), "ヨミアリーナヲサンパーセント")

    def neologd(self, tags, args=None):
        fugashi = SimpleNamespace(GenericTagger=lambda _: tags.__getitem__)
        with patch.dict(sys.modules, {"fugashi": fugashi}):
            return reader(fugashi_neologd, args or worker_args())

    def test_neologd_keeps_halfwidth_names_and_skips_only_the_symbol_placeholder(self):
        tail = [node("(T_T)", "カオモジ", "記号"), node("顔文字", "カオモジ")]
        tags = {"iPhone 6X(T_T)顔文字": [node("iPhone 6", "アイフォーンシックス"), node("X", "*"), *tail],
                "ｉＰｈｏｎｅ ６Ｘ(T_T)顔文字": [node("ｉＰｈｏｎｅ", "トウロクゴ"), node("６", "ロク", space=" "),
                                          node("Ｘ", "エックス"), *tail],
                "ｉＰｈｏｎｅ": [node("ｉＰｈｏｎｅ", "トウロクゴ")], "iPhone": [node("iPhone", "アイフォン")]}
        read = self.neologd(tags)
        self.assertEqual(normalized(read("ｉＰｈｏｎｅ ６Ｘ(T_T)顔文字")), "アイフォーンシックスエックスカオモジ")
        self.assertEqual(normalized(read("ｉＰｈｏｎｅ")), "トウロクゴ")

    def test_neologd_uses_bracketed_face_entry_and_keeps_other_parenthesized_words(self):
        face = node("（笑）", "カオモジ", "記号")
        company = node("(株)", "カブシキガイシャ")
        laugh = [node("(", "*"), node("笑", "エミ"), node(")", "*")]
        tags = {"（笑）": [face], "（株）": [company], "（笑）(株)": [face, company], "(笑)": laugh,
                "(笑)（株）": [*laugh, node("（", "*"), node("株", "カブ"), node("）", "*")]}
        args = worker_args()
        read = self.neologd(tags, args)
        for text in ["（笑）(株)", "(笑)（株）"]:
            self.assertEqual(normalized(read(text)), "カブシキガイシャ")
            self.assertEqual(args.omitted, ["（笑）"])
        self.assertEqual(normalized(read("(笑)")), "")
        self.assertEqual(args.omitted, ["（笑）"])

    def test_neologd_keeps_original_readings_when_only_punctuation_changes(self):
        # 約物の展開で後続の 2 語が 1 語に変わっても、元の表記で得た読みを使う。
        tags = {"…本日": [node("…", "…"), node("本", "ホン"), node("日", "ニチ")],
                "...本日": [node("...", "*"), node("本日", "ホンジツ")]}
        self.assertEqual(normalized(self.neologd(tags)("…本日")), "ホンニチ")

    def test_neologd_preserves_known_symbols_and_expands_unknown_units(self):
        source = "㊙製品™1㎏…。"
        known = [node("㊙", "マルヒ"), node("製品", "セイヒン"), node("™", "トレードマーク")]
        tags = {source: [*known, node("1", "*"), node("㎏", "*"), node("…。", "サイレンス")],
                "㊙製品™1kg...。": [*known, node("1kg", "イチキログラム"), node("...。", "*")]}
        read = self.neologd(tags)
        self.assertEqual(normalized(read(source)), "マルヒセイヒントレードマークイチキログラム")


class YomikataTests(unittest.TestCase):
    def test_long_text_preserves_context_and_ruby_positions(self):
        model = Mock()
        model.tokenizer.unk_token = "[UNK]"
        model.model.config.max_position_embeddings = 8
        model.tokenizer.encode.side_effect = lambda text: ["CLS", *text.replace("東京都", "東"), "SEP"]
        model.furigana.side_effect = str
        ruby = SimpleNamespace(text="今日", furi="きょう")

        def parse(text):
            groups = [ruby, "は雪。"] if text == "今日は雪。" else [text]
            return SimpleNamespace(groups=groups)

        words = {"株式会社株式会社です": ["株式会社", "株式会社", "です"], "版1,234号": ["版", "1,234", "号"]}

        def tag(text):
            return [SimpleNamespace(surface=w) for w in words.get(text, [text])]

        modules = {
            "yomikata.config.config": SimpleNamespace(ASCII_SPACE_TOKEN="\uffff"),
            "torch": SimpleNamespace(device=str, inference_mode=nullcontext),
            "yomikata.dbert": SimpleNamespace(dBert=lambda **options: model),
            "yomikata.utils": SimpleNamespace(parse_furigana=parse, convert_old_kanji=str),
            "unidic_lite": SimpleNamespace(DICDIR="/lite"),
        }
        with (patch.dict(os.environ), patch.dict(sys.modules, modules),
              patch.object(yomikata_unidic, "unidic_tagger", return_value=tag),
              patch.object(yomikata_unidic, "read_unidic_tokens", lambda t, s, a: s)):
            read = reader(yomikata_unidic, worker_args())
            # 文字数は多くてもトークン数が収まれば、文脈を分断しない。
            self.assertEqual(read("東京都東京都です"), "東京都東京都です")
            model.furigana.assert_called_once_with("東京都東京都です")
            self.assertEqual(read("昨日は雨。  今日は雪。"), "昨日は雨。  きょうは雪。")
            for text in ("「雨。」生魚を買った", "版1,234号", "㍿㍿です", "梅雨。明日、晴れ。冬は雪。", "｛名前｝", "［ＣＬＳ］"):
                self.assertEqual(read(text), text)
            with self.assertRaisesRegex(ValueError, "上限"):
                read("カタカナノナガイゴ")

    def test_model_ruby_offsets_survive_unicode_expansion(self):
        for original, model, span, expected in [
            ("①Ⅱe\u0301今日Ⅱ②", "1IIé今日II2", (4, 6, "きょう"), "①Ⅱe\u0301きょうⅡ②"),
            ("①㍿②", "1株式会社2", (1, 2, "かぶ"), "①かぶ式会社②"),
        ]:
            start, end, kana = span
            forms = yomikata_unidic.dictionary_forms(original, model, [span])
            self.assertEqual("".join(forms[:start]) + kana + "".join(forms[end:]), expected)

    def test_yomikata_preserves_spacing_and_uses_the_selected_lite_dictionary(self):
        model = Mock()
        model.tokenizer.unk_token = "[UNK]"
        model.tokenizer.encode.return_value = [1, 2, 3]
        model.model.config.max_position_embeddings = 512
        model.furigana.return_value = "{生/なま}Cd7%{東}京子滅"
        groups = [SimpleNamespace(text="生", furi="なま"), "Cd7%{東}京子滅"]

        def tag_words(text):
            lookups = {"Cd7%": [("Cd", None), ("7", None), ("%", None)],
                       "Ｃｄ７％": [("Ｃｄ", "シーディー"), ("７", None), ("％", "パーセント")],
                       "①と㊗": [("①", "イチ"), ("と", "ト"), ("㊗", None)],
                       "①と祝": [("①", "イチ"), ("と", "ト"), ("祝", "シュク")],
                       "東": [("東", "ヒガシ")], "京子": [("京子", "キョウコ")], "滅": [("滅", "メツ")]}
            tokens = []
            for i, piece in enumerate(text.split("\uffff")):
                if i:
                    tokens.append(("\uffff", None))
                tokens.extend(lookups[piece])
            return [SimpleNamespace(surface=w, white_space="", feature=SimpleNamespace(kana=k, pos1="記号")) for w, k in tokens]

        factory = Mock(return_value=tag_words)

        with tempfile.TemporaryDirectory() as tmp:
            lite = Path(tmp)
            model_dir = lite / yomikata_unidic.MODEL_DIR
            (lite / "sys.dic").touch()
            modules = {
                "yomikata.config.config": SimpleNamespace(ASCII_SPACE_TOKEN="\uffff"),
                "torch": SimpleNamespace(device=str, inference_mode=nullcontext),
                "yomikata.dbert": SimpleNamespace(dBert=lambda **options: model),
                "yomikata.utils": SimpleNamespace(convert_old_kanji=str,
                                                   parse_furigana=lambda s: SimpleNamespace(groups=groups)),
                "fugashi": SimpleNamespace(Tagger=factory),
                "unidic_lite": SimpleNamespace(DICDIR=lite),
                "unidic": SimpleNamespace(DICDIR=lite / "other"),
            }
            args = worker_args(lite)
            with patch.dict(os.environ), patch.dict(sys.modules, modules):
                read = yomikata_unidic.reader(args)
                self.assertEqual(read("生Cd7% 東\n京子 滅"), "なまシーディー７パーセント ヒガシ キョウコ メツ")
                self.assertIn(str(lite), shlex.split(factory.call_args.args[0]))
                model.furigana.return_value = "1と祝"
                groups[:] = ["1と祝"]
                self.assertEqual(read("①と㊗"), "イチトシュク")
            self.assertEqual(args.assets["dic/sys.dic"], lite / "sys.dic")
            self.assertEqual(args.assets["model_dir/pytorch_model.bin"], model_dir / "pytorch_model.bin")

    def test_yomikata_does_not_apply_ruby_across_a_source_separator(self):
        groups = [SimpleNamespace(text="東西", furi="とうざい"), SimpleNamespace(text="生", furi="なま")]
        utils = SimpleNamespace(parse_furigana=lambda s: SimpleNamespace(groups=groups))
        with patch.dict(sys.modules, {"yomikata.utils": utils}):
            for text in ("東 西 生", "西 東 生", "西東生"):
                with self.subTest(text=text), self.assertRaisesRegex(ValueError, "原文"):
                    yomikata_unidic.ruby_spans(text, "{東西/とうざい}{生/なま}")

    def test_yomikata_returns_unknown_words_to_unidic_with_the_model_ruby_intact(self):
        tokenizer = Mock(unk_token="[UNK]")
        tokenizer.get_added_vocab.return_value = {"今日": 1, "[UNK]": 2}
        tokenizer.tokens_trie.split.return_value = ["今日", "鰤鮟鱇", "[UNK]"]
        tokenizer.word_tokenizer.tokenize.return_value = ["鰤", "鮟鱇"]
        tokenizer.subword_tokenizer.tokenize.return_value = ["[UNK]"]
        annotated = yomikata_unidic.restore_unknown_words("今日鰤鮟鱇[UNK]", "{今日/きょう}[UNK][UNK][UNK]", tokenizer)
        self.assertEqual(annotated, "{今日/きょう}鰤鮟鱇[UNK]")


class OpenJTalkTests(unittest.TestCase):
    def test_plus_enables_tsqyomi_only_for_the_requested_reader(self):
        runtime = SimpleNamespace(InferenceSession=type("Session", (), {}))
        for name, enabled in (("pyopenjtalk-plus", False), ("pyopenjtalk-plus-tsqyomi", True)):
            lib = Mock(OPEN_JTALK_DICT_DIR=b"/dic")
            lib.run_frontend.return_value = []
            args = worker_args()
            with (self.subTest(name=name), patch.dict(os.environ, {"OPEN_JTALK_DICT_DIR": "/external"}),
                  patch.dict(sys.modules, {"onnxruntime": runtime, "pyopenjtalk": lib})):
                read = reader(reader_module(name), args)
                self.assertNotIn("OPEN_JTALK_DICT_DIR", os.environ)
                read("今日")
                lib.run_frontend.assert_called_once_with("今日", use_tsqyomi=enabled)
                if enabled:
                    lib.tsqyomi.load_model.assert_called_once_with(cache_dir=args.cache / "tsqyomi",
                                                                  onnx_providers=["CPUExecutionProvider"])
                else:
                    lib.tsqyomi.load_model.assert_not_called()

    def test_njd_uses_counting_changes_and_preserves_kana_spelling(self):
        from yomi_arena.readers._pyopenjtalk import njd_reading

        args = worker_args()
        for reading, pron, group1, group2, expected in [
            ("イチ", "イッ", "数", "*", "イッ"), ("ホン", "ポン", "接尾", "助数詞", "ポン"),
            ("ヒキ", "ピ’キ", "接尾", "助数詞", "ピキ"), ("チョウ", "チョー", "数", "*", "チョウ"),
            ("ヒョウ", "ピョー", "接尾", "助数詞", "ピョウ"), ("ニ", "ニー", "数", "*", "ニ"),
            ("ガッコウ", "ガッコー", "一般", "*", "ガッコウ"), ("ヘ", "エ", "格助詞", "一般", "ヘ"),
        ]:
            self.assertEqual(njd_reading("例", reading, pron, group1, group2, args), expected)

    def test_open_jtalk_readers_record_only_kanji_omitted_as_pauses(self):
        from yomi_arena.readers._pyopenjtalk import join_readings

        nodes = [dict(string=s, read=r, pron=r, pos=p, pos_group1="*", pos_group2="*")
                 for s, r, p in (("𰻞", "、", "記号"), ("。", "、", "記号"), ("山", "ヤマ", "名詞"))]
        args = worker_args(Path("/envs/haqumei"))
        self.assertEqual(join_readings(nodes, args), "、、ヤマ")
        self.assertEqual(args.omitted, ["𰻞"])

        analyzer = SimpleNamespace(run_frontend_detailed=lambda _: ([SimpleNamespace(**n) for n in nodes], []))
        lib = SimpleNamespace(Haqumei=lambda **kw: analyzer, UnicodeNormalization=SimpleNamespace(Nfc="NFC"))
        with patch.dict(os.environ), patch.dict(sys.modules, {"haqumei": lib}):
            self.assertEqual(reader(haqumei, args)("𰻞。山"), "、、ヤマ")
            self.assertEqual(os.environ["XDG_CACHE_HOME"], "/envs/.cache")
            self.assertEqual(args.omitted, ["𰻞"])

    def test_haqumei_preserves_the_suffix_reading_of_tou(self):
        pairs = [("対応", "一般", "タイオウ"), ("等", "接尾", "トー"), ("等", "一般", "トー"), ("等", "一般", "ナド"), ("塔", "一般", "トー")]
        nodes = [SimpleNamespace(string=s, read=r, pron=r, pos="名詞", pos_group1=g, pos_group2="一般") for s, g, r in pairs]
        morphs = [SimpleNamespace(surface="等", feature=f"等,名詞,{pos},一般,*,*,*,等,{kana},{pron},1/2,C1")
                  for pos, kana, pron in (("接尾", "トウ", "トー"), ("一般", "ナド", "ナド"))]
        lib = SimpleNamespace(Haqumei=lambda **kw: SimpleNamespace(run_frontend_detailed=lambda text: (nodes, morphs)),
                              UnicodeNormalization=SimpleNamespace(Nfc="NFC"))
        with patch.dict(os.environ), patch.dict(sys.modules, {"haqumei": lib}):
            self.assertEqual(haqumei.reader(worker_args(Path("/envs/haqumei")))("対応等等等塔"), "タイオウトウトウナドトー")

    def test_haqumei_keeps_the_converted_part_of_a_dictionary_unknown(self):
        args = worker_args(Path("/envs/haqumei"))
        node = SimpleNamespace(string="〇三航空", read="〇サンコウクウ", pron="〇サンコウクウ",
                               pos_group1="一般", pos_group2="*")
        morph = SimpleNamespace(surface=node.string, feature="〇三航空,名詞,一般,*,*,*,*,*")
        lib = SimpleNamespace(Haqumei=lambda **kw: SimpleNamespace(run_frontend_detailed=lambda text: ([node], [morph])),
                              UnicodeNormalization=SimpleNamespace(Nfc="NFC"))
        with patch.dict(os.environ), patch.dict(sys.modules, {"haqumei": lib}):
            read = haqumei.reader(args)
            self.assertEqual(normalized(read(node.string)), "サンコウクウ")
            self.assertEqual(args.omitted, ["〇"])
            morph.feature += ",マルサンコウクウ,マルサンコウクウ"
            with self.assertRaisesRegex(ValueError, "未変換"):
                normalized(read(node.string))


class ReaderTests(unittest.TestCase):
    def test_sudachi_omits_only_the_placeholder_for_ascii_art(self):
        from yomi_arena.readers._sudachi import dictionary_reader

        def token(surface, reading, pos):
            return SimpleNamespace(surface=lambda: surface, reading_form=lambda: reading,
                                   part_of_speech=lambda: pos, is_oov=lambda: False)
        tokens = [token("です", "デス", ("助動詞", "*")), token("Σ(￣ﾛ￣lll)", "キゴウ", ("補助記号", "ＡＡ")),
                  token("ゞ", "ゞ", ("補助記号", "一般")), token("記号", "キゴウ", ("名詞", "普通名詞")),
                  token("％", "パーセント", ("補助記号", "一般"))]
        tagger = SimpleNamespace(tokenize=lambda text: tokens)
        lib = SimpleNamespace(dictionary=SimpleNamespace(Dictionary=lambda **kw: SimpleNamespace(tokenizer=lambda: tagger)))
        with patch.dict(sys.modules, {"sudachipy": lib}):
            raw = dictionary_reader("full", worker_args())("ですΣ(￣ﾛ￣lll)ゞ記号％")
            self.assertEqual(normalized(raw), "デスキゴウパーセント")

    def test_pykakasi_uses_its_hiragana_reading_for_copied_supplementary_kana(self):
        converter = Mock()
        token = {"orig": "ア𛅧イ", "kana": "ア𛅧イ", "hira": "あんい"}
        converter.convert.return_value = [token]
        args = worker_args()
        with patch.dict(sys.modules, {"pykakasi": SimpleNamespace(kakasi=lambda: converter)}):
            read = pykakasi.reader(args)
            self.assertEqual(normalized(read("ア𛅧イ")), "アンイ")
            self.assertEqual(args.omitted, [])
            token["orig"] = "別"
            with self.assertRaisesRegex(ValueError, "補助平面の仮名 '𛅧'"):
                normalized(read("別"))
            token.update(orig="𛅤", kana="𛅤", hira="𛅐")
            with self.assertRaisesRegex(ValueError, "補助平面の仮名"):
                normalized(read("𛅤"))

    def test_pykakasi_preserves_words_across_emoji_and_line_breaks(self):
        # pykakasi 2.3 は仮名の後に制御文字や絵文字があると、その仮名をもう一度出力する。
        tokens = {"学校へ": "ガッコウヘ", "行く": "イク", "ガス": "ガス", "\n": ""}
        outputs = {"学校へ\n行く😀ガス": ["学校へ", "\n", "学校へ", "行く", "行く", "ガス"],
                   "行く😀ガス": ["行く", "行く", "ガス"], "😀ガス": ["ガス"], "😀": [], "ガス": ["ガス"]}
        converter = Mock()
        converter.convert.side_effect = lambda span: [{"orig": t, "kana": tokens[t]} for t in outputs[span]]
        with patch.dict(sys.modules, {"pykakasi": SimpleNamespace(kakasi=lambda: converter)}):
            self.assertEqual(normalized(pykakasi.reader(worker_args())("学校へ\n行く😀カ\u3099ス")), "ガッコウヘイクガス")

    def test_pykakasi_records_unsupported_kanji_but_rejects_unrelated_output(self):
        args = worker_args()
        miya = {"orig": "宮", "kana": "ミヤ"}
        outputs = {"宮﨑": [miya, miya], "﨑": []}
        converter = SimpleNamespace(convert=outputs.__getitem__)
        with patch.dict(sys.modules, {"pykakasi": SimpleNamespace(kakasi=lambda: converter)}):
            read = pykakasi.reader(args)
            self.assertEqual(normalized(read("宮﨑")), "ミヤ")
            self.assertEqual(args.omitted, ["﨑"])
            outputs["﨑"] = [miya]
            with self.assertRaisesRegex(ValueError, "対応しません"):
                read("﨑")

    def test_pykakasi_skips_unread_face_marks_and_preserves_surrounding_words(self):
        left = {"orig": "東京", "kana": "トウキョウ"}
        right = {"orig": "大阪", "kana": "オオサカ"}
        for char in ("ﾟ", "𛅧", "カ"):
            text = f"東京{char}大阪"
            outputs = {text: [left, left, right], char + "大阪": [right], char: [], "大阪": [right]}
            converter = SimpleNamespace(convert=outputs.__getitem__)
            with self.subTest(char=char), patch.dict(sys.modules, {"pykakasi": SimpleNamespace(kakasi=lambda: converter)}):
                args = worker_args()
                read = pykakasi.reader(args)
                if char == "カ":
                    with self.assertRaisesRegex(ValueError, "仮名 'カ' の読みを返しませんでした"):
                        read(text)
                else:
                    self.assertEqual(normalized(read(text)), "トウキョウオオサカ")
                    self.assertEqual(args.omitted, ["𛅧"] if char == "𛅧" else [])

    def test_mecari_preserves_boundaries_and_records_only_unread_words(self):
        analyzer = Mock()
        analyzer.read_with_unknowns.side_effect = [("あ い う ", ["𠀋", "█", "𠀋"]), ("きょうは", [])]
        args = worker_args()
        with patch.dict(sys.modules, {"pymecari_readings": SimpleNamespace(Mecari=lambda: analyzer)}):
            read = reader(reader_module("mecari"), args)
            self.assertEqual(read("あ𠀋い█う𠀋"), "あ い う ")
            self.assertEqual(args.omitted, ["𠀋", "𠀋"])
            self.assertEqual(normalized(read("今日は")), "キョウハ")
            self.assertEqual(args.omitted, [])

    def test_jumanpp_preserves_line_boundaries_and_uses_dictionary_width(self):
        analyzer = Mock()
        analyzer.apply_to_sentence.return_value.morphemes = []
        with patch.dict(sys.modules, {"rhoknp": SimpleNamespace(Jumanpp=Mock(return_value=analyzer))}):
            read = jumanpp.reader(worker_args(timeout_seconds=40.5))
        read("# ABCﾏｰﾄへ\r\n行った。")
        analyzer.apply_to_sentence.assert_called_once_with("＃　ＡＢＣマートへ　行った。", timeout=41)
        read("雨｡\r\n雪!\n風？\u2028晴れ。 次は曇り。")
        analyzer.apply_to_sentence.assert_called_with("雨。雪！風？晴れ。　次は曇り。", timeout=41)

    def test_jumanpp_records_missing_readings_and_rejects_unexplained_kanji(self):
        args = worker_args()
        unknown = SimpleNamespace(text="痤瘡", reading="痤瘡", lemma="痤瘡", canon=None)
        analyzer = Mock()
        analyzer.apply_to_sentence.return_value.morphemes = [unknown, SimpleNamespace(text="です", reading="です")]
        with patch.dict(sys.modules, {"rhoknp": SimpleNamespace(Jumanpp=Mock(return_value=analyzer))}):
            read = jumanpp.reader(args)
        self.assertEqual(normalized(read("痤瘡です")), "デス")
        self.assertEqual(args.omitted, ["痤瘡"])
        for suffix, expected in (("", "ピリ"), ("な", "ピリナ"), ("で", "ピリデ")):
            word = SimpleNamespace(text="ピリ辛" + suffix, reading="ぴり辛" + suffix, lemma="ピリ辛だ",
                                   semantics={}, canon="ピリ辛だ/ぴり辛だ")
            args.omitted.clear()
            self.assertEqual(normalized(jumanpp.morpheme_reading(word, args)), expected)
            self.assertEqual(args.omitted, ["辛"])
        for surface, canon in (("痤瘡", None), ("痤錯", "痤錯/ざそう"), ("痤瘡", "痤錯/ざ錯だ")):
            word = SimpleNamespace(text=surface, reading="ざ錯な", lemma=surface, semantics={}, canon=canon)
            with self.assertRaisesRegex(ValueError, "未変換"):
                normalized(jumanpp.morpheme_reading(word, args))

    def test_jumanpp_recovers_an_explicit_base_reading_only_for_the_base_form(self):
        args = worker_args()
        for surface, lemma, canon, expected in (("合鴨", "合鴨", "アイガモ/アイガモ", "アイガモ"),
                                               ("来る", "来る", "来る/くる", "クル"),
                                               ("来て", "来る", "来る/くる", "テ")):
            with self.subTest(surface=surface):
                m = SimpleNamespace(text=surface, reading=surface, lemma=lemma, canon=canon)
                self.assertEqual(normalized(jumanpp.morpheme_reading(m, args)), expected)
        self.assertEqual(args.omitted, ["来"])
