import os
import re
import unicodedata
from itertools import accumulate, pairwise

from ._fugashi import read_unidic_tokens, unidic_tagger, unidic_versions as native_versions

PACKAGES = ("fugashi", "unidic-lite", "yomikata", "transformers", "torch")
LABEL = "yomikata (UniDic-lite)"
# 上流には学習用・ウェブアプリ用の依存もあるため、CPU 推論に必要なものだけを入れる。
PIP_INSTALLS = (
    ("--default-index", "https://download.pytorch.org/whl/cpu", "torch==2.6.0"),
    ("--no-deps", "yomikata==0.0.4"),
    ("numpy<2", "fugashi", "unidic-lite", "transformers==4.46.3", "rich", "pynvml==11.4.1",
     "speach==0.1a15.post1", "chirptext==0.2a6.post2", "jaconv==0.3"),
)
MODEL_DIR = "dbert-artifacts"
MODEL_FILES = ("pytorch_model.bin", "config.json", "label_encoder.json", "heteronyms.json",
               "vocab.txt", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json")
YOMIKATA = ("https://github.com/passaglia/yomikata/releases/download/0.0.1-alpha/dbert-artifacts.tar.gz",
            "b0d1dd9e5b4f99499e42b5cce03c5c8ccd11433d0582aaa1979a2396ccf5ce01")
SENTENCE_END = re.compile(r"[。!?]+[」』)】〉》”’]*|[\r\n]+")
CLAUSE_END = re.compile(r"、|[,:](?!\d)|;|\s+")


def install(setup):
    setup.pip()
    setup.install_archive(YOMIKATA, MODEL_DIR)


def split_point(text, tagger):
    """文末、読点・空白、形態素の順に、中央に近い切れ目を探す。"""
    def nearest(ends):
        return min((i for i in ends if 0 < i < len(text)), key=lambda i: abs(2 * i - len(text)), default=None)

    for pattern in (SENTENCE_END, CLAUSE_END):
        end = nearest(m.end() for m in pattern.finditer(text))
        if end is not None:
            return end
    return nearest(accumulate(len(word.surface) for word in tagger(text)))


def restore_unknown_words(text, annotated, tokenizer):
    # dBert と同じ順で追加語彙、形態素、WordPiece をたどり、未知語になる直前の表記を拾う。
    added = tokenizer.get_added_vocab()
    unknown = tokenizer.unk_token
    words = []
    for span in tokenizer.tokens_trie.split(text):
        if span == unknown:
            words.append(span)
        elif span not in added:
            for word in tokenizer.word_tokenizer.tokenize(span):
                if tokenizer.subword_tokenizer.tokenize(word) == [unknown]:
                    words.append(word)

    parts = annotated.split(unknown)
    if len(words) != len(parts) - 1:
        raise ValueError("yomikata の未知語を原文に対応づけられません")
    return parts[0] + "".join(word + tail for word, tail in zip(words, parts[1:]))


def ruby_spans(text, annotated):
    """dBert が付けたルビの位置を、空白を含む原文の文字位置に戻す。"""
    from yomikata.utils import parse_furigana

    positions = [i for i, char in enumerate(text) if not char.isspace()]
    compact = "".join(text[i] for i in positions)
    offset = 0
    spans = []
    for group in parse_furigana(annotated).groups:
        plain = isinstance(group, str)
        surface = group.replace("{", "").replace("}", "") if plain else group.text
        surface = "".join(surface.split())
        if not compact.startswith(surface, offset):
            raise ValueError(f"yomikata の出力 {surface!r} が原文に対応しません")
        if not plain and surface:
            start = positions[offset]
            if not text.startswith(surface, start):
                raise ValueError(f"yomikata のルビ {surface!r} が原文の空白をまたいでいます")
            spans.append((start, start + len(surface), group.furi))
        offset += len(surface)
    if offset != len(compact):
        raise ValueError("yomikata の出力に原文の末尾がありません")
    return spans


def dictionary_forms(text, nfkc, rubies):
    """モデルの文字位置を保ったまま、UniDic に渡す各区間を元の表記に戻す。"""
    if text == nfkc:
        return text

    def boundaries(s):
        # NFKD に分解したときの累計文字数は、元の表記と NFKC の表記で対応する。
        lengths = (len(unicodedata.normalize("NFKD", c)) for c in s)
        return {n: i for i, n in enumerate(accumulate(lengths, initial=0))}

    source, model = boundaries(text), boundaries(nfkc)
    cuts = {i for start, end, _ in rubies for i in (start, end)}
    forms = list(nfkc)
    for left, right in pairwise(sorted(source.keys() & model.keys())):
        start, end = model[left], model[right]
        # 1文字を展開した途中にルビの端がある場合だけ、その文字は展開した表記を使う。
        if cuts.isdisjoint(range(start + 1, end)):
            forms[start:end] = [text[source[left]:source[right]]] + [""] * (end - start - 1)
    return forms


def reader(args):
    from unidic_lite import DICDIR

    # Transformers が組み立てる MeCab の引数では、辞書パス内の二重引用符が失われる。
    if '"' in str(DICDIR):
        raise ValueError('yomikata の UniDic パスに半角の二重引用符 (") があります。'
                         f'二重引用符を含まない場所に Python 環境を作成してください: {DICDIR}')

    # OpenMP の待機方法は PyTorch を読み込む前に指定する。
    os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
    import torch
    from yomikata.config.config import ASCII_SPACE_TOKEN
    from yomikata.dbert import dBert
    from yomikata.utils import convert_old_kanji

    model_dir = args.cache / MODEL_DIR
    model = dBert(device=torch.device("cpu"), artifacts_dir=model_dir)
    model.max_length = model.model.config.max_position_embeddings
    args.dic = DICDIR
    tagger = unidic_tagger(args)
    args.assets.update({f"model_dir/{name}": model_dir / name for name in MODEL_FILES})

    def standard_form(text):
        return convert_old_kanji(unicodedata.normalize("NFKC", text))

    def dictionary_words(text):
        words = tagger(text)
        if standard_form(text) == text:
            return words
        # 「①」の辞書読みを優先し、「㊗」のように読みがない語だけモデル用表記で引く。
        spelling = "".join(w.white_space + (standard_form(w.surface) if w.feature.kana in (None, "", "*") else w.surface)
                           for w in words)
        return words if spelling == text else tagger(spelling)

    def read_plain(text):
        # 上流と同じ空白用トークンで境界を保ち、前後の文脈を一度に UniDic に渡す。
        if not text:
            return ""
        marked = re.sub(r"\s", ASCII_SPACE_TOKEN, text)
        return read_unidic_tokens(dictionary_words, marked, args).replace(ASCII_SPACE_TOKEN, " ")

    def annotate(text, offset):
        # 原文が256字以内でも、互換文字の展開でモデルの入力上限を超えることがある。
        if len(model.tokenizer.encode(text)) <= model.max_length:
            with torch.inference_mode():
                annotated = model.furigana(text)
            if model.tokenizer.unk_token in annotated:
                annotated = restore_unknown_words(text, annotated, model.tokenizer)
            for start, end, kana in ruby_spans(text, annotated):
                yield offset + start, offset + end, kana
            return
        end = split_point(text, tagger)
        if end is None:
            raise ValueError("yomikata の入力上限を超えた語を分割できません")
        left, right = text[:end].rstrip(), text[end:].lstrip()
        yield from annotate(left, offset)
        yield from annotate(right, offset + len(text) - len(right))

    def read(text):
        nfkc = unicodedata.normalize("NFKC", text)
        # dBert が原文のルビ記号や開始・終了トークンを消さないよう、括弧の位置に空白を渡す。
        model_text = convert_old_kanji(nfkc).replace("{", " ").replace("}", " ")
        model_text = re.sub(r"\[(CLS|SEP)\]", r" \1 ", model_text)
        rubies = list(annotate(model_text, 0))
        if not rubies:
            return read_plain(text)
        forms = dictionary_forms(text, nfkc, rubies)
        parts = []
        last = 0
        for start, end, kana in rubies:
            parts.extend((read_plain("".join(forms[last:start])), kana))
            last = end
        return "".join(parts) + read_plain("".join(forms[last:]))

    return read
