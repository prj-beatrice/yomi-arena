from ._kana import is_supplementary_kana, omit_copied_chars, unread_char, unread_surface


def dictionary_reader(name, args):
    from sudachipy import dictionary

    tagger = dictionary.Dictionary(dict=name).tokenizer()

    def read(text):
        parts = []
        for token in tagger.tokenize(text):
            reading = token.reading_form()
            if reading == "キゴウ" and token.part_of_speech()[0] in {"空白", "補助記号", "記号"}:
                reading = unread_surface(token.surface(), args, artwork=token.part_of_speech()[1] == "ＡＡ")
            elif not reading:
                reading = unread_surface(token.surface(), args)
            elif token.is_oov() and any(map(unread_char, reading)):
                if any(map(is_supplementary_kana, reading)):
                    reading = omit_copied_chars(token.surface(), reading, args)
                elif reading in (token.surface(), token.normalized_form()):
                    reading = unread_surface(token.surface(), args)
            parts.append(reading)
        return "".join(parts)

    return read
