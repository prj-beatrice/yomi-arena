from ._fugashi import unidic_reader, unidic_versions as native_versions

PACKAGES = ("fugashi", "unidic-lite")
LABEL = "Fugashi (UniDic-lite)"


def reader(args):
    from unidic_lite import DICDIR

    args.dic = DICDIR
    return unidic_reader(args)
