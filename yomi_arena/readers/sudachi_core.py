from ._sudachi import dictionary_reader

PACKAGES = ("sudachipy", "sudachidict-core")
LABEL = "SudachiPy (core)"


def reader(args):
    return dictionary_reader("core", args)
