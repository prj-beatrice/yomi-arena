from ._sudachi import dictionary_reader

PACKAGES = ("sudachipy", "sudachidict-full")
LABEL = "SudachiPy (full)"


def reader(args):
    return dictionary_reader("full", args)
