from ._sudachi import dictionary_reader

PACKAGES = ("sudachipy", "sudachidict-small")
LABEL = "SudachiPy (small)"


def reader(args):
    return dictionary_reader("small", args)
