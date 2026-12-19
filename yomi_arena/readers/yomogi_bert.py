from ._yomogi import PACKAGES, PIP_INSTALLS, model_reader

LABEL = "Yomogi (2.0-bert)"


def reader(args):
    return model_reader("2.0-bert", args)
