import shlex
from pathlib import Path


def dictionary_files(directory):
    root = Path(directory)
    return {f"dic/{p.name}": p for name in ("sys.dic", "unk.dic", "matrix.bin", "char.bin", "dicrc")
            if (p := root / name).is_file()}


def open_tagger(args, factory):
    args.assets = dictionary_files(args.dic)
    return factory(shlex.join(["-r", "/dev/null", "-d", str(args.dic)]))
