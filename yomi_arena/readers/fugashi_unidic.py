import subprocess

from ._fugashi import unidic_reader, unidic_versions as native_versions

PACKAGES = ("fugashi", "unidic")
LABEL = "Fugashi (UniDic)"


def install(setup):
    setup.pip()
    subprocess.run([setup.python, "-I", "-m", "unidic", "download"], check=True)
    subprocess.run([setup.python, "-I", "-c", "import fugashi, shlex, unidic; "
                    "fugashi.Tagger(shlex.join(['-r', '/dev/null', '-d', unidic.DICDIR]))"], check=True)


def reader(args):
    from unidic import DICDIR

    args.dic = DICDIR
    return unidic_reader(args)
