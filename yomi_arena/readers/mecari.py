from ._kana import unread_char

PACKAGES = ("pymecari-readings",)
LABEL = "Mecari"
WHEEL = (
    "https://github.com/prj-beatrice/pymecari-readings/releases/download/v0.1.1/"
    "pymecari_readings-0.1.1-cp312-abi3-manylinux_2_38_x86_64.whl"
    "#sha256=41d4c86670f672ee5f5086f731ed2ad70493f9474e5a7acc8580ef6d6acbbce1"
)
PIP_INSTALLS = ((WHEEL,),)


def reader(args):
    from pymecari_readings import Mecari

    analyzer = Mecari()

    def read(text):
        raw, unknowns = analyzer.read_with_unknowns(text)
        args.omitted.extend(word for word in unknowns if any(map(unread_char, word)))
        return raw

    return read
