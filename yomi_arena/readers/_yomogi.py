import os

PACKAGES = ("yomogi",)
PIP_INSTALLS = (("yomogi==2.0.0",),)


def model_reader(version, args):
    os.environ["XDG_CACHE_HOME"] = str(args.cache)
    from yomogi import Yomogi

    model = Yomogi(version)
    filename = f"{version}.yomogi"
    args.assets[filename] = args.cache / "yomogi" / filename
    return model.read
