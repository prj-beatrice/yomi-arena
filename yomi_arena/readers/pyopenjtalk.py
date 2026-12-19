from ._pyopenjtalk import install_dictionary, join_readings, standard_frontend

PACKAGES = ("pyopenjtalk",)
PIP_INSTALLS = (("pyopenjtalk>=0.4.1",),)


def install(setup):
    setup.pip(env=setup.native_build_env())
    install_dictionary(setup)


def reader(args):
    analyze = standard_frontend(args)
    return lambda text: join_readings(analyze(text), args)
