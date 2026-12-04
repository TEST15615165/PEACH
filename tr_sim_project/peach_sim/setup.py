import os
from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

ext_modules = [
    Pybind11Extension(
        "peach_physics",
        ["engine.cpp"],
        cxx_std=17,
        extra_compile_args=["/O2", "/fp:fast"],
    ),
]

setup(
    name="peach_physics",
    version="0.1.0",
    description="Peach (momo-01) 3D fixed-step TalesRunner character physics",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
)
