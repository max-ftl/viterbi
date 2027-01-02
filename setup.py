from setuptools import Extension, setup
import numpy as np

setup(
    ext_modules = [
        Extension(
            name = "viterbi._native",
            sources = [ "viterbi_python.c" ],
            include_dirs = [np.get_include()],
            )
        ]
    )
