from setuptools import setup, Extension
import numpy

ext = Extension(
    "unpack14be",
    sources=["unpack14be.c"],
    include_dirs=[numpy.get_include()],
)

setup(
    name="unpack14be",
    version="0.1",
    ext_modules=[ext],
)
