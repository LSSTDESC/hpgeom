from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext
import numpy
import sys


libraries = []
if sys.platform == 'win32':
    # Windows: no pthread library needed, use native threads
    pass
else:
    # Linux/macOS: link with pthread
    libraries.append('pthread')


ext = Extension(
    "hpgeom._hpgeom",
    [
        "hpgeom/hpgeom_stack.c",
        "hpgeom/hpgeom_utils.c",
        "hpgeom/healpix_geom.c",
        "hpgeom/hpgeom.c",
        "hpgeom/frames.c",
    ],
    include_dirs=[numpy.get_include()],
    libraries=libraries,
)


class build_ext_vectorized(build_ext):
    """Compile the vectorized kernels with their own flags.

    These flags are not used for the other files because they would change the rounding.
    """
    def build_extension(self, ext):
        if self.compiler.compiler_type == 'msvc':
            flags = []
        else:
            flags = ['-O3', '-fno-math-errno', '-fno-trapping-math', '-ffp-contract=off']
        ext.extra_objects = self.compiler.compile(
            ['hpgeom/hpgeom_vectorized.c'],
            output_dir=self.build_temp,
            extra_postargs=flags,
            depends=['hpgeom/hpgeom_vectorized.h', 'hpgeom/healpix_geom.h'],
        )
        super().build_extension(ext)


setup(
    ext_modules=[ext],
    cmdclass={'build_ext': build_ext_vectorized},
)
