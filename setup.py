from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext
import numpy
import os
import sys
import sysconfig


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
        "hpgeom/hpgeom_dispatch.c",
    ],
    include_dirs=[numpy.get_include()],
    libraries=libraries,
)


# The vectorized kernels are compiled once for each of these instruction sets, and the best one
# for the cpu is selected at runtime. All of them must give identical results, which means that
# the compiler cannot be allowed to rearrange the math or to use fused multiply-add. This is
# also why the AVX2 kernels are not compiled with -mfma.
KERNELS = {'baseline': []}
# The name of the platform is checked because universal2 builds are for two architectures.
if sysconfig.get_platform().endswith(('x86_64', 'amd64')) and sys.platform != 'win32':
    KERNELS['avx2'] = ['-mavx2']
    KERNELS['avx512'] = [
        '-mavx512f', '-mavx512dq', '-mavx512vl', '-mavx512bw', '-mprefer-vector-width=512',
    ]


class build_ext_kernels(build_ext):
    """Compile the vectorized kernels for each instruction set, with their own flags."""
    def build_extension(self, ext):
        if self.compiler.compiler_type == 'msvc':
            flags = []
        else:
            flags = ['-O3', '-fno-fast-math', '-fno-math-errno', '-fno-trapping-math',
                     '-ffp-contract=off']
            # Compilers have different defaults for this, which would make the results depend
            # on the compiler on platforms where fused multiply-add is always available.
            ext.extra_compile_args = ['-ffp-contract=off']

        ext.extra_objects = []
        for name, arch_flags in KERNELS.items():
            ext.extra_objects += self.compiler.compile(
                ['hpgeom/hpgeom_vectorized.c'],
                output_dir=os.path.join(self.build_temp, name),
                macros=[('HPG_KERNELS', name)],
                extra_postargs=flags + arch_flags,
                depends=['hpgeom/hpgeom_vectorized.h', 'hpgeom/hpgeom_math.h', 'hpgeom/healpix_geom.h'],
            )
        if len(KERNELS) > 1:
            ext.define_macros = [('HPG_X86_KERNELS', '1')]
        super().build_extension(ext)


setup(
    ext_modules=[ext],
    cmdclass={'build_ext': build_ext_kernels},
)
