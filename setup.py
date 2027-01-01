from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext
import numpy
import os
import shutil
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
X86_KERNELS = {
    'avx2': ['-mavx2'],
    'avx512': [
        '-mavx512f', '-mavx512dq', '-mavx512vl', '-mavx512bw', '-mprefer-vector-width=512',
    ],
}
KERNEL_FLAGS = [
    '-O3', '-fno-fast-math', '-fno-math-errno', '-fno-trapping-math', '-ffp-contract=off',
]


def find_clang_cl(cl):
    """Find clang-cl, which is used for the kernels on windows.

    Visual Studio does not vectorize the kernels well, but its compiler can be used together
    with clang-cl. This can be set with the HPGEOM_CLANG_CL environment variable, to either the
    path of clang-cl or to "none". If it is not set and clang-cl is not found then there are only
    baseline kernels, which are slower but give the same results.

    Parameters
    ----------
    cl : `str`
        Path of the Visual Studio compiler.

    Returns
    -------
    clang_cl : `str` or `None`
    """
    name = os.environ.get('HPGEOM_CLANG_CL', '')
    if name.lower() == 'none':
        return None

    paths = [os.path.join(os.environ.get('ProgramFiles', r'C:\Program Files'), 'LLVM', 'bin')]
    # The optional component of Visual Studio; cl is VC/Tools/MSVC/<version>/bin/Host*/x64/cl.exe
    tools = os.path.abspath(os.path.join(os.path.dirname(cl), *['..'] * 5))
    paths.append(os.path.join(tools, 'Llvm', 'x64', 'bin'))

    clang_cl = shutil.which(name or 'clang-cl')
    if clang_cl is None:
        clang_cl = shutil.which(name or 'clang-cl', path=os.pathsep.join(paths))
    if clang_cl is None and name:
        raise RuntimeError(f'HPGEOM_CLANG_CL is set to "{name}", which was not found.')
    return clang_cl


class build_ext_kernels(build_ext):
    """Compile the vectorized kernels for each instruction set, with their own flags."""
    def build_extension(self, ext):
        # The name of the platform is checked because universal2 builds are for two architectures.
        is_x86 = sysconfig.get_platform().endswith(('x86_64', 'amd64'))
        kernels = dict(KERNELS)
        flags = KERNEL_FLAGS
        msvc_cl = None

        if self.compiler.compiler_type == 'msvc':
            if not self.compiler.initialized:
                self.compiler.initialize(self.plat_name)
            clang_cl = find_clang_cl(self.compiler.cc) if is_x86 else None
            print(f'Compiler for the vectorized kernels: {clang_cl or self.compiler.cc}')
            if clang_cl is None:
                flags = []
            else:
                kernels.update(X86_KERNELS)
                msvc_cl, self.compiler.cc = self.compiler.cc, clang_cl
        else:
            if is_x86:
                kernels.update(X86_KERNELS)
            # Compilers have different defaults for this, which would make the results depend
            # on the compiler on platforms where fused multiply-add is always available.
            ext.extra_compile_args = ['-ffp-contract=off']

        try:
            ext.extra_objects = []
            for name, arch_flags in kernels.items():
                args = flags + arch_flags
                if msvc_cl is not None:
                    args = ['--target=x86_64-pc-windows-msvc'] + [f'/clang:{arg}' for arg in args]
                ext.extra_objects += self.compiler.compile(
                    ['hpgeom/hpgeom_vectorized.c'],
                    output_dir=os.path.join(self.build_temp, name),
                    macros=[('HPG_KERNELS', name)],
                    extra_postargs=args,
                    depends=['hpgeom/hpgeom_vectorized.h', 'hpgeom/hpgeom_math.h',
                             'hpgeom/healpix_geom.h'],
                )
        finally:
            if msvc_cl is not None:
                self.compiler.cc = msvc_cl

        if len(kernels) > 1:
            ext.define_macros = [('HPG_X86_KERNELS', '1')]
        super().build_extension(ext)


setup(
    ext_modules=[ext],
    cmdclass={'build_ext': build_ext_kernels},
)
