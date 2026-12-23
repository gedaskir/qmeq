"""Build command that compiles the QmeQ extensions with OpenMP."""

import os
import shlex
import sys
import tempfile

from setuptools.command.build_ext import build_ext
from setuptools.errors import CompileError, LinkError


OPENMP_TEST_PROGRAM = """\
#include <omp.h>

int main(void)
{
    return omp_get_max_threads() > 0 ? 0 : 1;
}
"""

OPENMP_ERROR = """\
QmeQ requires OpenMP, but the C compiler cannot build a program with it.
On Linux use GCC, or clang together with the libomp development package.
On macOS install libomp for Apple clang (brew install libomp), and set
QMEQ_LIBOMP_PREFIX if libomp is not installed with Homebrew. Alternatively,
use GCC from Homebrew, for example CC=gcc-15.
On Windows use Microsoft Visual C++."""


def openmp_flag_candidates(compiler):
    """
    Compiler and linker flags for OpenMP to try, in order of preference.

    GCC accepts -fopenmp. Apple clang does not, but it can use the libomp
    runtime (QMEQ_LIBOMP_PREFIX or Homebrew) through the preprocessor.
    """
    if compiler.compiler_type == 'msvc':
        return [(['/openmp'], [])]
    candidates = [(['-fopenmp'], ['-fopenmp'])]
    if sys.platform == 'darwin':
        prefix = os.environ.get('QMEQ_LIBOMP_PREFIX')
        prefixes = ([prefix] if prefix else
                    ['/opt/homebrew/opt/libomp', '/usr/local/opt/libomp'])
        for prefix in prefixes:
            if os.path.isfile(os.path.join(prefix, 'include', 'omp.h')):
                lib = os.path.join(prefix, 'lib')
                compile_args = ['-Xpreprocessor', '-fopenmp', '-I' + os.path.join(prefix, 'include')]
                link_args = ['-L' + lib, '-lomp', '-Wl,-rpath,' + lib]
                candidates.append((compile_args, link_args))
    return candidates


def openmp_works(compiler, compile_args, link_args):
    """Check if a test program compiles and links with the OpenMP flags."""
    # Link for the same architectures as the extensions (macOS)
    compiler_so = getattr(compiler, 'compiler_so', [])
    pre_args = []
    for i, arg in enumerate(compiler_so[:-1]):
        if arg == '-arch':
            pre_args += ['-arch', compiler_so[i + 1]]
    # setuptools passes LDFLAGS to the linker of the extensions, but not to
    # the linker of executables, so pass them here. They can locate an OpenMP
    # runtime outside the default library paths
    if compiler.compiler_type == 'unix':
        pre_args += shlex.split(os.environ.get('LDFLAGS', ''))
    with tempfile.TemporaryDirectory() as tmp_dir:
        source = os.path.join(tmp_dir, 'openmp_test.c')
        with open(source, 'w') as f:
            f.write(OPENMP_TEST_PROGRAM)
        try:
            objects = compiler.compile([source], output_dir=tmp_dir,
                                       extra_postargs=compile_args)
            compiler.link_executable(objects, 'openmp_test',
                                     output_dir=tmp_dir,
                                     extra_preargs=pre_args,
                                     extra_postargs=link_args)
        except (CompileError, LinkError):
            return False
    return True


class BuildExtOpenMP(build_ext):
    """Build the extensions with the OpenMP flags that the C compiler accepts."""

    def build_extensions(self):
        for compile_args, link_args in openmp_flag_candidates(self.compiler):
            print(f'Checking OpenMP with compiler flags {compile_args} and linker flags {link_args}',
                  flush=True)
            if openmp_works(self.compiler, compile_args, link_args):
                break
        else:
            raise CompileError(OPENMP_ERROR)
        for ext in self.extensions:
            ext.extra_compile_args = ext.extra_compile_args + compile_args
            ext.extra_link_args = ext.extra_link_args + link_args
        super().build_extensions()
