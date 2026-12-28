"""Creation of the Cython extension modules of QmeQ."""

import os
import sys

from setuptools import Extension

# Hide the NumPy C API that NumPy 1.7 deprecated, which the extensions do not
# use. Otherwise older NumPy versions warn about it in every extension
NUMPY_MACROS = [('NPY_NO_DEPRECATED_API', 'NPY_1_7_API_VERSION')]


def cython_major_version():
    """Major version of the installed Cython, or 0 if Cython is not installed."""
    try:
        from Cython import __version__
    except ImportError:
        return 0
    return int(__version__.split('.')[0])


class CythonExtensionCreator:
    """
    Create the extension modules of QmeQ.

    1. If Cython 3 or newer is installed, it generates the *.c files.
    2. Otherwise already Cython generated *.c files are used.
    3. If the option '--cython' is specified, Cython 3 or newer is required.
    """

    # The *.c files, which Cython generates from the *.pyx files, or from the
    # *.py files, if they are written in the Python syntax of Cython 3
    file_list = (
        'src/qmeq/indexing.c',
        'src/qmeq/helpers.c',
        'src/qmeq/operators.c',
        'src/qmeq/qdot.c',
        'src/qmeq/rotation.c',
        'src/qmeq/leadstun.c',
        'src/qmeq/baths.c',
        'src/qmeq/approach/c_aprclass.c',
        'src/qmeq/approach/c_kernel_handler.c',
        'src/qmeq/approach/sweep.c',
        # base
        'src/qmeq/approach/base/c_pauli.c',
        'src/qmeq/approach/base/c_lindblad.c',
        'src/qmeq/approach/base/c_redfield.c',
        'src/qmeq/approach/base/c_neumann1.c',
        'src/qmeq/approach/base/c_neumann2.c',
        'src/qmeq/approach/base/c_RTD.c',
        'src/qmeq/approach/base/c_landauer_buttiker.c',
        'src/qmeq/specfunc/c_specfunc.c',
        # elph
        'src/qmeq/approach/elph/c_pauli.c',
        'src/qmeq/approach/elph/c_lindblad.c',
        'src/qmeq/approach/elph/c_redfield.c',
        'src/qmeq/approach/elph/c_neumann1.c',
        'src/qmeq/specfunc/c_specfunc_elph.c',
        # wrappers
        'src/qmeq/wrappers/c_lapack.c',
        'src/qmeq/wrappers/c_mytypes.c',
    )

    def __init__(self, sysargv):
        self.sysargv = sysargv

    def get_ext_modules(self):
        """Generate the C extensions."""
        c_files_exist = all(os.path.isfile(f) for f in self.file_list)

        # The NumPy 2 Cython headers require Cython 3, so older versions of
        # Cython cannot generate the *.c files
        cython_3 = cython_major_version() >= 3

        # Regenerate the *.c files whenever Cython 3 is available (it is a
        # build requirement), since shipped *.c files only compile against the
        # NumPy version they were generated with
        use_cython = self.check_and_remove_cython_option() or cython_3

        if c_files_exist and not use_cython:
            return self.create_ext('.c')

        if not cython_3:
            sys.exit('error: Cython 3 or newer is needed to generate the C files of QmeQ')
        from Cython.Build import cythonize

        return cythonize(self.create_ext())

    def check_and_remove_cython_option(self):
        """Check if the option '--cython' is specified and remove it."""
        if '--cython' in self.sysargv:
            self.sysargv.remove('--cython')
            return True
        return False

    def create_ext(self, file_ext=None):
        """
        Create the extensions from the source files ending with file_ext.

        By default the source is the *.pyx file, or the *.py file if there is no
        *.pyx file.
        """
        ext = []
        for c_file in self.file_list:
            file_base = c_file[:-2]
            if file_ext is None:
                source = file_base + ('.pyx' if os.path.isfile(file_base + '.pyx') else '.py')
            else:
                source = file_base + file_ext
            module_name = file_base[len('src/') :].replace('/', '.')
            ext.append(Extension(module_name, [source], define_macros=NUMPY_MACROS))
        return ext
