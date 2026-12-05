import os
import sys
import numpy as np

from setuptools import setup, Extension


def get_openmp_flags():
    """
    Compiler and linker flags for OpenMP.

    Apple clang does not support -fopenmp. On macOS OpenMP is used only if the
    libomp runtime is found (QMEQ_LIBOMP_PREFIX or Homebrew), otherwise QmeQ
    is built without OpenMP and the parallel loops run serially.
    """
    if os.name != 'posix':
        return ['/openmp'], ['/openmp']
    if sys.platform != 'darwin':
        return ['-fopenmp'], ['-fopenmp']
    for prefix in [os.environ.get('QMEQ_LIBOMP_PREFIX', ''),
                   '/opt/homebrew/opt/libomp', '/usr/local/opt/libomp']:
        if prefix and os.path.isfile(os.path.join(prefix, 'include', 'omp.h')):
            lib = os.path.join(prefix, 'lib')
            return (['-Xpreprocessor', '-fopenmp', '-I' + os.path.join(prefix, 'include')],
                    ['-L' + lib, '-lomp', '-Wl,-rpath,' + lib])
    return [], []


def cython_major_version():
    """Major version of the installed Cython, or 0 if Cython is not installed."""
    try:
        from Cython import __version__
    except ImportError:
        return 0
    return int(__version__.split('.')[0])


def get_ext_modules():
    """"
    Generate C extensions

    1. If Cython 3 or newer is installed, it generates the *.c files.
    2. Otherwise already Cython generated *.c files are used.
    3. If the option '--cython' is specified, Cython 3 or newer is required.
    """

    # Check if *.c files are already there
    file_list = ['qmeq/approach/c_aprclass.c',
                 'qmeq/approach/c_kernel_handler.c',
                 # base
                 'qmeq/approach/base/c_pauli.c',
                 'qmeq/approach/base/c_lindblad.c',
                 'qmeq/approach/base/c_redfield.c',
                 'qmeq/approach/base/c_neumann1.c',
                 'qmeq/approach/base/c_neumann2.c',
                 'qmeq/approach/base/c_RTD.c',
                 'qmeq/specfunc/c_specfunc.c',
                 # elph
                 'qmeq/approach/elph/c_pauli.c',
                 'qmeq/approach/elph/c_lindblad.c',
                 'qmeq/approach/elph/c_redfield.c',
                 'qmeq/approach/elph/c_neumann1.c',
                 'qmeq/specfunc/c_specfunc_elph.c',
                 # wrappers
                 'qmeq/wrappers/c_lapack.c',
                 'qmeq/wrappers/c_mytypes.c',]
    c_files_exist = all([os.path.isfile(f) for f in file_list])

    # The NumPy 2 Cython headers require Cython 3, so older versions of Cython
    # cannot generate the *.c files
    cython_3 = cython_major_version() >= 3

    # Check if --cython option is specified
    if '--cython' in sys.argv:
        use_cython = True
        sys.argv.remove('--cython')
    else:
        # Regenerate the *.c files whenever Cython 3 is available (it is a build
        # requirement), since shipped *.c files only compile against the NumPy
        # version they were generated with
        use_cython = cython_3

    if c_files_exist and not use_cython:
        cythonize = None
        file_ext = '.c'
        # print('using already Cython generated C files')
    else:
        if not cython_3:
            sys.exit('error: Cython 3 or newer is needed to generate the C '
                     'files of QmeQ')
        from Cython.Build import cythonize
        file_ext = '.pyx'
        # print('using cythonize to generate C files')

    ext = []
    compile_args, link_args = get_openmp_flags()
    for file_no_ext in file_list:
        file_base = file_no_ext[:-2]
        file_name = file_base + file_ext
        module_name = file_base.replace('/', '.')
        ext.append(
            Extension(
                module_name,
                [file_name],
                extra_compile_args=compile_args,
                extra_link_args=link_args,
            )
        )

    # Keep the Cython 0.29 behavior of cdef functions under Cython 3, otherwise
    # exception checks make the nogil loops acquire the GIL
    cext = ext if cythonize is None else cythonize(
        ext, compiler_directives={'legacy_implicit_noexcept': True})
    return cext


long_description = open('README.rst').read()

classifiers = ['Development Status :: 5 - Production/Stable',
               'Intended Audience :: Science/Research',
               'License :: OSI Approved :: BSD License',
               'Operating System :: MacOS',
               'Operating System :: Microsoft :: Windows',
               'Operating System :: POSIX',
               'Operating System :: Unix',
               'Programming Language :: Cython',
               'Programming Language :: Python :: 3',
               'Topic :: Scientific/Engineering :: Physics']

setup(name='qmeq',
      version='1.1',
      description=('Package for transport calculations in quantum dots ' +
                   'using approximate quantum master equations'),
      long_description=long_description,
      url='http://github.com/gedaskir/qmeq',
      author='Gediminas Kirsanskas',
      author_email='qmeq.package@gmail.com',
      license='BSD 2-Clause',
      classifiers=classifiers,
      packages=['qmeq',
                'qmeq/approach',
                'qmeq/approach/base',
                'qmeq/approach/elph',
                'qmeq/builder',
                'qmeq/specfunc',
                'qmeq/tests',
                'qmeq/wrappers',],
      package_data={'qmeq/approach':      ['*.pyx', '*.c', '*.pyd', '*.o', '*.so'],
                    'qmeq/approach/base': ['*.pyx', '*.c', '*.pyd', '*.o', '*.so'],
                    'qmeq/approach/elph': ['*.pyx', '*.c', '*.pyd', '*.o', '*.so'],
                    'qmeq/specfunc':      ['*.pyx', '*.c', '*.pyd', '*.o', '*.so'],
                    'qmeq/wrappers':      ['*.pyx', '*.c', '*.pyd', '*.o', '*.so'], },
      zip_safe=False,
      python_requires='>=3.9',
      install_requires=['numpy>=1.23', 'scipy>=1.9'],
      include_dirs=[np.get_include()],
      ext_modules=get_ext_modules())
