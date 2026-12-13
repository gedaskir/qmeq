import os
import sys
import numpy as np

from setuptools import setup

# The build helpers in the scripts folder are not on the module search path
# when pip builds QmeQ in an isolated environment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scripts.build_ext_openmp import BuildExtOpenMP  # noqa: E402
from scripts.cython_extension_creator import CythonExtensionCreator  # noqa: E402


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
      ext_modules=CythonExtensionCreator(sys.argv).get_ext_modules(),
      cmdclass={'build_ext': BuildExtOpenMP})
