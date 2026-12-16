import os
import sys
import numpy as np

from setuptools import setup

# The build helpers in the scripts folder are not on the module search path
# when pip builds QmeQ in an isolated environment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scripts.build_ext_openmp import BuildExtOpenMP  # noqa: E402
from scripts.cython_extension_creator import CythonExtensionCreator  # noqa: E402


# The package metadata is in pyproject.toml
setup(include_dirs=[np.get_include()],
      ext_modules=CythonExtensionCreator(sys.argv).get_ext_modules(),
      cmdclass={'build_ext': BuildExtOpenMP})
