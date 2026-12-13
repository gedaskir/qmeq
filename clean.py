import os
import shutil
from glob import glob

dirs = [
    './.cache',
    './.pytest_cache',
    './build',
    './dist',
    './docs/build',
    './src/qmeq.egg-info',
    './src/qmeq/build',
    ]

for directory, _, _ in os.walk('./'):
    if '__pycache__' in directory:
        dirs.append(directory)

for dr in dirs:
    if os.path.exists(dr):
        shutil.rmtree(dr)
    else:
        pass

dirs = [
    './src/qmeq/',
    './src/qmeq/approach/',
    './src/qmeq/approach/base/',
    './src/qmeq/approach/elph/',
    './src/qmeq/builder/',
    './src/qmeq/specfunc/',
    './src/qmeq/tests/',
    './src/qmeq/wrappers/',
    ]

exts = ['*.o', '*.so', '*.pyd', '*.dll', '*.pyc', '*.c', '*.html']

files = []
for dr in dirs:
    for ext in exts:
        files += glob(dr+ext)

for f in files:
    os.remove(f)
