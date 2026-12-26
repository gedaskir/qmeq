Installation of QmeQ
====================

QmeQ can be installed through [pip][pip] or by building it from source.
To be able to use and build QmeQ you need to have:

* [Python][Python] 3.11 or newer with [setuptools][setuptools] installed
  (QmeQ supports the Python versions that have not reached their
  [end of life][pyversions]),
* [Cython][Cython] and a C compiler compatible with it,
* [NumPy][NumPy] package,
* [SciPy][Scipy] package.

The indicated versions are the minimal required versions. Optionally, such
packages are used:

* [Matplotlib][Matplotlib] for plotting,
* [Jupyter][Jupyter] for the tutorials.

An easy way to obtain the above packages is by using Python package manager
[pip][pip]. After [setting up pip][setpip] the above packages can be obtained
by using the following command

```bash
$ pip install cython numpy scipy matplotlib jupyter
```

To install QmeQ through pip run

```bash
$ pip install qmeq
```

or by going into the [downloaded source][qmeqsrc] directory and running

```bash
$ pip install .
```

We note that the binaries **pip** and **python** have to be in the system path.

C compiler
----------

For **Linux** and **Mac** we recommend to use the C compiler in the conventional
[gcc][gcc] suite, which will be recognized by Cython. For **Windows** the
**Visual Studio** or **Windows SDK C/C++** compiler can be used and more
instructions how to setup these compilers to work with Cython are available
[here][cext].

QmeQ uses OpenMP, so the C compiler has to support it. On **Mac** the default
Apple clang compiler needs the libomp library, which can be installed with
[Homebrew][brew] by running `brew install libomp`. If libomp is installed
elsewhere, set the environment variable `QMEQ_LIBOMP_PREFIX` to its location.
Alternatively, GCC from Homebrew can be used by setting `CC`, for example
`CC=gcc-15`.

NumPy and ATLAS/OpenBLAS/MKL
----------------------------

For a good performance of the calculations NumPy needs to be linked to
so-called ATLAS, OpenBLAS, or MKL libraries. To check if NumPy is linked go to
Python interpreter and write

```python
import numpy

numpy.show_config()
```

If all of the entries like **atlas\_info**, **openblas\_info**, or **mkl\_info**
says **NOT AVAILABLE** then it is likely that your NumPy does not perform well.

For Windows the NumPy and SciPy libraries linked to MKL can be obtained from
[Unofficial Windows Binaries for Python Extension Packages][cgohlke] by
Christoph Gohlke.

Tests
-----

To run the [tests][qmeqtest] included with QmeQ we use

* [py.test][pytest] testing framework.

To install it run

```bash
$ pip install pytest
```

Then the tests of the installed QmeQ can be performed by calling

```bash
$ pytest --pyargs qmeq
```

Development with uv
-------------------

With [uv][uv], running

```bash
$ uv sync
```

in the source directory creates a virtual environment in `.venv`, with QmeQ
installed in editable mode, pytest, and the linters of the dependency group
`lint`. The tests can then be performed by calling

```bash
$ uv run pytest --pyargs qmeq
```

and the Python files checked by calling `uv run ruff check`. The packages for
the documentation are installed with `uv sync --group docs`.

QmeQ contains Cython code in two styles:

* `*.pyx` files with the traditional Cython syntax,
* `*.py` files with the pure Python syntax of Cython 3. These have a `*.pxd`
  file with the same name, and are compiled like the `*.pyx` files.

When one of these files changes, uv rebuilds the Cython extensions on the next
`uv run`, which takes a few minutes.

Documentation
-------------

QmeQ contains the [documentation][qmeqdocs] generated from docstrings in the
source code. This documentation can be generated in
**html**, **latex**, and other formats using

* [Sphinx][Sphinx] package,
* [sphinx-rtd-theme][srtdt] Read the Docs Sphinx theme.

To install the above packages run

```bash
$ pip install sphinx sphinx-rtd-theme
```

For example, to generate the documentation in **html** format run

```bash
$ cd 'path to qmeq source'/docs
$ make html
```

The generated documentation should be in
*'path to qmeq source'/docs/build/index.html*

[Python]: http://www.python.org
[pyversions]: https://devguide.python.org/versions/
[Cython]: http://cython.org
[NumPy]: http://www.numpy.org
[SciPy]: http://www.scipy.org
[Matplotlib]: http://matplotlib.org
[Jupyter]: http://jupyter.org
[Sphinx]: http://www.sphinx-doc.org
[pytest]: http://doc.pytest.org
[uv]: https://docs.astral.sh/uv/

[setuptools]: http://setuptools.readthedocs.io
[pip]: http://pip.pypa.io
[setpip]: http://pip.pypa.io/en/stable/installing
[gcc]: http://gcc.gnu.org
[brew]: https://brew.sh
[cext]: https://github.com/cython/cython/wiki/CythonExtensionsOnWindows
[mingw]: http://www.mingw.org
[mingwpy]: https://mingwpy.github.io
[cgohlke]: http://www.lfd.uci.edu/~gohlke/pythonlibs
[srtdt]: https://github.com/snide/sphinx_rtd_theme

[qmeqdocs]: http://github.com/gedaskir/qmeq/tree/master/docs
[qmeqsrc]: http://github.com/gedaskir/qmeq/archive/master.zip
[qmeqtest]: http://github.com/gedaskir/qmeq/tree/master/src/qmeq/tests
