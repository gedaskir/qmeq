Installation of QmeQ
====================

QmeQ needs [Python][Python] 3.11 or newer (QmeQ supports the Python versions
that have not reached their [end of life][pyversions]), [NumPy][NumPy] and
[SciPy][SciPy]. To install QmeQ with [pip][pip], run

```bash
$ python -m pip install qmeq
```

pip also installs NumPy and SciPy. On Linux with glibc on x86_64 and aarch64,
on Windows on x86_64, and on macOS 15 and newer on Apple silicon, pip installs
a wheel, in which QmeQ is already compiled. On other systems, for example on
Intel Macs, older macOS versions or Alpine Linux, pip builds QmeQ from the
source package, which needs a C compiler with OpenMP (see below).

The [tutorial][tutorial] is a [Jupyter][Jupyter] notebook, which plots with
[Matplotlib][Matplotlib]. Both can be installed with

```bash
$ python -m pip install jupyter matplotlib
```

Building from source
--------------------

To build and install QmeQ from the [downloaded source][qmeqsrc], run in its
directory

```bash
$ python -m pip install .
```

pip downloads the packages for the build, such as Cython, by itself. The build
needs a C compiler with OpenMP:

* **Linux:** [GCC][gcc]. With the Python of the Linux distribution, the Python
  headers are needed too, for example the packages `build-essential` and
  `python3-dev` on Debian and Ubuntu.
* **Windows:** the [Microsoft C++ Build Tools][msvc] or Visual Studio, with the
  workload *Desktop development with C++*.
* **macOS:** Apple clang from the Xcode Command Line Tools
  (`xcode-select --install`), together with the libomp library, which can be
  installed with [Homebrew][brew] by running `brew install libomp`. If libomp
  is installed elsewhere, set the environment variable `QMEQ_LIBOMP_PREFIX` to
  its location, the folder that contains `include/omp.h` and `lib`.
  Alternatively, GCC from Homebrew (`brew install gcc`) can be used by setting
  `CC`, for example `CC=gcc-16`.

A Python that builds for both Mac architectures (universal2), such as the one
from the installers on python.org, also needs `ARCHFLAGS` with Apple clang,
since libomp from Homebrew supports only the architecture of the Mac. For
example, on Apple silicon run

```bash
$ ARCHFLAGS="-arch arm64" python -m pip install .
```

Tests
-----

The [tests][qmeqtest] are installed together with QmeQ. To run them, install
[pytest][pytest] and call it with the option `--pyargs`

```bash
$ python -m pip install pytest
$ python -m pytest --pyargs qmeq
```

Development with uv
-------------------

With [uv][uv], running

```bash
$ uv sync
```

in the source directory creates a virtual environment in `.venv`, with QmeQ
installed in editable mode, pytest, and the linters of the dependency group
`lint`. Like `pip install .`, it builds QmeQ, so it needs a C compiler with
OpenMP. The tests can then be performed by calling

```bash
$ uv run pytest --pyargs qmeq
```

and the Python files checked by calling `uv run ruff check`. When a `*.pyx` or
`*.pxd` file, `pyproject.toml`, `setup.py` or a Python file in `scripts`
changes, uv rebuilds the Cython extensions on the next `uv run`, which takes a
few minutes.

Documentation
-------------

QmeQ contains the [documentation][qmeqdocs] generated from docstrings in the
source code. It can be generated in **html**, **latex**, and other formats
with [Sphinx][Sphinx] and the [Read the Docs Sphinx theme][srtdt], which are in
the dependency group `docs`. Sphinx imports QmeQ from the `src` folder, so the
Cython extensions need to be compiled there, as an editable install does. In
the source directory, run (pip 25.1 or newer)

```bash
$ python -m pip install -e . --group docs
```

or `uv sync --group docs`. Then, to generate the documentation in **html**
format, run

```bash
$ cd docs
$ make html
```

On Windows, run `.\make.bat html` instead, and with uv, `uv run make html`. The
generated documentation is in *docs/build/html/index.html*.

[Python]: https://www.python.org
[pyversions]: https://devguide.python.org/versions/
[NumPy]: https://numpy.org
[SciPy]: https://scipy.org
[Matplotlib]: https://matplotlib.org
[Jupyter]: https://jupyter.org
[Sphinx]: https://www.sphinx-doc.org
[pytest]: https://docs.pytest.org
[uv]: https://docs.astral.sh/uv/
[tutorial]: https://github.com/gedaskir/qmeq-examples/blob/master/tutorial/tutorial.ipynb

[pip]: https://pip.pypa.io
[gcc]: https://gcc.gnu.org
[msvc]: https://visualstudio.microsoft.com/visual-cpp-build-tools/
[brew]: https://brew.sh
[srtdt]: https://sphinx-rtd-theme.readthedocs.io

[qmeqdocs]: https://github.com/gedaskir/qmeq/tree/master/docs
[qmeqsrc]: https://github.com/gedaskir/qmeq/archive/master.zip
[qmeqtest]: https://github.com/gedaskir/qmeq/tree/master/src/qmeq/tests
