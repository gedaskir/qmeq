# QmeQ Changelog

## [Unreleased]

### Added

- Landauer-Büttiker approach, `kerntype='LandauerButtiker'`, which
  gives the exact particle, energy, and heat currents without interaction for
  any number of leads. It does not use the many-body states, so it works for
  hundreds of single-particle states. It also gives the transmission functions
  `system.transmission(energy)`, the Green's function
  `system.green_function(energy)`, and the single-particle density matrix
  `system.dm_single`. The version without Cython is
  `kerntype='pyLandauerButtiker'`
- `kerntype='LandauerButtiker'` uses the bandwidth `dband` of the leads with a
  relative error of about 1e-5. The results are exact for infinite bandwidth,
  `itype=3`, which is also faster
- `lead_dos={0: qmeq.Lorentzian(center, width)}` gives a lead a Lorentzian
  density of states instead of the bandwidth `dband`. It is available only for
  `kerntype='LandauerButtiker'`, where the results stay exact
- `lead_dos={0: qmeq.FittedDensity(function, dmin, dmax)}` gives a lead any smooth
  density of states between the energies `dmin` and `dmax`. The error of the
  fit is about 3e-5 for a smooth function, and is given by `max_error`
- `system.sweep(mulst, tlst, gate)` calculates the currents for many chemical
  potentials, temperatures, and gate voltages in one call. It works for all
  approaches, and the parameters of the system are not changed
- `kerntype='pyLandauerButtikerIntegral'` gives the same results as
  `'LandauerButtiker'` by numerical integration over the energy, which is useful
  for comparisons. It uses the exact densities of states of the leads, also for
  the bandwidth `dband` and for `qmeq.FittedDensity`. The energies are chosen
  automatically, and a warning is shown if the integrals are not accurate

### Changed

- The source code moved to the `src` folder (src layout)
- The many-body states and matrices are made faster. For example, a new system
  with 8 single-particle states and `kerntype='Pauli'` is solved about 8 times
  faster. The sums over the many-body states moved to the new module
  `operators.py`, which Cython compiles
- The many-body Hamiltonian and tunneling amplitudes are made when they are used
  for the first time, and not by `Builder`. So an error in `hsingle`, `coulomb`,
  or `velph` is now raised by `solve()`. For a hopping between different spins
  with `indexing='sz'` or `'ssq'` the message explains the error
- `solve()` uses the eigenstates of the last solution if the Hamiltonian is not
  changed. If the tunneling is not changed either, it also uses the last tunneling
  amplitudes. So the next solution is faster if only the leads are changed
- If a gate voltage shifts all levels by the same energy, `solve()` uses the last
  eigenvectors again and only changes the energies. The new option
  `reuse_eigenvectors_after_shift=False` of `Builder` diagonalises the shifted
  Hamiltonian again, which can show mistakes in an approach
- A real many-body Hamiltonian is diagonalised with real numbers also for
  `mtype_qd=complex`. For example, it takes less than half of the time for 10
  single-particle states. The eigenstates can differ from QmeQ 1.1.1 by a sign or
  phase, or are another choice for degenerate states. This changes the coherences in
  `phi0`. The currents are the same, except for `'Pauli'` with degenerate states of
  the same charge, where they depend on this choice also in QmeQ 1.1.1. There use
  `indexing='sz'` or `'ssq'` for a system with spin, or an approach with coherences
- The first-order approaches use only one thread for small systems, where several
  threads are slower
- `QuantumDot`, `LeadsTunneling`, `PhononBaths`, and the `StateIndexing` classes are
  compiled by Cython, and use their arrays again in each solution. For small
  systems a solution after `change()` is several times faster. The attributes and
  methods are the same. A new matrix in `qd.hamlst`, `qd.valslst`, or `qd.vecslst`
  is now copied, so later changes of the given array have no effect. The methods of
  the classes themselves cannot be replaced, but the ones of an object or a subclass

### Removed

- Wheels for macOS on Intel (x86_64). On Intel Macs, pip builds QmeQ from the
  source package, which needs a C compiler and libomp (see INSTALL.md)
- Support for Python 3.9 and 3.10, which reached their end of life on
  2025-10-31 and 2026-10-01. QmeQ supports the Python versions that have not
  reached their end of life, now 3.11 to 3.15. On older versions, pip keeps
  installing QmeQ 1.1.1

### Fixed

- Python no longer warns `"is" with 'str' literal` when QmeQ is installed or
  first imported
- The warnings for an unknown kerntype or indexing list all allowed values,
  including `'pyRTD'` and `'ssq'`, and two warnings of the indexing no longer
  print a run of spaces in the middle

## [1.1.1] - 2026-12-17

### Added

- Wheels for Linux on ARM (aarch64) and for macOS on Apple silicon (arm64)
- Releases are uploaded from GitHub Actions with trusted publishing, and each file
  on PyPI has an attestation of the workflow that built it (PEP 740)

### Changed

- Wheels are built for Python 3.9 to 3.15 on Linux, Windows, and macOS 15 and
  newer. On older macOS versions, pip builds QmeQ from the source package, which
  needs a C compiler and libomp (see INSTALL.md)
- Wheels are about 2 MB, instead of 4 to 9 MB for QmeQ 1.1
- The package metadata moved from `setup.py` to `pyproject.toml`, and lists all
  authors of QmeQ
- Wheels and source packages no longer contain the C files generated by Cython.
  A build from source runs Cython 3, which pip installs automatically

### Fixed

- Installation with current setuptools, Cython 3, NumPy 2 and SciPy (issue #6)
- Build with Apple clang on macOS, using libomp from Homebrew or
  `QMEQ_LIBOMP_PREFIX`. OpenMP is required, and the build stops with a clear
  message if the C compiler does not support it

### Removed

- Support for Python 3.8 and older. On these versions, pip keeps installing
  QmeQ 1.1

## [1.1] - 2021-06-04

### Added

- First-order approaches to describe electron-phonon coupling inside a quantum dot
  * Pauli (classical)
  * Lindblad
  * Redfield
  * First order von Neumann (1vN)

- Approaches to describe tunneling from metallic leads
  * Second order Real Time Diagramatic (RTD) approach

- Added BuilderManyBody class for dealing with many-body state input
- Support for Fock state removal when calculating quantum dot eigenstates

### Changed

- Refactored Approach classes:
  * Introduced separate Cython class
  * Introduced KernelHandler class for more convenient dealing with master equation matrix elements

### Fixed

- Add to a coulomb matrix element correctly when before it was not defined/used

### Removed

- Python 2.7 support

## [1.0] - 2017-07-13

### Added

- Quantum dot eigenstate calculations

- Approaches to describe tunneling from metallic leads
  * Pauli (classical)
  * Lindblad
  * Redfield
  * First order von Neumann (1vN)
  * Second order von Neumann (2vN)

[unreleased]: https://github.com/gedaskir/qmeq/compare/1.1.1...HEAD
[1.1.1]: https://github.com/gedaskir/qmeq/releases/tag/1.1.1
[1.1]: https://github.com/gedaskir/qmeq/releases/tag/1.1
[1.0]: https://github.com/gedaskir/qmeq/releases/tag/1.0
