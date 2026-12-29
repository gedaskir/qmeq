QmeQ: Quantum master equation for Quantum dot transport calculations
====================================================================

QmeQ is an open-source Python package for calculations of transport through
quantum  dot devices. The so-called Anderson-type models are used to describe
the quantum dot device, where quantum dots are coupled to the leads by
tunneling. QmeQ can calculate the stationary state **particle** and
**energy currents** using various approximate density matrix approaches. As for
now we have implemented the following first-order methods

* Pauli (classical) master equation
* Lindblad approach
* Redfield approach
* First order von Neumann (1vN) approach

which can describe the effect of Coulomb blockade. Additionally, there is a
possibility to model electron-phonon interaction inside a quantum dot using
the first-order approaches. QmeQ also has two second-order methods

* Second order von Neumann (2vN) approach
* Real Time Diagrammatic (RTD) approach

2vN and RTD approaches can address the effects of cotunneling and pair tunneling.
Additionally, the 2vN approach can describe broadening of quantum dot states.
The advantage of RTD approach is that it requires a lot less memory and
computation time resources.

Without interaction, the currents can be calculated exactly with

* Landauer-Büttiker (transmission) formula

for any number of leads. It is selected with `kerntype='LandauerButtiker'`, and
works also for hundreds of single-particle states. The leads have the bandwidth
`dband`, infinite bandwidth (`itype=3`), or a density of states given by a
function of energy (`lead_dos`). The same results by numerical integration over
the energy are given by `kerntype='pyLandauerButtikerIntegral'`, which is useful
for comparisons.

For all approaches, the method `system.sweep()` gives the currents for many
chemical potentials, temperatures, and gate voltages in one call, for example
a stability diagram:

```python
results = system.sweep(mulst=[vbias / 2, -vbias / 2], gate=vgate[:, np.newaxis])
results.current[0]  # current from lead 0, len(vgate) by len(vbias) array
```

Physics disclaimer
------------------

All the master equation methods in QmeQ are approximate so depending on
parameter regime they **can fail**, and a good knowledge of the method is
required whether to trust the result or not. For example, Redfield, 1vN, and
2vN approaches can **violate positivity** of the reduced density matrix and
lead to **currents flowing against the bias**. We still think it is important
to have a package where a user can duplicate existing calculations, check
applicability of different methods, or simply discover new kind of physics
using different approximate master equations.

Installation
------------

For installation instructions see [INSTALL.md](INSTALL.md).

Tutorial & Examples
-------------------

For an introduction to QmeQ see this [tutorial][tutorial]
and various [examples][examples].

License
-------

QmeQ has [The BSD 2-Clause License][license] and it can be found
in [LICENSE.md](LICENSE.md).

Citing QmeQ
-----------

Please consider citing QmeQ if the use of this project gives results which lead
to scientific publication:

G. Kiršanskas, J. N. Pedersen, O. Karlström, M. Leijnse, and A. Wacker,
*QmeQ 1.0: An open-source Python package for calculations of transport through
quantum dot devices*, [Comput. Phys. Commun. 221, 317 (2017)][qmeqdoi].

The preprint version of the paper can be found on the
[arXiv.org][qmeqarxiv] server.

[tutorial]: https://github.com/gedaskir/qmeq-examples/blob/master/tutorial/tutorial.ipynb
[examples]: https://github.com/gedaskir/qmeq-examples
[license]: https://opensource.org/licenses/BSD-2-Clause
[qmeqdoi]: https://doi.org/10.1016/j.cpc.2017.07.024
[qmeqarxiv]: https://arxiv.org/abs/1706.10104
