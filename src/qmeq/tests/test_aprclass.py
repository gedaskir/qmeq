from qmeq.approach.aprclass import *
from qmeq.approach.base.neumann2 import *
import numpy as np
import pytest
import qmeq


def test_Approach2vN_kpnt():
    system = qmeq.Builder(nleads=1, dband={0: 1000}, kpnt=5, kerntype='2vN')
    appr = Approach2vN(system)
    appr.make_Ek_grid()
    assert appr.Ek_grid.tolist() == [-1000, -500, 0, 500, 1000]
    appr.funcp.kpnt = 6
    appr.make_Ek_grid()
    assert appr.Ek_grid.tolist() == [-1000, -600, -200, 200, 600, 1000]
    #
    system = qmeq.Builder(1, {}, {}, 1, {}, {}, {}, {0: 1000}, kpnt=5, kerntype='2vN')
    system.appr.make_Ek_grid()
    assert system.appr.Ek_grid.tolist() == [-1000, -500, 0, 500, 1000]
    system.kpnt = 6
    system.appr.make_Ek_grid()
    assert system.appr.Ek_grid.tolist() == [-1000, -600, -200, 200, 600, 1000]


def test_Approach2vN_make_Ek_grid():
    system = qmeq.Builder(nleads=2, dband={0: [-1000, 1000], 1: [-1000, 1000]}, kpnt=5, kerntype='2vN')
    appr = Approach2vN(system)
    appr.make_Ek_grid()
    assert appr.Ek_grid.tolist() == [-1000, -500, 0, 500, 1000]
    appr.leads.change(dlst={0: [-1400, 1000], 1: [-1000, 1000]})
    appr.make_Ek_grid()
    assert appr.Ek_grid.tolist() == [-1400.0, -800.0, -200.0, 400.0, 1000.0]


@pytest.mark.parametrize(
    'kerntype, nsingle, size', [('1vN', 3, 20), ('1vN', 4, 70), ('Pauli', 6, 64), ('Pauli', 7, 128)]
)
def test_kernel_with_threads(kerntype, nsingle, size):
    # The compiled kernels with more than 64 unknowns use threads, and the Python versions never do
    rng = np.random.default_rng(0)
    solutions = []
    parameters = dict(
        nsingle=nsingle, nleads=2, mulst=[0.3, -0.3], tlst=[0.5, 0.7], dband=50.0, itype=1,
        hsingle={(i, j): rng.normal() for i in range(nsingle) for j in range(i, nsingle)},
        coulomb={(i, j, j, i): 2.0 for i in range(nsingle) for j in range(i + 1, nsingle)},
        tleads={(lead, i): 0.1 * rng.normal() for lead in range(2) for i in range(nsingle)},
    )  # fmt: skip
    for name in (kerntype, 'py' + kerntype):
        system = qmeq.Builder(kerntype=name, **parameters)
        system.solve()
        assert len(system.phi0) == size
        solutions.append(system)
    for name in ('current', 'energy_current', 'phi0'):
        compiled, python = (getattr(system, name) for system in solutions)
        assert np.allclose(compiled, python, atol=1e-12, rtol=0)
