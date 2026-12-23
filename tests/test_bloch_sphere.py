# -*- coding: utf-8 -*-
# =============================================================================
#     filter_functions
#     Copyright (C) 2019 Quantum Technology Group, RWTH Aachen University
#
#     This program is free software: you can redistribute it and/or modify
#     it under the terms of the GNU General Public License as published by
#     the Free Software Foundation, either version 3 of the License, or
#     (at your option) any later version.
#
#     This program is distributed in the hope that it will be useful,
#     but WITHOUT ANY WARRANTY; without even the implied warranty of
#     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
#     GNU General Public License for more details.
#
#     You should have received a copy of the GNU General Public License
#     along with this program. If not, see <http://www.gnu.org/licenses/>.
#
#     Contact email: tobias.hangleiter@rwth-aachen.de
# =============================================================================
"""Test Bloch-sphere visualization."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from tests import testutil
from tests.testutil import rng

from . import qutip

plotting = pytest.importorskip('filter_functions.plotting', reason='Matplotlib is not installed')
import matplotlib.pyplot as plt

pytestmark = pytest.mark.skipif(qutip is None, reason='QuTiP is not installed')


@pytest.fixture
def simple_pulse():
    return testutil.rand_pulse_sequence(2, 1, 1, 1, btype='Pauli')


def test_get_bloch_vector():
    states = [qutip.rand_ket(2) for _ in range(10)]
    bloch_vectors_qutip = plotting.get_bloch_vector(states)
    bloch_vectors_np = plotting.get_bloch_vector([state.full()
                                                  for state in states])

    for bv_qutip, bv_np in zip(bloch_vectors_qutip, bloch_vectors_np):
        assert_allclose(bv_qutip, bv_np)


def test_get_states_from_prop():
    P = testutil.rand_unit(2, 10)
    Q = np.empty((11, 2, 2), dtype=complex)
    Q[0] = np.identity(2)
    for i in range(10):
        Q[i+1] = P[i] @ Q[i]

    psi0 = qutip.rand_ket(2)
    psi0_np = psi0.full()
    states = plotting.get_states_from_prop(Q, psi0)
    states_np = plotting.get_states_from_prop(Q, psi0_np)
    states_0 = plotting.get_states_from_prop(Q)
    assert_allclose(Q @ psi0_np, states)
    assert_allclose(Q @ psi0_np, states_np)
    assert_allclose(Q @ qutip.basis(2, 0).full(), states_0)

    with pytest.raises(ValueError):
        plotting.get_states_from_prop(Q, rng.standard_normal((3, 1, 2)))
    with pytest.raises(ValueError):
        plotting.get_states_from_prop(Q, rng.standard_normal((3, 4)))


def test_plot_bloch_vector_evolution(simple_pulse):
    # Call with default args
    b = plotting.plot_bloch_vector_evolution(simple_pulse)
    # Call with custom args
    b = plotting.init_bloch_sphere(background=True)
    b = plotting.plot_bloch_vector_evolution(simple_pulse,
                                             psi0=qutip.basis(2, 1), b=b,
                                             n_samples=50, show=False,
                                             return_Bloch=True)

    complicated_pulse = testutil.rand_pulse_sequence(2, 100, 3, 3)
    b = plotting.plot_bloch_vector_evolution(complicated_pulse)

    # Test add_cbar kwarg
    b = plotting.plot_bloch_vector_evolution(simple_pulse, cmap='viridis', add_cbar=True)

    # Check exceptions being raised
    two_qubit_pulse = testutil.rand_pulse_sequence(4, 1, 1, 6, btype='Pauli')
    with pytest.raises(ValueError):
        plotting.plot_bloch_vector_evolution(two_qubit_pulse)

    plt.close('all')


def test_box_aspect(simple_pulse):
    """Fix https://github.com/qutech/filter_functions/issues/41"""
    b = plotting.plot_bloch_vector_evolution(simple_pulse, return_Bloch=True)
    aspect = b.axes.get_box_aspect()
    assert aspect.std() == pytest.approx(0, abs=5e-8)
