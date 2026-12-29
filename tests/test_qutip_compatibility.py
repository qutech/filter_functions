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
"""Test interoperability with QuTiP operators and states."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import filter_functions as ff
from filter_functions import util
from tests.testutil import rng

from . import qutip

pytestmark = pytest.mark.skipif(qutip is None, reason='QuTiP is not installed')


def test_basis_constructor():
    """Test if can create basis from qutip objects."""

    elems_qutip = [qutip.sigmay(), qutip.qeye(2).data]
    elems_np = [qutip.sigmay().full(), qutip.qeye(2).full()]

    basis_qutip = ff.Basis(elems_qutip)
    basis_np = ff.Basis(elems_np)

    assert_array_equal(basis_qutip, basis_np)


def test_pulse_sequence_constructor():
    X, Y, Z = qutip.sigmax(), qutip.sigmay(), qutip.sigmaz()
    pulse_1 = ff.PulseSequence(
        [[X, [1, 2, 3], 'X'],
         [util.paulis[2], [3, 4, 5], 'Y'],
         [Z, [5, 6, 7], 'Z']],
        [[util.paulis[3], [1, 2, 3], 'Z'],
         [Y, [3, 4, 5], 'Y'],
         [util.paulis[1], [5, 6, 7], 'X']],
        [1, 3, 5]
    )
    pulse_2 = ff.PulseSequence(
        [[Y, [3, 4, 5], 'Y'],
         [util.paulis[3], [5, 6, 7], 'Z'],
         [util.paulis[1], [1, 2, 3], 'X']],
        [[X, [5, 6, 7], 'X'],
         [Z, [1, 2, 3], 'Z'],
         [util.paulis[2], [3, 4, 5], 'Y']],
        [1, 3, 5]
    )
    assert pulse_1 == pulse_2


def test_dot_HS():
    for d in rng.integers(2, 10, (5,)):
        U = qutip.rand_herm(d)
        V = qutip.rand_herm(d)
        assert_allclose(util.dot_HS(U, V), (U.dag()*V).tr())

        U = qutip.rand_unitary(d)
        assert util.dot_HS(U, U) == d

        assert util.dot_HS(U, U + 1e-14, eps=1e-10) == d
        assert_allclose(util.dot_HS(U, V), (U.dag()*V).tr())

        U = qutip.rand_unitary(d)
        assert util.dot_HS(U, U) == d

        assert util.dot_HS(U, U + 1e-14, eps=1e-10) == d


def test_oper_equiv():
    assert not util.oper_equiv(qutip.rand_ket(2), qutip.rand_dm(2))[0]

    for d in rng.integers(2, 10, (5,)):
        psi = qutip.rand_ket(d)
        U = qutip.rand_dm(d)
        phase = rng.standard_normal()

        result = util.oper_equiv(psi, psi*np.exp(1j*phase))
        assert result[0]
        assert np.mod(result[1], 2*np.pi) == pytest.approx(np.mod(phase, 2*np.pi), abs=5e-6)

        result = util.oper_equiv(psi*np.exp(1j*phase), psi)
        assert result[0]
        assert np.mod(result[1], 2*np.pi) == pytest.approx(np.mod(-phase, 2*np.pi), abs=5e-6)

        result = util.oper_equiv(U, U*np.exp(1j*phase))
        assert result[0]
        assert np.mod(result[1], 2*np.pi) == pytest.approx(np.mod(phase, 2*np.pi), abs=5e-6)

        result = util.oper_equiv(U*np.exp(1j*phase), U)
        assert result[0]
        assert np.mod(result[1], 2*np.pi) == pytest.approx(np.mod(-phase, 2*np.pi), abs=5e-6)
