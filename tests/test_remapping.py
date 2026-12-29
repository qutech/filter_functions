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
"""Test remapping pulse sequences to different qubits."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

import filter_functions as ff
from filter_functions import util
from tests import testutil
from tests.testutil import rng


def test_caching():
    pauli_pulse = testutil.rand_pulse_sequence(4, 1, 1, 4, 'Pauli')
    ggm_pulse = testutil.rand_pulse_sequence(4, 1, 1, 4, 'GGM')
    attrs = ('omega', 'eigvals', 'eigvecs', 'propagators', 'total_phases',
             'total_propagator', 'filter_function',
             'total_propagator_liouville', 'control_matrix')

    pauli_pulse.cleanup('all')
    remapped_pauli_pulse = ff.remap(pauli_pulse, (1, 0))
    for attr in attrs:
        assert pauli_pulse.is_cached(attr) == remapped_pauli_pulse.is_cached(attr)

    omega = util.get_sample_frequencies(pauli_pulse, n_samples=50)
    pauli_pulse.cache_filter_function(omega)
    remapped_pauli_pulse = ff.remap(pauli_pulse, (1, 0))
    for attr in attrs:
        assert pauli_pulse.is_cached(attr) == remapped_pauli_pulse.is_cached(attr)

    ggm_pulse.cleanup('all')
    remapped_ggm_pulse = ff.remap(ggm_pulse, (1, 0))
    for attr in attrs:
        assert ggm_pulse.is_cached(attr) == remapped_ggm_pulse.is_cached(attr)

    omega = util.get_sample_frequencies(ggm_pulse, n_samples=50)
    ggm_pulse.cache_filter_function(omega)
    with pytest.warns(UserWarning):
        remapped_ggm_pulse = ff.remap(ggm_pulse, (1, 0))

    for attr in attrs[:-2]:
        assert ggm_pulse.is_cached(attr) == remapped_ggm_pulse.is_cached(attr)

    for attr in attrs[-2:]:
        assert not remapped_ggm_pulse.is_cached(attr)


def test_accuracy():
    paulis = np.array(util.paulis)
    I, X, Y, Z = paulis
    amps = rng.standard_normal(rng.integers(1, 11))
    pulse = ff.PulseSequence(
        [[util.tensor(X, Y, Z), amps]],
        [[util.tensor(X, I, I), np.ones_like(amps), 'XII'],
         [util.tensor(I, X, I), np.ones_like(amps), 'IXI'],
         [util.tensor(I, I, X), np.ones_like(amps), 'IIX']],
        np.ones_like(amps),
        ff.Basis.pauli(3)
    )
    omega = util.get_sample_frequencies(pulse, 50)
    pulse.cache_filter_function(omega)

    for _ in range(100):
        order = rng.permutation(range(3))
        reordered_pulse = ff.PulseSequence(
            [[util.tensor(*paulis[1:][order]), amps]],
            [[util.tensor(*paulis[[1, 0, 0]][order]), np.ones_like(amps),
              (''.join(['XII'[o] for o in order]))],
             [util.tensor(*paulis[[0, 1, 0]][order]), np.ones_like(amps),
              (''.join(['IXI'[o] for o in order]))],
             [util.tensor(*paulis[[0, 0, 1]][order]), np.ones_like(amps),
              (''.join(['IIX'[o] for o in order]))]],
            np.ones_like(amps),
            ff.Basis.pauli(3)
        )
        reordered_pulse.cache_filter_function(omega)

        remapped_pulse = ff.remap(
            pulse, order,
            oper_identifier_mapping={
                'A_0': 'A_0',
                'XII': ''.join(['XII'[o] for o in order]),
                'IXI': ''.join(['IXI'[o] for o in order]),
                'IIX': ''.join(['IIX'[o] for o in order])
            }
        )

        assert reordered_pulse == remapped_pulse
        assert_allclose(reordered_pulse.t, remapped_pulse.t)
        assert reordered_pulse.d == remapped_pulse.d
        assert reordered_pulse.basis == remapped_pulse.basis
        assert_allclose(reordered_pulse.frequency_data['omega'],
                        remapped_pulse.omega)
        assert_allclose(reordered_pulse.data['propagators'],
                        remapped_pulse.data['propagators'],
                        atol=1e-14)
        assert_allclose(reordered_pulse.data['total_propagator'],
                        remapped_pulse.data['total_propagator'],
                        atol=1e-14)
        assert_allclose(
            reordered_pulse.data['total_propagator_liouville'],
            remapped_pulse.data['total_propagator_liouville'],
            atol=1e-14
        )
        assert_allclose(reordered_pulse.frequency_data['total_phases'],
                        remapped_pulse.frequency_data['total_phases'])
        assert_allclose(reordered_pulse.frequency_data['control_matrix'],
                        remapped_pulse.frequency_data['control_matrix'],
                        atol=1e-12)
        assert_allclose(reordered_pulse.frequency_data['filter_function'],
                        remapped_pulse.frequency_data['filter_function'],
                        atol=1e-12)

        # Test the eigenvalues and -vectors by the characteristic equation
        testutil.assert_correct_diagonalization(remapped_pulse, atol=1e-14)
