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
"""Test pulse sequence concatenation and slicing."""
import string
from copy import deepcopy
from itertools import product, repeat
from random import sample

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import filter_functions as ff
from filter_functions import numeric, pulse_sequence, util
from tests import testutil
from tests.testutil import rng


def test_concatenate_base():
    """Basic functionality."""
    pulse_1, pulse_2 = [testutil.rand_pulse_sequence(2, 1, 2, 3)
                        for _ in range(2)]

    # Trivial case, copy
    c_pulse = ff.concatenate([pulse_1])
    assert pulse_1 == c_pulse
    assert pulse_1 is not c_pulse

    # Don't cache filter function, expect same result as with
    # concatenate_without_filter_function
    c_pulse_1 = ff.concatenate([pulse_1, pulse_2],
                               calc_filter_function=False)
    c_pulse_2 = pulse_sequence.concatenate_without_filter_function(
        [pulse_1, pulse_2], return_identifier_mappings=False
    )
    assert c_pulse_1 == c_pulse_2

    # Try concatenation with different frequencies but FF calc. forced
    with pytest.raises(ValueError):
        pulse_1.omega = [1, 2]
        pulse_2.omega = [3, 4]
        ff.concatenate([pulse_1, pulse_2], calc_filter_function=True)

    # Make sure memory layout is not changed
    omega = np.arange(1, 10)
    phases = np.stack([pulse_1.get_total_phases(omega),
                       pulse_2.get_total_phases(omega)])
    control_matrix = np.stack([pulse_1.get_control_matrix(omega),
                               pulse_2.get_control_matrix(omega)])
    propagators = np.stack([pulse_1.total_propagator_liouville,
                            pulse_2.total_propagator_liouville])

    concatenated = ff.numeric.calculate_control_matrix_from_atomic(
        phases,
        np.ascontiguousarray(control_matrix),
        propagators
    )
    assert concatenated.flags.c_contiguous

    concatenated = ff.numeric.calculate_control_matrix_from_atomic(
        phases,
        np.asfortranarray(control_matrix),
        propagators
    )
    assert concatenated.flags.f_contiguous

    concatenated = ff.numeric.calculate_control_matrix_from_atomic(
        phases,
        np.ascontiguousarray(control_matrix.swapaxes(-1, -2)).swapaxes(-1, -2),
        propagators
    )
    assert not concatenated.flags.contiguous


def test_slicing():
    """Tests _getitem__."""
    for d, n in zip(rng.integers(2, 5, 20), rng.integers(3, 51, 20)):
        pulse = testutil.rand_pulse_sequence(d, n)
        parts = np.array([part for part in pulse], dtype=object).squeeze()

        # Iterable
        assert pulse == ff.concatenate(parts)
        assert len(pulse) == n

        # Slices
        ix = rng.integers(1, n-1)
        part = pulse[ix]
        assert part == parts[ix]
        assert pulse == ff.concatenate([pulse[:ix], pulse[ix:]])

        # More complicated slices
        paired_parts = [p for zipped in zip(pulse[::2], pulse[1::2]) for p in zipped]
        assert pulse[:len(pulse) // 2 * 2] == ff.concatenate(paired_parts)
        assert pulse[::-1] == ff.concatenate(parts[::-1])

        # Boolean indices
        ix = rng.integers(0, 2, size=n, dtype=bool)
        if not ix.any():
            with pytest.raises(IndexError):
                pulse[ix]
        else:
            assert pulse[ix] == ff.concatenate(parts[ix])

    # Raises
    with pytest.raises(IndexError):
        pulse[:0]
    with pytest.raises(IndexError):
        pulse[1, 3]
    with pytest.raises(IndexError):
        pulse['a']


def test_array():
    """Test array of PulseSequences."""
    pulses = list(testutil.rand_pulse_sequence(2, 24)[::3])
    array = np.array(pulses)

    assert array.dtype is np.dtype('O')
    assert array.shape == (8,)


def test_caching():
    pulse = testutil.rand_pulse_sequence(rng.integers(2, 6), rng.integers(5, 11),
                                         rng.integers(1, 4), rng.integers(1, 4))

    # getitem access caches control matrix
    omega = util.get_sample_frequencies(pulse, 11)
    pulse.cache_control_matrix(omega, cache_intermediates=True)
    pulse.cache_filter_function(omega, order=2, cache_intermediates=True,
                                cache_second_order_cumulative=True)
    for i in range(1, len(pulse)):
        slc = pulse[:i]
        assert slc.is_cached('control_matrix')
        assert slc.is_cached('filter_function_2')
        ctrlmat = slc.get_control_matrix(omega)
        FF = slc.get_filter_function(omega, order=2)
        slc.cleanup('all')
        assert_array_equal(ctrlmat, slc.get_control_matrix(omega))
        assert_array_equal(FF, slc.get_filter_function(omega, order=2))


def test_concatenate_without_filter_function():
    """Concatenate two Spin Echos without filter functions."""
    tau = 10
    tau_pi = 1e-4
    n = 1

    H_c_SE, dt_SE = testutil.generate_dd_hamiltonian(n, tau=tau,
                                                     tau_pi=tau_pi,
                                                     dd_type='cpmg')

    n_oper = util.paulis[3]
    H_n_SE = [[n_oper, np.ones_like(dt_SE)]]
    SE_1 = ff.PulseSequence(H_c_SE, H_n_SE, dt_SE)
    SE_2 = ff.PulseSequence(H_c_SE, H_n_SE, dt_SE)

    H_c_CPMG, dt_CPMG = testutil.generate_dd_hamiltonian(2*n, tau=2*tau,
                                                         tau_pi=tau_pi,
                                                         dd_type='cpmg')

    H_n_CPMG = [[n_oper, np.ones_like(dt_CPMG)]]
    CPMG = ff.PulseSequence(H_c_CPMG, H_n_CPMG, dt_CPMG)
    CPMG_concat = SE_1 @ SE_2

    assert CPMG_concat == CPMG
    assert 'filter_function' not in CPMG.frequency_data
    assert 'filter_function' not in CPMG_concat.frequency_data

    # Test if calculation of composite filter function can be enforced with
    # omega != None
    omega = util.get_sample_frequencies(SE_1)
    CPMG_concat = ff.concatenate((SE_1, SE_2), omega=omega)
    assert 'filter_function' in CPMG_concat.frequency_data

    pulse = testutil.rand_pulse_sequence(2, 1, 2, 3)
    # Concatenate pulses without filter functions
    with pytest.raises(TypeError):
        # Not all pulse sequence
        pulse_sequence.concatenate_without_filter_function([pulse, 2])

    with pytest.raises(TypeError):
        # Not iterable
        pulse_sequence.concatenate_without_filter_function(1)

    with pytest.raises(ValueError):
        # Incompatible Hamiltonian shapes
        pulse_sequence.concatenate_without_filter_function(
            [testutil.rand_pulse_sequence(2, 1),
             testutil.rand_pulse_sequence(3, 1)]
        )

    with pytest.raises(ValueError):
        # Incompatible bases
        pulse = testutil.rand_pulse_sequence(4, 1, btype='GGM')
        cpulse = deepcopy(pulse)
        cpulse.basis = ff.Basis.pauli(2)
        pulse_sequence.concatenate_without_filter_function([pulse, cpulse])

    pulse = pulse_sequence.concatenate_without_filter_function(
        [pulse, pulse], return_identifier_mappings=False
    )
    assert not pulse.is_cached('filter function')


def test_concatenate_with_filter_function_SE1():
    """
    Concatenate two Spin Echos with the first having a filter function.
    """
    tau = 10
    tau_pi = 1e-4
    omega = np.logspace(-1, 2, 500)
    n = 1

    H_c_SE, dt_SE = testutil.generate_dd_hamiltonian(n, tau=tau,
                                                     tau_pi=tau_pi,
                                                     dd_type='cpmg')

    H_n_SE = [[util.paulis[3], np.ones_like(dt_SE)]]
    SE_1 = ff.PulseSequence(H_c_SE, H_n_SE, dt_SE)
    SE_2 = ff.PulseSequence(H_c_SE, H_n_SE, dt_SE)

    H_c_CPMG, dt_CPMG = testutil.generate_dd_hamiltonian(2*n, tau=2*tau,
                                                         tau_pi=tau_pi,
                                                         dd_type='cpmg')

    H_n_CPMG = [[util.paulis[3], np.ones_like(dt_CPMG)]]
    CPMG = ff.PulseSequence(H_c_CPMG, H_n_CPMG, dt_CPMG)

    SE_1.cache_filter_function(omega)
    CPMG.cache_filter_function(omega)

    CPMG_concat = SE_1 @ SE_2

    assert 'total_phases' in SE_1.frequency_data
    assert 'total_propagator' in SE_1.data
    assert 'total_propagator_liouville' in SE_1.data
    assert 'total_phases' in CPMG.frequency_data
    assert 'total_propagator' in CPMG.data
    assert 'total_propagator_liouville' in CPMG.data
    assert 'total_phases' in CPMG_concat.frequency_data
    assert 'total_propagator' in CPMG_concat.data
    assert 'total_propagator_liouville' in CPMG_concat.data

    assert CPMG_concat == CPMG
    assert_allclose(CPMG_concat.frequency_data['filter_function'],
                    CPMG.frequency_data['filter_function'], rtol=1e-11)


def test_concatenate_with_filter_function_SE2():
    """
    Concatenate two Spin Echos with the second having a filter function.
    """
    tau = 10
    tau_pi = 1e-4
    omega = np.logspace(-1, 2, 500)
    n = 1

    H_c_SE, dt_SE = testutil.generate_dd_hamiltonian(n, tau=tau,
                                                     tau_pi=tau_pi,
                                                     dd_type='cpmg')

    H_n_SE = [[util.paulis[3], np.ones_like(dt_SE)]]
    SE_1 = ff.PulseSequence(H_c_SE, H_n_SE, dt_SE)
    SE_2 = ff.PulseSequence(H_c_SE, H_n_SE, dt_SE)

    H_c_CPMG, dt_CPMG = testutil.generate_dd_hamiltonian(2*n, tau=2*tau,
                                                         tau_pi=tau_pi,
                                                         dd_type='cpmg')

    H_n_CPMG = [[util.paulis[3], np.ones_like(dt_CPMG)]]
    CPMG = ff.PulseSequence(H_c_CPMG, H_n_CPMG, dt_CPMG)

    SE_2.cache_filter_function(omega)
    CPMG.cache_filter_function(omega)

    CPMG_concat = SE_1 @ SE_2

    assert 'total_phases' in SE_2.frequency_data
    assert 'total_propagator' in SE_2.data
    assert 'total_propagator_liouville' in SE_2.data
    assert 'total_phases' in CPMG.frequency_data
    assert 'total_propagator' in CPMG.data
    assert 'total_propagator_liouville' in CPMG.data
    assert 'total_phases' in CPMG_concat.frequency_data
    assert 'total_propagator' in CPMG_concat.data
    assert 'total_propagator_liouville' in CPMG_concat.data

    assert CPMG_concat == CPMG
    assert_allclose(CPMG_concat.frequency_data['filter_function'],
                    CPMG.frequency_data['filter_function'], rtol=1e-11)


def test_concatenate_with_filter_function_SE12():
    """Concatenate two Spin Echos with both having a filter function."""
    tau = 10
    tau_pi = 1e-4
    omega = np.logspace(-1, 2, 500)
    n = 1

    H_c_SE, dt_SE = testutil.generate_dd_hamiltonian(n, tau=tau,
                                                     tau_pi=tau_pi,
                                                     dd_type='cpmg')

    H_n_SE = [[util.paulis[3], np.ones_like(dt_SE)]]
    SE_1 = ff.PulseSequence(H_c_SE, H_n_SE, dt_SE)
    SE_2 = ff.PulseSequence(H_c_SE, H_n_SE, dt_SE)

    H_c_CPMG, dt_CPMG = testutil.generate_dd_hamiltonian(2*n, tau=2*tau,
                                                         tau_pi=tau_pi,
                                                         dd_type='cpmg')

    H_n_CPMG = [[util.paulis[3], np.ones_like(dt_CPMG)]]
    CPMG = ff.PulseSequence(H_c_CPMG, H_n_CPMG, dt_CPMG)

    SE_1.cache_filter_function(omega)
    SE_2.cache_filter_function(omega)
    CPMG.cache_filter_function(omega)

    CPMG_concat = SE_1 @ SE_2

    assert 'total_phases' in SE_1.frequency_data
    assert 'total_propagator' in SE_1.data
    assert 'total_propagator_liouville' in SE_1.data
    assert 'total_phases' in SE_2.frequency_data
    assert 'total_propagator' in SE_2.data
    assert 'total_propagator_liouville' in SE_2.data
    assert 'total_phases' in CPMG.frequency_data
    assert 'total_propagator' in CPMG.data
    assert 'total_propagator_liouville' in CPMG.data
    assert 'total_phases' in CPMG_concat.frequency_data
    assert 'total_propagator' in CPMG_concat.data
    assert 'total_propagator_liouville' in CPMG_concat.data

    assert CPMG_concat == CPMG
    assert_allclose(CPMG_concat.frequency_data['filter_function'],
                    CPMG.frequency_data['filter_function'], rtol=1e-11)


def test_concatenate_4_spin_echos():
    """Concatenate four Spin Echos with a random one having a filter
    function
    """
    tau = 1
    tau_pi = 1e-4
    omega = np.logspace(-2, 1, 200)
    n = 1

    H_c_SE, dt_SE = testutil.generate_dd_hamiltonian(n, tau=tau,
                                                     tau_pi=tau_pi,
                                                     dd_type='cpmg')

    H_n_SE = [[util.paulis[3], np.ones_like(dt_SE)]]
    SE = [ff.PulseSequence(H_c_SE, H_n_SE, dt_SE) for _ in range(4)]

    H_c_CPMG, dt_CPMG = testutil.generate_dd_hamiltonian(4*n, tau=4*tau,
                                                         tau_pi=tau_pi,
                                                         dd_type='cpmg')

    H_n_CPMG = [[util.paulis[3], np.ones_like(dt_CPMG)]]
    CPMG = ff.PulseSequence(H_c_CPMG, H_n_CPMG, dt_CPMG)

    SE[rng.integers(0, len(SE)-1)].cache_filter_function(omega)
    CPMG.cache_filter_function(omega)

    CPMG_concat_1 = ff.concatenate(SE)
    # Clean up so that we start from one SE with cached filter_function again
    for se in SE:
        se.cleanup('all')

    SE[rng.integers(0, len(SE)-1)].cache_filter_function(omega)
    CPMG_concat_2 = SE[0] @ SE[1] @ SE[2] @ SE[3]

    assert CPMG == CPMG_concat_1
    assert CPMG == CPMG_concat_2
    assert_allclose(CPMG_concat_1.frequency_data['filter_function'],
                    CPMG.frequency_data['filter_function'], rtol=1e-10)
    assert_allclose(CPMG_concat_2.frequency_data['filter_function'],
                    CPMG.frequency_data['filter_function'], rtol=1e-10)


def test_concatenate_split_cnot():
    """Split up cnot and concatenate the parts."""
    c_opers, c_coeffs, dt = testutil.subspace_opers, testutil.c_coeffs, testutil.dt
    n_opers = c_opers
    n_coeffs = testutil.n_coeffs

    H_c = list(zip(c_opers, c_coeffs))
    H_n = list(zip(n_opers, n_coeffs))
    omega = np.logspace(-2, 1, 200)

    cnot_whole = ff.PulseSequence(H_c, H_n, dt)

    cnot_sliced = [
        ff.PulseSequence(list(zip(c_opers, [c[:10] for c in c_coeffs])),
                         list(zip(n_opers, [n[:10] for n in n_coeffs])),
                         dt[:10]),
        ff.PulseSequence(list(zip(c_opers, [c[10:15] for c in c_coeffs])),
                         list(zip(n_opers, [n[10:15] for n in n_coeffs])),
                         dt[10:15]),
        ff.PulseSequence(list(zip(c_opers, [c[15:100] for c in c_coeffs])),
                         list(zip(n_opers, [n[15:100] for n in n_coeffs])),
                         dt[15:100]),
        ff.PulseSequence(list(zip(c_opers,
                                  [c[100:245] for c in c_coeffs])),
                         list(zip(n_opers,
                                  [n[100:245] for n in n_coeffs])),
                         dt[100:245]),
        ff.PulseSequence(list(zip(c_opers, [c[245:] for c in c_coeffs])),
                         list(zip(n_opers, [n[245:] for n in n_coeffs])),
                         dt[245:])
    ]

    cnot_concatenated = ff.concatenate(cnot_sliced)

    assert cnot_whole == cnot_concatenated

    cnot_concatenated.cache_filter_function(omega)
    cnot_whole.cache_filter_function(omega)

    assert cnot_whole == cnot_concatenated
    assert_array_equal(cnot_whole.frequency_data['filter_function'],
                       cnot_concatenated.frequency_data['filter_function'])

    # Test concatenation if different child sequences have a filter
    # function already calculated
    cnot_sliced = [
        ff.PulseSequence(list(zip(c_opers, [c[:100] for c in c_coeffs])),
                         list(zip(n_opers, [n[:100] for n in n_coeffs])),
                         dt[:100]),
        ff.PulseSequence(list(zip(c_opers,
                                  [c[100:150] for c in c_coeffs])),
                         list(zip(n_opers,
                                  [n[100:150] for n in n_coeffs])),
                         dt[100:150]),
        ff.PulseSequence(list(zip(c_opers, [c[150:] for c in c_coeffs])),
                         list(zip(n_opers, [n[150:] for n in n_coeffs])),
                         dt[150:])
    ]

    atol = 1e-12
    rtol = 1e-10

    for slice_1, slice_2 in product(cnot_sliced, cnot_sliced):

        for cnot_slice in cnot_sliced:
            cnot_slice.cleanup('all')

        slice_1.cache_filter_function(omega)
        slice_2.cache_filter_function(omega)

        cnot_concatenated = ff.concatenate(cnot_sliced)

        assert_array_equal(cnot_whole.omega, cnot_concatenated.omega)
        assert_allclose(cnot_whole.frequency_data['filter_function'],
                        cnot_concatenated.frequency_data['filter_function'],
                        rtol, atol)


def test_second_order():
    for d, n_dt in zip(rng.integers(2, 5, 10), rng.integers(3, 11, 10)):
        pulse = testutil.rand_pulse_sequence(d, n_dt)
        omega = util.get_sample_frequencies(pulse, 11)

        # Split at random index
        idx = rng.integers(1, n_dt-1)
        pulses = pulse[:idx], pulse[idx:]
        for pls in pulses:
            pls.cleanup('frequency dependent')
            pls.cache_filter_function(omega, order=1, cache_intermediates=True)
            pls.cache_filter_function(omega, order=2, cache_intermediates=True)

        concat_pulse = ff.concatenate(pulses, calc_second_order_FF=True)
        assert_allclose(concat_pulse.get_filter_function(omega, order=2),
                        pulse.get_filter_function(omega, order=2),
                        atol=1e-13)

        # Split into pulses with single time segments
        pulses = list(pulse)
        pulse.cache_filter_function(omega, order=1, cache_intermediates=True)
        pulse.cache_filter_function(omega, order=2, cache_intermediates=True)
        for pls in pulses:
            pls.cache_filter_function(omega, order=1, cache_intermediates=True)
            pls.cache_filter_function(omega, order=2, cache_intermediates=True)

        concat_pulse = ff.concatenate(pulses, calc_second_order_FF=True)
        assert_allclose(concat_pulse.get_filter_function(omega, order=2),
                        pulse.get_filter_function(omega, order=2),
                        atol=1e-13)

    # Assert some assertions
    pulses[rng.integers(0, len(pulses))]._intermediates.clear()
    with pytest.raises(ValueError):
        ff.concatenate(pulses, calc_second_order_FF=True)


def test_different_n_opers():
    """Test behavior when concatenating with different n_opers."""
    for d, n_dt in zip(rng.integers(2, 5, 20),
                       rng.integers(1, 11, 20)):
        opers = testutil.rand_herm_traceless(d, 10)
        letters = np.array(sample(list(string.ascii_letters), 10))
        n_idx = sample(range(10), rng.integers(2, 5))
        c_idx = sample(range(10), rng.integers(2, 5))
        n_opers = opers[n_idx]
        c_opers = opers[c_idx]
        n_coeffs = np.ones((n_opers.shape[0], n_dt))
        n_coeffs *= np.abs(rng.standard_normal((n_opers.shape[0], 1)))
        c_coeffs = rng.standard_normal((c_opers.shape[0], n_dt))
        dt = np.abs(rng.standard_normal(n_dt))
        n_ids = np.array([''.join(c) for c in letters[n_idx]])
        c_ids = np.array([''.join(c) for c in letters[c_idx]])

        pulse_1 = ff.PulseSequence(list(zip(c_opers, c_coeffs, c_ids)),
                                   list(zip(n_opers, n_coeffs, n_ids)),
                                   dt)
        permutation = rng.permutation(range(n_opers.shape[0]))
        pulse_2 = ff.PulseSequence(list(zip(c_opers, c_coeffs, c_ids)),
                                   list(zip(n_opers[permutation],
                                            n_coeffs[permutation],
                                            n_ids[permutation])),
                                   dt)

        # draw more noise indices, but make sure they're not exactly the same
        while sorted(more_n_idx := sample(range(10), rng.integers(2, 5))) == sorted(n_idx):
            continue
        more_n_opers = opers[more_n_idx]
        more_n_coeffs = np.ones((more_n_opers.shape[0], n_dt))
        more_n_coeffs *= np.abs(rng.standard_normal(
            (more_n_opers.shape[0], 1)))
        more_n_ids = np.array([''.join(c) for c in letters[more_n_idx]])
        pulse_3 = ff.PulseSequence(list(zip(c_opers, c_coeffs, c_ids)),
                                   list(zip(more_n_opers, more_n_coeffs,
                                            more_n_ids)),
                                   dt)

        nontrivial_n_coeffs = np.abs(rng.standard_normal(
            (n_opers.shape[0], n_dt)))
        pulse_4 = ff.PulseSequence(list(zip(c_opers, c_coeffs, c_ids)),
                                   list(zip(more_n_opers,
                                            nontrivial_n_coeffs,
                                            more_n_ids)),
                                   dt)

        omega = np.geomspace(.1, 10, 50)

        # Test caching
        with pytest.raises(ValueError):
            ff.concatenate([pulse_1, pulse_3],
                           calc_filter_function=True)

        with pytest.raises(ValueError):
            ff.concatenate([pulse_1, pulse_3],
                           calc_pulse_correlation_FF=True)

        pulse_1.cache_filter_function(omega)
        pulse_2.cache_filter_function(omega)
        pulse_3.cache_filter_function(omega)
        pulse_11 = ff.concatenate([pulse_1, pulse_1])
        pulse_12 = ff.concatenate([pulse_1, pulse_2])
        pulse_13_1 = ff.concatenate([pulse_1, pulse_3])
        pulse_13_2 = ff.concatenate([pulse_1, pulse_3],
                                    calc_filter_function=True)

        # concatenate pulses with different n_opers and nontrivial sens.
        subset = (set.issubset(set(pulse_1.n_oper_identifiers),
                               set(pulse_4.n_oper_identifiers))
                  or set.issubset(set(pulse_4.n_oper_identifiers),
                                  set(pulse_1.n_oper_identifiers)))

        if not subset and (len(pulse_1.dt) > 1 or len(pulse_4.dt) > 1):
            with pytest.raises(ValueError):
                pulse_1 @ pulse_4

        assert pulse_11 == pulse_12
        # Filter functions should be the same even though pulse_2 has
        # different n_oper ordering
        assert_allclose(pulse_11.frequency_data['control_matrix'],
                        pulse_12.frequency_data['control_matrix'], atol=1e-12)
        assert_allclose(pulse_11.frequency_data['filter_function'],
                        pulse_12.frequency_data['filter_function'], atol=1e-12)

        should_be_cached = False
        for i in n_idx:
            if i in more_n_idx:
                should_be_cached = True
        assert pulse_13_1.is_cached('filter_function') == should_be_cached

        # Test forcibly caching
        assert pulse_13_2.is_cached('filter_function')

        with pytest.warns(UserWarning):
            # Issues a warning and disables second order calculation if unequal nopers
            result = ff.concatenate([pulse_1, pulse_3], calc_second_order_FF=True)
            assert not result.is_cached('filter_function_2')


def test_concatenate_periodic():
    """Test concatenation for periodic Hamiltonians"""
    X, Y, Z = util.paulis[1:]
    A = 0.01
    omega_0 = 1
    omega_d = omega_0
    tau = np.pi/A
    omega = np.logspace(np.log10(omega_0) - 3, np.log10(omega_0) + 3, 1001)

    t = np.linspace(0, tau, 1001)
    dt = np.diff(t)
    H_c = [[Z, [omega_0/2]*len(dt)],
           [X, A*np.cos(omega_d*t[1:])]]
    H_n = [[Z, np.ones_like(dt)],
           [X, np.ones_like(dt)]]

    NOT_LAB = ff.PulseSequence(H_c, H_n, dt)
    F_LAB = NOT_LAB.get_filter_function(omega)

    T = 2*np.pi/omega_d
    G = round(tau/T)
    t = np.linspace(0, T, int(T/NOT_LAB.dt[0])+1)
    dt = np.diff(t)

    H_c = [[Z, [omega_0/2]*len(dt)],
           [X, A*np.cos(omega_d*t[1:])]]
    H_n = [[Z, np.ones_like(dt)],
           [X, np.ones_like(dt)]]

    ATOMIC = ff.PulseSequence(H_c, H_n, dt)
    ATOMIC.cache_filter_function(omega)

    NOT_CC = ff.concatenate((ATOMIC for _ in range(G)))
    F_CC = NOT_CC.get_filter_function(omega)
    NOT_CC_PERIODIC = ff.concatenate_periodic(ATOMIC, G)
    F_CC_PERIODIC = NOT_CC_PERIODIC.get_filter_function(omega)

    # Have to do manual comparison due to floating point error. The high
    # rtol is due to 1e-21/1e-19 occurring once.
    attrs = ('dt', 'c_opers', 'c_coeffs', 'n_opers', 'n_coeffs')
    for attr in attrs:
        assert_allclose(getattr(NOT_LAB, attr),
                        getattr(NOT_CC, attr),
                        atol=1e-15, rtol=1e2)
        assert_allclose(getattr(NOT_LAB, attr),
                        getattr(NOT_CC_PERIODIC, attr),
                        atol=1e-15, rtol=1e2)

    # Check if stuff is cached
    assert 'total_phases' in NOT_CC.frequency_data
    assert 'total_propagator' in NOT_CC.data
    assert 'total_propagator_liouville' in NOT_CC.data
    # concatenate_periodic does not cache phase factors
    assert 'total_phases' in NOT_CC_PERIODIC.frequency_data
    assert 'total_propagator' in NOT_CC_PERIODIC.data
    assert 'total_propagator_liouville' in NOT_CC_PERIODIC.data

    assert_allclose(F_LAB, F_CC, atol=1e-13)
    assert_allclose(F_LAB, F_CC_PERIODIC, atol=1e-13)

    # Random tests, make sure we test for G=1
    for d, G in zip(rng.integers(2, 7, 11), np.concatenate([[1], rng.integers(2, 1000, 10)])):
        pulse = testutil.rand_pulse_sequence(d, 5, 2, 2)
        pulse.cache_filter_function(rng.random(37))
        a = ff.concatenate(repeat(pulse, G))
        b = ff.concatenate_periodic(pulse, G)
        assert a == b
        assert_allclose(a.frequency_data['control_matrix'],
                        b.frequency_data['control_matrix'])
        assert_allclose(a.frequency_data['filter_function'],
                        b.frequency_data['filter_function'])

        cm = ff.numeric.calculate_control_matrix_periodic(
            pulse.get_total_phases(pulse.omega),
            pulse.get_control_matrix(pulse.omega),
            pulse.total_propagator_liouville,
            G, check_invertible=False
        )
        # Check mostly always equal
        assert np.isclose(cm, a.frequency_data['control_matrix']).mean() > 0.9


def test_pulse_correlations():
    """Test calculating pulse correlation quantities."""
    for d, n_dt in zip(testutil.rng.integers(2, 7, 11),
                       testutil.rng.integers(1, 5, 11)):
        pulses = [testutil.rand_pulse_sequence(d, n_dt, 1, 2)
                  for _ in range(testutil.rng.integers(2, 7))]
        for pulse in pulses[1:]:
            # Otherwise cannot concatenate
            pulse.n_opers = pulses[0].n_opers
            pulse.n_oper_identifiers = pulses[0].n_oper_identifiers

        omega = util.get_sample_frequencies(pulse, n_samples=51)
        pulse = ff.concatenate(pulses, calc_pulse_correlation_FF=True,
                               omega=omega, which='generalized')

        spectra = [
            1e-6/abs(omega),
            1e-6/np.power.outer(abs(omega), np.arange(2)).T,
            np.array([[1e-6/abs(omega)**0.7,
                       1e-6/(1 + omega**2) + 1j*1e-6*omega],
                      [1e-6/(1 + omega**2) - 1j*1e-6*omega,
                       1e-6/abs(omega)**0.7]])
        ]

        idx = testutil.rng.choice(np.arange(2), testutil.rng.integers(1, 3),
                                  replace=False)
        identifiers = pulse.n_oper_identifiers[idx]

        funcs = [numeric.infidelity,
                 numeric.calculate_decay_amplitudes,
                 numeric.calculate_cumulant_function]

        R = pulse.get_control_matrix(omega)
        R_pc = pulse.get_pulse_correlation_control_matrix()
        F = pulse.get_filter_function(omega)
        F_gen = pulse.get_filter_function(omega, 'generalized')
        F_pc = pulse.get_pulse_correlation_filter_function()
        F_pc_gen = pulse.get_pulse_correlation_filter_function(
            'generalized')

        for i, spectrum in enumerate(spectra):
            if i == 0:
                S = spectrum
            elif i == 1:
                S = spectrum[idx]
            elif i == 2:
                S = spectrum[idx[None, :], idx[:, None]]

            for func in funcs:
                with pytest.raises(util.CalculationError):
                    func(ff.concatenate(pulses), S, omega,
                         which='correlations')

                with pytest.raises(ValueError):
                    func(pulse, S, omega + 1, which='correlations')

                pulse._R = R
                pulse._R_pc = R_pc
                correl = func(pulse, S, omega, identifiers,
                              which='correlations')
                total = func(pulse, S, omega, identifiers,
                             which='total')
                pulse._R = None
                pulse._R_pc = None

                assert_allclose(correl.sum((0, 1)), total, atol=1e-14)

                pulse._frequency_data['filter_function'] = F
                pulse._frequency_data['filter_function_gen'] = F_gen
                pulse._frequency_data['filter_function_pc'] = F_pc
                pulse._frequency_data['filter_function_pc_gen'] = F_pc_gen
                correl = func(pulse, S, omega, identifiers, which='correlations')
                total = func(pulse, S, omega, identifiers, which='total')
                del pulse._frequency_data['filter_function']
                del pulse._frequency_data['filter_function_gen']
                del pulse._frequency_data['filter_function_pc']
                del pulse._frequency_data['filter_function_pc_gen']

                assert_allclose(correl.sum((0, 1)), total, atol=1e-14)

                if func != numeric.infidelity:
                    pulse._R = R
                    pulse._R_pc = R_pc
                    correl = func(pulse, S, omega, identifiers,
                                  which='correlations',
                                  memory_parsimonious=True)
                    total = func(pulse, S, omega, identifiers,
                                 which='total',
                                 memory_parsimonious=True)
                    pulse._R = None
                    pulse._R_pc = None

                    assert_allclose(correl.sum((0, 1)), total, atol=1e-14)

                    pulse._frequency_data['filter_function'] = F
                    pulse._frequency_data['filter_function_gen'] = F_gen
                    pulse._frequency_data['filter_function_pc'] = F_pc
                    pulse._frequency_data['filter_function_pc_gen'] = F_pc_gen
                    correl = func(pulse, S, omega, identifiers,
                                  which='correlations',
                                  memory_parsimonious=True)
                    total = func(pulse, S, omega, identifiers,
                                 which='total',
                                 memory_parsimonious=True)
                    del pulse._frequency_data['filter_function']
                    del pulse._frequency_data['filter_function_gen']
                    del pulse._frequency_data['filter_function_pc']
                    del pulse._frequency_data['filter_function_pc_gen']

                    assert_allclose(correl.sum((0, 1)), total, atol=1e-14)
