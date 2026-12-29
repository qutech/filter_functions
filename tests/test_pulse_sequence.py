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
"""
This module tests the pulse sequence API.
"""
import copy
import string

import numpy as np
import pytest
import sparse
from numpy.testing import assert_allclose, assert_array_equal

import filter_functions as ff
from filter_functions import numeric, util
from tests import testutil
from tests.testutil import rng


def test_pulse_sequence_constructor():
    """Test constructing a PulseSequence."""
    base_pulse = testutil.rand_pulse_sequence(2, 5, 3, 3)
    H_c = list(zip(base_pulse.c_opers, base_pulse.c_coeffs,
                   base_pulse.c_oper_identifiers))
    H_n = list(zip(base_pulse.n_opers, base_pulse.n_coeffs,
                   base_pulse.n_oper_identifiers))
    dt = base_pulse.dt

    for i in range(3):
        H_c[i] = list(H_c[i])
        H_n[i] = list(H_n[i])

    with pytest.raises(TypeError):
        # Not enough positional arguments
        ff.PulseSequence(H_c, H_n)

    with pytest.raises(TypeError):
        # dt not a sequence
        ff.PulseSequence(H_c, H_n, dt[0])

    idx = rng.integers(0, 5)
    with pytest.raises(ValueError):
        # negative dt
        dt[idx] *= -1
        ff.PulseSequence(H_c, H_n, dt)

    dt[idx] *= -1
    with pytest.raises(ValueError):
        # imaginary dt
        dt = dt.astype(complex)
        dt[idx] += 1j
        ff.PulseSequence(H_c, H_n, dt)

    dt = dt.real
    basis = ff.Basis.pauli(1)
    with pytest.raises(ValueError):
        # basis not Basis instance
        ff.PulseSequence(H_c, H_n, dt, basis.view(np.ndarray))

    with pytest.raises(ValueError):
        # basis not square
        ff.PulseSequence(H_c, H_n, dt, basis.reshape(4, 1, 4))

    with pytest.raises(TypeError):
        # Control Hamiltonian not sequence
        ff.PulseSequence(15, H_n, dt)

    with pytest.raises(TypeError):
        # Noise Hamiltonian not sequence
        ff.PulseSequence(H_c, 15, dt)

    idx = rng.integers(0, 3)
    with pytest.raises(TypeError):
        # Control Hamiltonian element not sequence
        H_c[idx] = dict(H_c[idx])
        ff.PulseSequence(H_c, H_n, dt)

    H_c[idx] = list(H_c[idx])
    with pytest.raises(TypeError):
        # Noise Hamiltonian element not sequence
        H_n[idx] = dict(H_n[idx])
        ff.PulseSequence(H_c, H_n, dt)

    H_n[idx] = list(H_n[idx])
    with pytest.raises(TypeError):
        # Control operators wrong type
        oper = H_c[idx][0].copy()
        H_c[idx][0] = dict(H_c[idx][0])
        ff.PulseSequence(H_c, H_n, dt)

    H_c[idx][0] = oper
    with pytest.raises(TypeError):
        # Noise operators wrong type
        oper = H_n[idx][0].copy()
        H_n[idx][0] = dict(H_n[idx][0])
        ff.PulseSequence(H_c, H_n, dt)

    H_n[idx][0] = oper
    with pytest.raises(TypeError):
        # Control coefficients wrong type
        coeff = H_c[idx][1].copy()
        H_c[idx][1] = H_c[idx][1][0]
        ff.PulseSequence(H_c, H_n, dt)

    H_c[idx][1] = coeff
    with pytest.raises(TypeError):
        # Noise coefficients wrong type
        coeff = H_n[idx][1].copy()
        H_n[idx][1] = H_n[idx][1][0]
        ff.PulseSequence(H_c, H_n, dt)

    H_n[idx][1] = coeff
    with pytest.raises(ValueError):
        # Control operators not 2d
        for hc in H_c:
            hc[0] = np.tile(hc[0], (rng.integers(2, 11), 1, 1))
        ff.PulseSequence(H_c, H_n, dt)

    for hc in H_c:
        hc[0] = hc[0][0]
    with pytest.raises(ValueError):
        # Noise operators not 2d
        for hn in H_n:
            hn[0] = np.tile(hn[0], (rng.integers(2, 11), 1, 1))
        ff.PulseSequence(H_c, H_n, dt)

    for hn in H_n:
        hn[0] = hn[0][0]
    with pytest.raises(ValueError):
        # Control operators not square
        for hc in H_c:
            hc[0] = np.tile(hc[0].reshape(1, 4), (2, 1))
        ff.PulseSequence(H_c, H_n, dt)

    for hc in H_c:
        hc[0] = hc[0][0].reshape(2, 2)
    with pytest.raises(ValueError):
        # Noise operators not square
        for hn in H_n:
            hn[0] = np.tile(hn[0].reshape(1, 4), (2, 1))
        ff.PulseSequence(H_c, H_n, dt)

    for hn in H_n:
        hn[0] = hn[0][0].reshape(2, 2)
    with pytest.raises(ValueError):
        # Control and noise operators not same dimension
        for hn in H_n:
            hn[0] = np.block([[hn[0], hn[0]], [hn[0], hn[0]]])
        ff.PulseSequence(H_c, H_n, dt)

    for hn in H_n:
        hn[0] = hn[0][:2, :2]
    with pytest.raises(ValueError):
        # Control identifiers not unique
        identifier = H_c[idx][2]
        H_c[idx][2] = H_c[idx-1][2]
        ff.PulseSequence(H_c, H_n, dt)

    H_c[idx][2] = identifier
    with pytest.raises(ValueError):
        # Noise identifiers not unique
        identifier = H_n[idx][2]
        H_n[idx][2] = H_n[idx-1][2]
        ff.PulseSequence(H_c, H_n, dt)

    H_n[idx][2] = identifier
    coeffs = []
    with pytest.raises(ValueError):
        # Control coefficients not same length as dt
        for hc in H_c:
            coeffs.append(hc[1][-2:])
            hc[1] = hc[1][:-2]
        ff.PulseSequence(H_c, H_n, dt)

    for i, c in enumerate(coeffs):
        H_c[i][1] = np.concatenate((H_c[i][1], c))
    with pytest.raises(ValueError):
        # Noise coefficients not same length as dt
        for hn in H_n:
            hn[1] = hn[1][:-2]
        ff.PulseSequence(H_c, H_n, dt)

    for i, c in enumerate(coeffs):
        H_n[i][1] = np.concatenate((H_n[i][1], c))
    pulse = ff.PulseSequence(H_c, H_n, dt)
    # Hit __str__ and __repr__ methods
    repr(pulse)
    str(pulse)

    # Fewer identifiers than opers
    pulse_2 = ff.PulseSequence(
        [[util.paulis[1], [1], 'X'],
         [util.paulis[2], [1]]],
        [[util.paulis[1], [1]],
         [util.paulis[2], [1], 'Y']],
        [1]
    )
    assert_array_equal(pulse_2.c_oper_identifiers, ('A_1', 'X'))
    assert_array_equal(pulse_2.n_oper_identifiers, ('B_0', 'Y'))


def test_copy():
    pulse = testutil.rand_pulse_sequence(2, 2)
    old_copers = pulse.c_opers.copy()

    copied = copy.copy(pulse)
    deepcopied = copy.deepcopy(pulse)

    assert pulse == copied
    assert pulse == deepcopied

    pulse.c_opers[...] = rng.standard_normal(size=pulse.c_opers.shape)

    assert_array_equal(pulse.c_opers, copied.c_opers)
    assert_array_equal(old_copers, deepcopied.c_opers)

    assert pulse == copied
    assert pulse != deepcopied


def test_pulse_sequence_attributes():
    """Test attributes of single instance"""
    X, Y, Z = util.paulis[1:]
    n_dt = rng.integers(1, 10)

    # trivial case
    A = ff.PulseSequence([[X, rng.standard_normal(n_dt), 'X']],
                         [[Z, rng.standard_normal(n_dt), 'Z']],
                         np.abs(rng.standard_normal(n_dt)))
    assert not (A == 1)
    assert A != 1

    # different number of time steps
    B = ff.PulseSequence([[X, rng.standard_normal(n_dt+1), 'X']],
                         [[Z, rng.standard_normal(n_dt+1), 'Z']],
                         np.abs(rng.standard_normal(n_dt+1)))
    assert not (A == B)
    assert A != B

    # different time steps
    B = ff.PulseSequence(
        list(zip(A.c_opers, A.c_coeffs, A.c_oper_identifiers)),
        list(zip(A.n_opers, A.n_coeffs, A.n_oper_identifiers)),
        np.abs(rng.standard_normal(n_dt))
    )
    assert not (A == B)
    assert A != B

    # different control opers
    B = ff.PulseSequence(
        list(zip([Y], A.c_coeffs, A.c_oper_identifiers)),
        list(zip(A.n_opers, A.n_coeffs, A.n_oper_identifiers)),
        A.dt
    )
    assert not (A == B)
    assert A != B

    # different control coeffs
    B = ff.PulseSequence(
        list(zip(A.c_opers, [rng.standard_normal(n_dt)],
                 A.c_oper_identifiers)),
        list(zip(A.n_opers, A.n_coeffs, A.n_oper_identifiers)),
        A.dt
    )
    assert not (A == B)
    assert A != B

    # different noise opers
    B = ff.PulseSequence(
        list(zip(A.c_opers, A.c_coeffs, A.c_oper_identifiers)),
        list(zip([Y], A.n_coeffs, A.n_oper_identifiers)),
        A.dt
    )
    assert not (A == B)
    assert A != B

    # different noise coeffs
    B = ff.PulseSequence(
        list(zip(A.c_opers, A.c_coeffs, A.c_oper_identifiers)),
        list(zip(A.n_opers, [rng.standard_normal(n_dt)],
                 A.n_oper_identifiers)),
        A.dt
    )
    assert not (A == B)
    assert A != B

    # different control oper identifiers
    B = ff.PulseSequence(
        list(zip(A.c_opers, A.c_coeffs, ['foobar'])),
        list(zip(A.n_opers, A.n_coeffs, A.n_oper_identifiers)),
        A.dt
    )
    assert not (A == B)
    assert A != B

    # different noise oper identifiers
    B = ff.PulseSequence(
        list(zip(A.c_opers, A.c_coeffs, A.c_oper_identifiers)),
        list(zip(A.n_opers, A.n_coeffs, ['foobar'])),
        A.dt
    )
    assert not (A == B)
    assert A != B

    # different bases
    elem = testutil.rand_herm_traceless(2)
    B = ff.PulseSequence(
        list(zip(A.c_opers, A.c_coeffs, A.c_oper_identifiers)),
        list(zip(A.n_opers, A.n_coeffs, A.n_oper_identifiers)),
        A.dt,
        ff.Basis(elem)
    )
    assert not (A == B)
    assert A != B

    # Test sparse operators for whatever reason
    A = ff.PulseSequence([[util.paulis[1], [1]]],
                         [[sparse.COO.from_numpy(util.paulis[2]), [2]]],
                         [3])
    B = ff.PulseSequence([[sparse.COO.from_numpy(util.paulis[1]), [1]]],
                         [[util.paulis[2], [2]]],
                         [3])
    assert A == B

    # Diagonalization attributes
    A.diagonalize()
    assert A.eigvals is not None
    assert A.eigvecs is not None
    assert A.propagators is not None

    A.cleanup('conservative')
    assert A.eigvals is not None
    A.cleanup('conservative')
    assert A.eigvecs is not None
    A.cleanup('conservative')
    assert A.propagators is not None

    aliases = {'eigenvalues': 'eigvals',
               'eigenvectors': 'eigvecs',
               'propagators': 'propagators',
               'total propagator': 'total_propagator',
               'total propagator liouville': 'total_propagator_liouville'}
    frequency_aliases = {
        'frequencies': 'omega',
        'total phases': 'total_phases',
        'filter function': 'filter_function',
        'fidelity filter function': 'filter_function',
        'generalized filter function': 'filter_function_gen',
        'pulse correlation filter function': 'filter_function_pc',
        'fidelity pulse correlation filter function': 'filter_function_pc',
        'generalized pulse correlation filter function': 'filter_function_pc_gen',
        'control matrix': 'control_matrix',
        'pulse correlation control matrix': 'control_matrix_pc'
    }

    for alias, attr in {**aliases, **frequency_aliases}.items():
        # set mock attribute at random
        cached = bool(rng.integers(0, 2))
        cache = A._data if alias in aliases else A._frequency_data
        if cached:
            cache[attr] = 'foo'
        else:
            cache.pop(attr, None)

        assert A.is_cached(alias) == cached
        assert A.is_cached(alias.upper()) == cached
        assert A.is_cached(alias.replace(' ', '_')) == cached

    A.cleanup('all')

    # Test nbytes property
    a = A.nbytes
    A.diagonalize()
    b = A.nbytes
    A.cache_control_matrix([1])
    c = A.nbytes
    A.cleanup('frequency dependent')
    A.cache_control_matrix([1], cache_intermediates=True)
    d = A.nbytes
    assert a != b
    assert b != c
    assert c != d

    A.cleanup('all')

    # Test cleanup
    C = ff.concatenate((A, A), calc_pulse_correlation_FF=True,
                       which='generalized',
                       omega=util.get_sample_frequencies(A))
    C.diagonalize()
    attrs = ['eigvals', 'eigvecs', 'propagators']
    for attr in attrs:
        assert C.is_cached(attr)

    C.cleanup()
    for attr in attrs:
        assert not C.is_cached(attr)

    C.diagonalize()
    C.cache_control_matrix(A.omega)
    attrs.extend(['control_matrix', 'total_phases', 'total_propagator',
                  'total_propagator_liouville'])
    for attr in attrs:
        assert C.is_cached(attr)

    C.cleanup('greedy')
    for attr in attrs:
        assert not C.is_cached(attr)

    C.cache_filter_function(A.omega, which='generalized')
    for attr in attrs + ['omega', 'filter_function_gen',
                         'filter_function_pc_gen']:
        assert C.is_cached(attr)

    C = ff.concatenate((A, A), calc_pulse_correlation_FF=True,
                       which='fidelity', omega=A.omega)
    C.diagonalize()
    C.cache_filter_function(A.omega, which='fidelity')
    attrs.extend(['omega', 'filter_function', 'filter_function_pc'])
    for attr in attrs:
        assert C.is_cached(attr)

    C.cleanup('all')
    for attr in attrs + ['filter_function_gen', 'filter_function_pc_gen']:
        assert not C.is_cached(attr)

    C.cache_filter_function(A.omega, which='fidelity')
    C.cleanup('frequency dependent')
    freq_attrs = {'omega', 'control_matrix', 'filter_function',
                  'filter_function_gen', 'filter_function_pc',
                  'filter_function_pc_gen', 'total_phases'}
    for attr in freq_attrs:
        assert not C.is_cached(attr)

    for attr in set(attrs).difference(freq_attrs):
        assert C.is_cached(attr)

    # Test t, tau, and duration properties
    pulse = testutil.rand_pulse_sequence(2, 3, 1, 1)
    assert 't' not in pulse.data
    assert 'tau' not in pulse.data
    assert_array_equal(pulse.t, [0, *pulse.dt.cumsum()])
    assert pulse.tau == pulse.t[-1]
    assert pulse.duration == pulse.tau


def test_pulse_sequence_attributes_concat():
    """Test attributes of concatenated sequence."""
    X, Y, Z = util.paulis[1:]
    n_dt_1 = rng.integers(5, 11)
    x_coeff_1 = rng.standard_normal(n_dt_1)
    z_coeff_1 = rng.standard_normal(n_dt_1)
    dt_1 = np.abs(rng.standard_normal(n_dt_1))
    n_dt_2 = rng.integers(5, 11)
    y_coeff_2 = rng.standard_normal(n_dt_2)
    z_coeff_2 = rng.standard_normal(n_dt_2)
    dt_2 = np.abs(rng.standard_normal(n_dt_2))
    pulse_1 = ff.PulseSequence([[X, x_coeff_1]],
                               [[Z, z_coeff_1]],
                               dt_1)
    pulse_2 = ff.PulseSequence([[Y, y_coeff_2]],
                               [[Z, z_coeff_2]],
                               dt_2)
    pulse_3 = ff.PulseSequence([[Y, rng.standard_normal(2)],
                                [X, rng.standard_normal(2)]],
                               [[Z, np.abs(rng.standard_normal(2))]],
                               [1, 1])
    pulse_4 = ff.PulseSequence([[Y, rng.standard_normal(2)],
                                [X, rng.standard_normal(2)]],
                               [[Z, np.ones(2)]],
                               [1, 1])
    pulse_5 = ff.PulseSequence([[Y, np.zeros(5), 'A_0']],
                               [[Y, np.zeros(5), 'B_1']],
                               1 - rng.random(5))

    # Concatenate with different noise opers
    pulses = [testutil.rand_pulse_sequence(2, 1) for _ in range(2)]
    pulses[0].omega = np.arange(10)
    pulses[1].omega = np.arange(10)
    newpulse = ff.concatenate(pulses, calc_filter_function=True)
    assert newpulse.is_cached('filter function')

    with pytest.raises(TypeError):
        _ = pulse_1 @ rng.standard_normal((2, 2))

    # Concatenate pulses with same operators but different labels
    with pytest.raises(ValueError):
        pulse_1 @ pulse_3

    pulse_12 = pulse_1 @ pulse_2
    pulse_21 = pulse_2 @ pulse_1
    pulse_45 = pulse_4 @ pulse_5

    assert_array_equal(pulse_12.dt, [*dt_1, *dt_2])
    assert_array_equal(pulse_21.dt, [*dt_2, *dt_1])

    assert 't' not in pulse_12.data
    assert 't' not in pulse_21.data

    assert pulse_12.data['tau'] == pulse_1.tau + pulse_2.tau
    assert pulse_21.data['tau'] == pulse_1.tau + pulse_2.tau

    assert pulse_12.duration == pytest.approx(pulse_1.duration + pulse_2.duration, abs=5e-8)
    assert pulse_21.duration == pytest.approx(pulse_2.duration + pulse_1.duration, abs=5e-8)
    assert pulse_12.duration == pytest.approx(pulse_21.duration, abs=5e-8)

    assert_allclose(pulse_12.t, [*pulse_1.t, *(pulse_2.t[1:] + pulse_1.tau)])
    assert_allclose(pulse_21.t, [*pulse_2.t, *(pulse_1.t[1:] + pulse_2.tau)])

    assert_array_equal(pulse_12.c_opers, [X, Y])
    assert_array_equal(pulse_21.c_opers, [Y, X])

    assert_array_equal(pulse_12.c_oper_identifiers, ['A_0_0', 'A_0_1'])
    assert_array_equal(pulse_21.c_oper_identifiers, ['A_0_0', 'A_0_1'])

    assert_array_equal(pulse_12.c_coeffs,
                       [[*x_coeff_1, *np.zeros(n_dt_2)],
                        [*np.zeros(n_dt_1), *y_coeff_2]])
    assert_array_equal(pulse_21.c_coeffs,
                       [[*y_coeff_2, *np.zeros(n_dt_1)],
                        [*np.zeros(n_dt_2), *x_coeff_1]])

    assert_array_equal(pulse_12.n_opers, [Z])
    assert_array_equal(pulse_21.n_opers, [Z])

    assert_array_equal(pulse_12.n_oper_identifiers, ['B_0'])
    assert_array_equal(pulse_21.n_oper_identifiers, ['B_0'])

    assert_array_equal(pulse_12.n_coeffs, [[*z_coeff_1, *z_coeff_2]])
    assert_array_equal(pulse_21.n_coeffs, [[*z_coeff_2, *z_coeff_1]])

    # Make sure zero coefficients are handled correctly
    assert not np.any(np.isnan(pulse_45.c_coeffs))
    assert not np.any(np.isnan(pulse_45.n_coeffs))
    assert_array_equal(pulse_45.c_coeffs,
                       [[*pulse_4.c_coeffs[0], *np.zeros(5)],
                        [*pulse_4.c_coeffs[1], *np.zeros(5)]])
    assert_array_equal(pulse_45.n_coeffs,
                       [[*pulse_4.n_coeffs[0], *[pulse_4.n_coeffs[0, 0]]*5],
                        [*[pulse_5.n_coeffs[0, 0]]*2, *pulse_5.n_coeffs[0]]])

    omega = np.linspace(-100, 100, 101)
    pulses = (pulse_1, pulse_2, pulse_12, pulse_21)
    for pulse in pulses:
        assert 'total_phases' not in pulse.frequency_data
        assert 'total_propagator' not in pulse.data
        assert 'total_propagator_liouville' not in pulse.data

        total_phases = pulse.get_total_phases(omega)
        total_propagator = pulse.total_propagator
        total_propagator_liouville = pulse.total_propagator_liouville

        assert_array_equal(total_phases, pulse.frequency_data['total_phases'])
        assert_array_equal(total_propagator, pulse.data['total_propagator'])
        assert_array_equal(total_propagator_liouville,
                           pulse.data['total_propagator_liouville'])

    # Test custom identifiers
    letters = rng.choice(list(string.ascii_letters), size=(6, 5),
                         replace=False)
    ids = [''.join(c) for c in letters[:3]]
    labels = [''.join(c) for c in letters[3:]]
    pulse = ff.PulseSequence(
        list(zip([X, Y, Z], rng.standard_normal((3, 2)), ids, labels)),
        list(zip([X, Y, Z], rng.standard_normal((3, 2)), ids, labels)),
        [1, 1]
    )

    assert_array_equal(pulse.c_oper_identifiers, sorted(ids))
    assert_array_equal(pulse.n_oper_identifiers, sorted(ids))

    pulse = testutil.rand_pulse_sequence(2, 7, 1, 2)
    periodic_pulse = ff.concatenate_periodic(pulse, 7)

    assert 't' not in periodic_pulse.data
    assert periodic_pulse.data['tau'] == pulse.tau * 7
    assert_allclose(periodic_pulse.t, [0, *periodic_pulse.dt.cumsum()])


@pytest.fixture
def pulse_and_frequencies():
    pulse = testutil.rand_pulse_sequence(3, 4, 2, 3)
    omega = util.get_sample_frequencies(pulse, 33, spacing='linear')
    return pulse, omega


def test_cache_intermediates_liouville(pulse_and_frequencies):
    """Test caching of intermediate elements"""
    pulse, omega = pulse_and_frequencies
    ctrlmat = pulse.get_control_matrix(omega, cache_intermediates=True)
    filtfun = pulse.get_filter_function(omega, cache_intermediates=True)

    assert pulse.intermediates is not None
    assert_allclose(pulse.intermediates['control_matrix_step'].sum(0), ctrlmat)
    assert_allclose(numeric.calculate_filter_function(ctrlmat), filtfun)
    assert_allclose(pulse.intermediates['n_opers_transformed'],
                    numeric._transform_hamiltonian(pulse.eigvecs,
                                                   pulse.n_opers,
                                                   pulse.n_coeffs))
    eigvecs_prop = numeric._propagate_eigenvectors(pulse.propagators[:-1], pulse.eigvecs)
    basis_transformed = np.einsum('gba,kbc,gcd->gkad',
                                  eigvecs_prop.conj(), pulse.basis, eigvecs_prop)
    assert_allclose(pulse.intermediates['basis_transformed'], basis_transformed,
                    atol=1e-14)
    assert_allclose(pulse.intermediates['phase_factors'],
                    util.cexp(omega*pulse.t[:-1, None]))


def test_cache_intermediates_hilbert(pulse_and_frequencies):
    pulse, omega = pulse_and_frequencies
    unitary, intermediates = numeric.calculate_noise_operators_from_scratch(
        pulse.eigvals, pulse.eigvecs, pulse.propagators, omega, pulse.n_opers, pulse.n_coeffs,
        pulse.dt, pulse.t, cache_intermediates=True
    )

    pulse._intermediates.update(**intermediates)

    assert_allclose(pulse.intermediates['noise_operators_step'].sum(0), unitary)
    assert_allclose(pulse.intermediates['n_opers_transformed'],
                    numeric._transform_hamiltonian(pulse.eigvecs,
                                                   pulse.n_opers,
                                                   pulse.n_coeffs))
    assert_allclose(pulse.intermediates['phase_factors'],
                    util.cexp(omega*pulse.t[:-1, None]))


def test_cache_filter_function():
    omega = rng.random(32)
    pulse = testutil.rand_pulse_sequence(2, 3, n_nops=2)
    F_fidelity = numeric.calculate_filter_function(pulse.get_control_matrix(omega),
                                                   'fidelity')
    F_generalized = numeric.calculate_filter_function(pulse.get_control_matrix(omega),
                                                      'generalized')

    pulse.cache_filter_function(omega, filter_function=F_generalized, which='generalized')
    assert pulse.is_cached('filter function')
    assert pulse.is_cached('generalized filter function')

    assert_array_equal(pulse.get_filter_function(omega, which='generalized'), F_generalized)
    assert_array_equal(pulse.get_filter_function(omega, which='fidelity'), F_fidelity)


def test_frequency_dependent_methods():
    pulse = testutil.rand_pulse_sequence(2, 5, 2, 2)
    omega_list = [1, 2, 3]
    omega_array = np.array(omega_list)

    control_matrix = pulse.get_control_matrix(omega_list)
    assert_array_equal(control_matrix, pulse.get_control_matrix(omega_array))
    pulse.cleanup('all')
    pulse.cache_control_matrix(omega_list, control_matrix)
    assert_array_equal(pulse.frequency_data['control_matrix'],
                       pulse.get_control_matrix(omega_array))

    filter_function = pulse.get_filter_function(omega_list)
    assert_array_equal(filter_function, pulse.get_filter_function(omega_array))
    pulse.cleanup('all')
    pulse.cache_filter_function(omega_list, filter_function=filter_function)
    assert_array_equal(pulse.frequency_data['filter_function'],
                       pulse.get_filter_function(omega_array))

    total_phases = pulse.get_total_phases(omega_list)
    assert_array_equal(total_phases, pulse.get_total_phases(omega_array))
    pulse.cleanup('all')
    pulse.cache_total_phases(omega_list, total_phases)
    assert_array_equal(pulse.frequency_data['total_phases'],
                       pulse.get_total_phases(omega_array))


@pytest.fixture
def pulse_arrays():
    return dict(
        c_opers=rng.standard_normal((3, 4, 4)) + 1j * rng.standard_normal((3, 4, 4)),
        c_oper_identifiers=np.array(["c1", "c2", "c3"]),
        c_coeffs=rng.random((3, 100)),
        n_opers=rng.standard_normal((2, 4, 4)) + 1j * rng.standard_normal((2, 4, 4)),
        n_oper_identifiers=np.array(["n1", "n2"]),
        n_coeffs=rng.random((2, 100)),
        dt=np.linspace(0, 10, 100),
    )


def test_from_arrays_success(pulse_arrays):
    instance = ff.PulseSequence.from_arrays(**pulse_arrays)
    for name, array in pulse_arrays.items():
        assert_array_equal(getattr(instance, name), array, err_msg=name)


def test_from_arrays_invalid_dimensions(pulse_arrays):
    message = "Control and/or noise Hamiltonian not same, square dimension!"
    for name in ('c_opers', 'n_opers'):
        invalid_arrays = dict(pulse_arrays, **{name: pulse_arrays[name][:, :, :3]})
        with pytest.raises(ValueError, match=message):
            ff.PulseSequence.from_arrays(**invalid_arrays)


def test_from_arrays_mismatched_lengths(pulse_arrays):
    c_oper_identifiers = pulse_arrays['c_oper_identifiers'][:-1]
    invalid_arrays = dict(pulse_arrays, c_oper_identifiers=c_oper_identifiers)
    with pytest.raises(ValueError, match="Control Hamiltonian not same length!"):
        ff.PulseSequence.from_arrays(**invalid_arrays)

    n_oper_identifiers = pulse_arrays['n_oper_identifiers'][:-1]
    invalid_arrays = dict(pulse_arrays, n_oper_identifiers=n_oper_identifiers)
    with pytest.raises(ValueError, match="Noise Hamiltonian not same length!"):
        ff.PulseSequence.from_arrays(**invalid_arrays)


def test_from_arrays_mismatched_time_steps(pulse_arrays):
    dt = pulse_arrays['dt'][:-1]
    with pytest.raises(ValueError, match="Time steps not same length!"):
        ff.PulseSequence.from_arrays(**dict(pulse_arrays, dt=dt))


def test_from_arrays_invalid_basis_dimension(pulse_arrays):
    invalid_basis = ff.Basis.ggm(5)
    with pytest.raises(ValueError, match="Basis dimension not same as Hamiltonian dimension!"):
        ff.PulseSequence.from_arrays(**pulse_arrays, basis=invalid_basis)
