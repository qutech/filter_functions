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
This module tests the numerical filter-function calculations.
"""
import copy
from random import sample

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import filter_functions as ff
from filter_functions import numeric, util
from tests import testutil
from tests.testutil import rng


def test_filter_function():
    """Test the filter function calculation and related methods"""
    for d, n_dt in zip(rng.integers(2, 10, (3,)),
                       rng.integers(10, 200, (3,))):
        total_pulse = testutil.rand_pulse_sequence(d, n_dt, 4, 6)
        c_opers, c_coeffs = total_pulse.c_opers, total_pulse.c_coeffs
        n_opers, n_coeffs = total_pulse.n_opers, total_pulse.n_coeffs
        dt = total_pulse.dt

        total_eigvals, total_eigvecs, _ = numeric.diagonalize(
            np.einsum('il,ijk->ljk', c_coeffs, c_opers), total_pulse.dt
        )
        omega = util.get_sample_frequencies(total_pulse, n_samples=100)
        # Try the progress bar
        control_matrix = total_pulse.get_control_matrix(
            omega, show_progressbar=True)

        # Check that some attributes are cached
        assert total_pulse.is_cached('total_phases')
        assert total_pulse.is_cached('total_propagator')
        assert total_pulse.is_cached('total_propagator_liouville')

        # Calculate everything 'on foot'
        pulses = [ff.PulseSequence(list(zip(c_opers, c_coeffs[:, i:i+1])),
                                   list(zip(n_opers, n_coeffs[:, i:i+1])),
                                   dt[i:i+1])
                  for i in range(n_dt)]

        phases = np.empty((n_dt, len(omega)), dtype=complex)
        propagator_liouville = np.empty((n_dt, d**2, d**2))
        control_matrix_g = np.empty((n_dt, 6, d**2, len(omega)),
                                    dtype=complex)
        for g, pulse in enumerate(pulses):
            phases[g] = np.exp(1j*total_pulse.t[g+1]*omega)
            propagator_liouville[g] = ff.superoperator.liouville_representation(
                total_pulse.propagators[g+1], total_pulse.basis
            )
            control_matrix_g[g] = pulse.get_control_matrix(omega)

        # Check that both methods of calculating the control are the same
        control_matrix_from_atomic = numeric.calculate_control_matrix_from_atomic(
            phases, control_matrix_g, propagator_liouville
        )
        control_matrix_from_scratch = numeric.calculate_control_matrix_from_scratch(
            eigvals=total_eigvals,
            eigvecs=total_eigvecs,
            propagators=total_pulse.propagators,
            omega=omega,
            basis=total_pulse.basis,
            n_opers=n_opers,
            n_coeffs=n_coeffs,
            dt=total_pulse.dt
        )
        assert_allclose(control_matrix, control_matrix_from_scratch)
        # first column (identity element) always zero but susceptible to
        # floating point error, increase atol
        assert_allclose(control_matrix_from_scratch,
                        control_matrix_from_atomic,
                        atol=1e-13)

        # Check if the filter functions for autocorrelated noise are real
        filter_function = total_pulse.get_filter_function(omega)
        assert np.isreal(
            filter_function[np.eye(len(n_opers), dtype=bool)]
            ).all()

        # Check switch between fidelity and generalized filter function
        F_generalized = total_pulse.get_filter_function(
            omega, which='generalized')

        F_fidelity = total_pulse.get_filter_function(
            omega, which='fidelity')

        # Check that F_fidelity is correctly reduced from F_generalized
        assert_allclose(F_fidelity,
                        F_generalized.trace(axis1=2, axis2=3))

        # Hit getters again to check caching functionality
        F_generalized = total_pulse.get_filter_function(
            omega, which='generalized')

        F_fidelity = total_pulse.get_filter_function(
            omega, which='fidelity')

        # Check that F_fidelity is correctly reduced from F_generalized
        assert_allclose(F_fidelity,
                        F_generalized.trace(axis1=2, axis2=3))

        # Different set of frequencies than cached
        F_generalized = total_pulse.get_filter_function(
            omega + 1, which='generalized')

        F_fidelity = total_pulse.get_filter_function(
            omega + 1, which='fidelity')

        # Check that F_fidelity is correctly reduced from F_generalized
        assert_allclose(F_fidelity,
                        F_generalized.trace(axis1=2, axis2=3))


def test_second_order_filter_function():
    for d, n_nops in zip(rng.integers(2, 7, 5), rng.integers(1, 5, 5)):
        pulse = testutil.rand_pulse_sequence(d, 3, 2, n_nops)
        omega = util.get_sample_frequencies(pulse, n_samples=42)

        # Make sure result is the same with or without intermediates
        pulse.cache_control_matrix(omega, cache_intermediates=True)
        F = pulse.get_filter_function(omega, order=1)
        F_1 = pulse.get_filter_function(omega, order=2)
        # Test caching
        F_2 = pulse.get_filter_function(omega, order=2)
        F_3 = numeric.calculate_second_order_filter_function_from_scratch(
            pulse.eigvals, pulse.eigvecs, pulse.propagators, omega, pulse.basis, pulse.n_opers,
            pulse.n_coeffs, pulse.dt, show_progressbar=False, intermediates=None
        )
        # Make sure first and second order are of same order of magnitude
        rel = np.linalg.norm(F) / np.linalg.norm(F_1)

        assert F_1 is F_2
        assert_array_equal(F_1, F_3)
        assert F_1.shape == (n_nops, n_nops, d**2, d**2, 42)
        assert rel <= 10
        assert rel >= 1/10


def test_pulse_correlation_filter_function():
    """
    Test calculation of pulse correlation filter function and control
    matrix.
    """
    X, Y, Z = util.paulis[1:]
    T = 1
    omega = np.linspace(-2e1, 2e1, 250)
    H_c, H_n, dt = dict(), dict(), dict()
    H_c['X'] = [[X, [np.pi/2/T]]]
    H_n['X'] = [[X, [1]],
                [Y, [1]],
                [Z, [1]]]
    dt['X'] = [T]
    H_c['Y'] = [[Y, [np.pi/4/T]]]
    H_n['Y'] = [[X, [1]],
                [Y, [1]],
                [Z, [1]]]
    dt['Y'] = [T]
    n_nops = 3

    # Check if an exception is raised if we want to calculate the PC-FF but
    # one pulse has different frequencies
    with pytest.raises(ValueError):
        pulses = dict()
        for i, key in enumerate(('X', 'Y')):
            pulses[key] = ff.PulseSequence(H_c[key], H_n[key], dt[key])
            pulses[key].cache_filter_function(omega + i)

        ff.concatenate([pulses['X'], pulses['Y']], calc_pulse_correlation_FF=True)

    # Get filter functions at same frequencies
    [pulse.cache_filter_function(omega) for pulse in pulses.values()]

    pulse_1 = pulses['X'] @ pulses['Y']
    pulse_2 = ff.concatenate([pulses['X'], pulses['Y']],
                             calc_pulse_correlation_FF=True,
                             which='fidelity')
    pulse_3 = ff.concatenate([pulses['X'], pulses['Y']],
                             calc_pulse_correlation_FF=True,
                             which='generalized')
    pulse_4 = copy.copy(pulse_3)
    pulse_4.cleanup('all')

    assert pulse_2.is_cached('control_matrix_pc')
    assert pulse_2.is_cached('filter_function_pc')
    assert pulse_3.is_cached('control_matrix_pc')
    assert pulse_3.is_cached('filter_function_pc_gen')

    # Check if the filter functions on the diagonals are real
    filter_function = pulse_2.get_pulse_correlation_filter_function()
    diag_1 = np.eye(2, dtype=bool)
    diag_2 = np.eye(3, dtype=bool)
    assert np.isreal(filter_function[diag_1][:, diag_2]).all()

    assert pulse_1 == pulse_2
    assert filter_function.shape == (2, 2, n_nops, n_nops, len(omega))
    assert_allclose(pulse_1.get_filter_function(omega),
                    pulse_2.get_pulse_correlation_filter_function().sum((0, 1)))
    assert_allclose(pulse_1.get_filter_function(omega),
                    pulse_2.frequency_data['filter_function'])

    # Test the behavior of the pulse correlation control matrix
    with pytest.raises(ValueError):
        # R wrong dimension
        numeric.calculate_pulse_correlation_filter_function(
            pulse_1.frequency_data['control_matrix']
        )

    with pytest.raises(util.CalculationError):
        # not calculated
        pulse_1.get_pulse_correlation_control_matrix()

    control_matrix_pc = pulse_2.get_pulse_correlation_control_matrix()
    assert_array_equal(
        filter_function,
        numeric.calculate_pulse_correlation_filter_function(
            control_matrix_pc, 'fidelity'
        )
    )

    control_matrix_pc = pulse_3.get_pulse_correlation_control_matrix()
    filter_function = pulse_3.get_pulse_correlation_filter_function(which='fidelity')
    assert_array_equal(
        filter_function,
        numeric.calculate_pulse_correlation_filter_function(
            control_matrix_pc, 'fidelity'
        )
    )

    filter_function = pulse_3.get_pulse_correlation_filter_function(which='generalized')
    assert_array_equal(
        filter_function,
        numeric.calculate_pulse_correlation_filter_function(
            control_matrix_pc, 'generalized'
        )
    )

    # Test caching
    pulse_4.cache_filter_function(omega, control_matrix=control_matrix_pc, which='fidelity')
    assert pulse_4.is_cached('pulse correlation control matrix')
    assert pulse_4.is_cached('pulse correlation filter function')
    assert pulse_4.is_cached('filter function')
    assert_allclose(pulse_3.get_pulse_correlation_control_matrix(),
                    pulse_4.get_pulse_correlation_control_matrix())
    assert_allclose(pulse_3.get_pulse_correlation_filter_function(),
                    pulse_4.get_pulse_correlation_filter_function())
    assert_allclose(pulse_3.get_filter_function(omega),
                    pulse_4.get_filter_function(omega))

    pulse_4.cleanup('all')
    pulse_4.cache_filter_function(omega, control_matrix=control_matrix_pc, which='generalized')
    assert pulse_4.is_cached('pulse correlation control matrix')
    assert pulse_4.is_cached('generalized pulse correlation filter function')
    assert pulse_4.is_cached('generalized filter function')
    assert pulse_4.is_cached('pulse correlation filter function')
    assert pulse_4.is_cached('filter function')
    assert_allclose(pulse_3.get_pulse_correlation_control_matrix(),
                    pulse_4.get_pulse_correlation_control_matrix())
    assert_allclose(pulse_3.get_pulse_correlation_filter_function('fidelity'),
                    pulse_4.get_pulse_correlation_filter_function('fidelity'))
    assert_allclose(pulse_3.get_pulse_correlation_filter_function('generalized'),
                    pulse_4.get_pulse_correlation_filter_function('generalized'))
    assert_allclose(pulse_3.get_filter_function(omega, which='fidelity'),
                    pulse_4.get_filter_function(omega, which='fidelity'))
    assert_allclose(pulse_3.get_filter_function(omega, which='generalized'),
                    pulse_4.get_filter_function(omega, which='generalized'))

    # If for some reason filter_function_pc_xy is removed, check if
    # recovered from control_matrix_pc
    pulse_2._frequency_data.pop('filter_function_pc')

    control_matrix_pc = pulse_3.get_pulse_correlation_control_matrix()
    filter_function = pulse_3.get_pulse_correlation_filter_function(which='fidelity')
    assert_array_equal(
        filter_function,
        numeric.calculate_pulse_correlation_filter_function(
            control_matrix_pc, 'fidelity'
        )
    )

    filter_function = pulse_3.get_pulse_correlation_filter_function(which='generalized')
    assert_array_equal(
        filter_function,
        numeric.calculate_pulse_correlation_filter_function(
            control_matrix_pc, 'generalized'
        )
    )

    spectrum = omega**0*1e-2
    with pytest.raises(util.CalculationError):
        _ = ff.infidelity(pulse_1, spectrum, omega, which='correlations')

    with pytest.raises(ValueError):
        _ = ff.infidelity(pulse_1, spectrum, omega, which='foobar')

    for _ in range(10):
        n_nops = rng.integers(1, 4)
        identifiers = sample(['B_0', 'B_1', 'B_2'], n_nops)

        infid_X = ff.infidelity(pulses['X'], spectrum, omega,
                                which='total',
                                n_oper_identifiers=identifiers)
        infid_Y = ff.infidelity(pulses['Y'], spectrum, omega,
                                which='total',
                                n_oper_identifiers=identifiers)
        infid_1 = ff.infidelity(pulse_1, spectrum, omega, which='total',
                                n_oper_identifiers=identifiers)
        infid_2 = ff.infidelity(pulse_2, spectrum, omega,
                                which='correlations',
                                n_oper_identifiers=identifiers)

        assert infid_1.sum() == pytest.approx(infid_2.sum(), abs=5e-8)
        assert_allclose(infid_X, infid_2[0, 0])
        assert_allclose(infid_Y, infid_2[1, 1])

    # Test function for correlated noise spectra
    spectrum = np.array([[1e-4/omega**2, 1e-4*np.exp(-omega**2)],
                         [1e-4*np.exp(-omega**2), 1e-4/omega**2]])
    infid_1 = ff.infidelity(pulse_1, spectrum, omega, which='total',
                            n_oper_identifiers=['B_0', 'B_2'])
    infid_2 = ff.infidelity(pulse_2, spectrum, omega, which='correlations',
                            n_oper_identifiers=['B_0', 'B_2'])

    assert infid_1.sum() == pytest.approx(infid_2.sum(), abs=5e-8)
    assert_allclose(infid_1, infid_2.sum(axis=(0, 1)))


def test_calculate_decay_amplitudes():
    """Test raises of numeric.calculate_decay_amplitudes"""
    pulse = testutil.rand_pulse_sequence(2, 1, 1, 1)

    omega = rng.standard_normal(43)
    # single spectrum
    spectrum = rng.standard_normal(78)
    for i in range(4):
        with pytest.raises(ValueError):
            numeric.calculate_decay_amplitudes(pulse, np.tile(spectrum, [1]*i), omega)


def test_cumulant_function():
    pulse = testutil.rand_pulse_sequence(2, 1, 1, 1)
    omega = rng.standard_normal(43)
    spectrum = rng.standard_normal(43)
    Gamma = numeric.calculate_decay_amplitudes(pulse, spectrum, omega)
    Delta = numeric.calculate_frequency_shifts(pulse, spectrum, omega)
    K_1 = numeric.calculate_cumulant_function(pulse, spectrum, omega)
    K_2 = numeric.calculate_cumulant_function(pulse, decay_amplitudes=Gamma)
    K_3 = numeric.calculate_cumulant_function(pulse, spectrum, omega, second_order=True)
    K_4 = numeric.calculate_cumulant_function(pulse, decay_amplitudes=Gamma,
                                              frequency_shifts=Delta, second_order=True)
    assert_allclose(K_1, K_2)
    assert_allclose(K_3, K_4)

    with pytest.raises(ValueError):
        # Neither spectrum + frequencies nor decay amplitudes supplied
        numeric.calculate_cumulant_function(pulse, None, None, decay_amplitudes=None)

    with pytest.raises(ValueError):
        # Neither spectrum + frequencies nor frequency shifts supplied
        numeric.calculate_cumulant_function(pulse, None, None, frequency_shifts=None,
                                            second_order=True)

    with pytest.raises(ValueError):
        # Trying to get correlation cumulant function for second order
        numeric.calculate_cumulant_function(pulse, spectrum, omega, second_order=True,
                                            which='correlations')

    with pytest.raises(ValueError):
        # Using precomputed frequency shifts or decay amplitudes but different shapes
        numeric.calculate_cumulant_function(pulse, spectrum, omega, second_order=True,
                                            decay_amplitudes=Gamma[1:])

    with pytest.warns(UserWarning):
        # Memory parsimonious only works for decay amplitudes
        numeric.calculate_cumulant_function(pulse, spectrum, omega, second_order=True,
                                            memory_parsimonious=True)

    for d in [2, *rng.integers(2, 7, 5)]:
        pulse = testutil.rand_pulse_sequence(d, 3, 2, 2)
        omega = util.get_sample_frequencies(pulse, n_samples=42)
        spectrum = 4e-3/abs(omega)

        pulse.cache_control_matrix(omega, cache_intermediates=True)
        cumulant_function_first_order = numeric.calculate_cumulant_function(
            pulse, spectrum, omega, second_order=False
        )
        cumulant_function_second_order = numeric.calculate_cumulant_function(
            pulse, spectrum, omega, second_order=True
        )
        second_order_contribution = (cumulant_function_second_order
                                     - cumulant_function_first_order)

        # Second order terms should be anti-hermitian
        assert_allclose(second_order_contribution,
                        - second_order_contribution.transpose(0, 2, 1),
                        atol=1e-16)
        assert cumulant_function_first_order.shape == cumulant_function_second_order.shape


def test_error_transfer_matrix():
    """Test raises of numeric.error_transfer_matrix."""
    pulse = testutil.rand_pulse_sequence(2, 1, 1, 1)
    omega = testutil.rng.standard_normal(43)
    spectrum = np.ones_like(omega)
    with pytest.raises(ValueError):
        ff.error_transfer_matrix(pulse, spectrum)

    with pytest.raises(TypeError):
        ff.error_transfer_matrix(cumulant_function=[1, 2, 3])

    with pytest.raises((ValueError, np.linalg.LinAlgError)):
        ff.error_transfer_matrix(cumulant_function=testutil.rng.standard_normal((2, 3, 4)))


def test_infidelity_convergence():
    omega = {
        'omega_IR': 0,
        'omega_UV': 2,
        'spacing': 'linear',
        'n_min': 10,
        'n_max': 50,
        'n_points': 4
    }

    def spectrum(omega):
        return omega**0

    simple_pulse = testutil.rand_pulse_sequence(2, 1, 1, 1)
    complicated_pulse = testutil.rand_pulse_sequence(2, 100, 3, 3)

    with pytest.raises(TypeError):
        n, infids = ff.infidelity(simple_pulse, spectrum, [],
                                  test_convergence=True)

    with pytest.raises(TypeError):
        n, infids = ff.infidelity(simple_pulse, [1, 2, 3],
                                  dict(spacing='foobar'),
                                  test_convergence=True)

    with pytest.raises(ValueError):
        n, infids = ff.infidelity(simple_pulse, spectrum,
                                  dict(spacing='foobar'),
                                  test_convergence=True)

    # Test with default args
    n, infids = ff.infidelity(simple_pulse, spectrum, {},
                              test_convergence=True)

    # Test with non-default args
    identifiers = rng.choice(complicated_pulse.n_oper_identifiers,
                             rng.integers(1, 4))

    n, infids = ff.infidelity(complicated_pulse, spectrum, omega,
                              test_convergence=True,
                              n_oper_identifiers=identifiers)
