# -*- coding: utf-8 -*-
# =============================================================================
#     filter_functions
#     Copyright (C) 2019 Quantum Technology Group, RWTH Aachen University
#
#     This program is free software: you can redistribute it and/or modify
#     it under the terms of the GNU General Public License as published by
#     the Free Software Foundation, either version 3 of the License, or
#     any later version.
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
"""Fixtures shared by multiple test modules."""
import pytest

from . import testutil


@pytest.fixture
def simple_pulse():
    return testutil.rand_pulse_sequence(2, 1, 1, 1, btype='Pauli')


@pytest.fixture
def complicated_pulse():
    return testutil.rand_pulse_sequence(2, 100, 3, 3)


@pytest.fixture
def two_qubit_pulse():
    return testutil.rand_pulse_sequence(4, 1, 1, 6, btype='Pauli')


@pytest.fixture
def close_figures():
    from matplotlib import pyplot as plt

    yield
    plt.close('all')
