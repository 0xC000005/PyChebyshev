"""Run the examples in the public docstrings."""

import doctest

import pytest

import pychebyshev
from pychebyshev import barycentric, slider, spline, tensor_train


@pytest.mark.parametrize("module", [pychebyshev, barycentric, slider, spline, tensor_train])
def test_docstring_examples(module):
    assert doctest.testmod(module).failed == 0
