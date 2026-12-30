"""Check returned TT fits against the function on the grid itself."""

import itertools
import math

import pytest

from pychebyshev import ChebyshevTT


@pytest.mark.parametrize("n, seed", [(3, 21), (6, 78)])
def test_opposite_columns_do_not_hide_rank_two(n, seed):
    # Opposite y nodes give the same column. Other columns reveal rank two.
    tt = ChebyshevTT(lambda x, _: x[0] + x[1]**2, 2, [[-1, 1]] * 2, [n, n], max_rank=2)
    tt.build(seed=seed, verbose=False)
    assert tt.eval([0.2, 0.8]) == pytest.approx(0.84, abs=1e-12)


def test_small_improvement_that_meets_tolerance_is_kept():
    def f(x, _):
        a, b, c = x
        return a + b + c + 0.1*a*b*c + 0.03*b*b + 0.01*a*a*c*c

    tol = 0.00175
    tt = ChebyshevTT(f, 3, [[-1, 1]] * 3, [4] * 3, max_rank=2, max_sweeps=1, tolerance=tol)
    tt.build(seed=2, verbose=False)
    nodes = [math.cos((2*i + 1)*math.pi/8) for i in range(4)]
    points = list(itertools.product(nodes, repeat=3))
    error = math.fsum((tt.eval(list(x)) - f(x, None))**2 for x in points)
    norm = math.fsum(f(x, None)**2 for x in points)
    assert math.sqrt(error / norm) < tol
