"""Small independent reference cases for tensor-train kernels."""

import numpy as np
import pytest

from pychebyshev import ChebyshevTT
from pychebyshev.tensor_train import _maxvol


def test_row_swaps_recover_independent_directions():
    # Pivoted QR gives volume 240. The largest of the 20 minors is 308.
    a = np.array(
        [[6, -6, 4], [-3, 6, -5], [6, -1, 3], [5, 3, -3], [-2, -5, 5], [6, -6, -1]],
        dtype=float,
    )
    assert abs(np.linalg.det(a[_maxvol(a)])) == pytest.approx(308)


def test_mixed_partials_use_both_step_sizes():
    # For x²y + 3xy² the derivatives are 2x + 6y, 2 and 6.
    fit = ChebyshevTT(
        lambda p, _: p[0] * p[1] * (p[0] + 3 * p[1]),
        2,
        [[-2, 2], [-1, 1]],
        [4, 4],
    )
    fit.build(method="svd", verbose=False)
    dxdy, dxxy, dxyy = fit.eval_multi([0.25, -0.25], [[1, 1], [2, 1], [1, 2]])
    assert dxdy == pytest.approx(-1, abs=1e-6)
    # Nested third differences amplify roundoff by the inverse step product.
    assert dxxy == pytest.approx(2, abs=1e-3)
    assert dxyy == pytest.approx(6, abs=1e-3)
