"""Smoke-test an installed wheel in an isolated Python environment."""
from importlib.metadata import version

from pychebyshev import ChebyshevApproximation

if __name__ == "__main__":
    model = ChebyshevApproximation(lambda x, _: x[0], 1, [[-1, 1]], [3])
    model.build(verbose=False)
    if not abs(model.eval([0.25], derivative_order=[0]) - 0.25) < 1e-12:
        raise SystemExit("Installed wheel failed the linear interpolation check")
    print("Verified pychebyshev", version("pychebyshev"))
