"""Typed containers for grids, and the type aliases used in public signatures."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np


@dataclass(frozen=True)
class Domain:
    """Typed container for an interpolant's per-dimension bounds.

    Equivalent to a raw ``[[lo, hi], ...]``. Constructors of
    all four PyChebyshev classes accept either form.
    """

    bounds: Sequence[Sequence[float]]


@dataclass(frozen=True)
class Ns:
    """Typed container for an interpolant's per-dimension node counts.

    Equivalent to a raw ``list[int]``. Accepted by
    ``ChebyshevApproximation``, ``ChebyshevSpline``,
    ``ChebyshevSlider``, and ``ChebyshevTT``.
    """

    counts: Sequence[int]


@dataclass(frozen=True)
class SpecialPoints:
    """Typed container for per-dimension kink/knot locations.

    Equivalent to a raw ``list[list[float]]``. Accepted by
    ``ChebyshevApproximation``. ``ChebyshevSpline`` takes a plain ``knots`` list.
    """

    knots_per_dim: Sequence[Sequence[float]]


DomainLike: TypeAlias = Domain | Sequence[Sequence[float]]
NodesLike: TypeAlias = Ns | Sequence[int]
#: Also accepts None for an automatic count, and one list per dimension with a count per piece.
AutoNodesLike: TypeAlias = Ns | Sequence[int | None] | Sequence[Sequence[int | None]]
KnotsLike: TypeAlias = Sequence[Sequence[float]]
PointLike: TypeAlias = Sequence[float] | np.ndarray
