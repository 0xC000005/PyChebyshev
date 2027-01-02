"""Chebyshev interpolation in Tensor Train (TT) format.

Implements TT-Cross approximation for building Chebyshev interpolants
of high-dimensional functions from O(d * n * r^2) function evaluations
instead of O(n^d).

References
----------
- Oseledets & Tyrtyshnikov (2010), "TT-cross approximation for
  multidimensional arrays", Linear Algebra and its Applications
- Oseledets (2011), "Tensor-Train Decomposition", SIAM J. Sci. Comput.
- Ruiz & Zeron (2022), "Machine Learning for Risk Calculations",
  Wiley Finance, Chapter 6: Tensor Train Format
- Goreinov & Tyrtyshnikov (2001), "The maximal-volume concept in
  approximation by low-rank matrices"
"""

from __future__ import annotations

import math
import os
import pickle
import time
import warnings
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from numpy.polynomial.chebyshev import chebder
from numpy.typing import ArrayLike
from scipy.fft import dct, idct

from pychebyshev._algebra import _same_domain
from pychebyshev._parallel import _evaluate_points
from pychebyshev._progress import _maybe_progress
from pychebyshev._types import DomainLike, NodesLike
from pychebyshev.barycentric import (
    _grid_points,
    _Interpolant,
    _own_grid,
    _own_values,
    _tail_start,
    _validate_points,
)

# ======================================================================
# Module-level helpers
# ======================================================================

@lru_cache
def _derivative_coefficients(n, order):
    """Matrix whose column j holds the Chebyshev coefficients of a derivative of T_j, j < n."""
    return chebder(np.eye(n), order)


def _maxvol(A: np.ndarray, tol: float = 1.05, max_iters: int = 100) -> np.ndarray:
    """Find rows of a tall matrix with approximately maximal volume.

    Given a matrix A of shape (m, r) with m >= r, finds r row indices
    such that the submatrix A[idx] has approximately maximal |det|.
    This is a key subroutine in TT-Cross: it selects which cross points
    to use for the next dimension, picking the most informative samples.

    The algorithm has two phases:

    1. **Initialization via column-pivoted QR on A^T.**
       ``Q, R, piv = qr(A.T, pivoting=True)`` selects the r most
       linearly independent rows of A (= columns of A^T) as the
       starting index set.

    2. **Iterative row-swapping refinement.**
       Computes the coefficient matrix B = A @ inv(A[idx]) of shape
       (m, r). Each entry B[i,j] measures how much |det(A[idx])| would
       change if row j in the index set were replaced with row i.
       While max|B[i,j]| > tol (default 1.05):
         - Swap row j for row i in the index set.
         - Apply a rank-1 update to B (O(m*r), avoids re-inverting).
       Each swap strictly increases |det(A[idx])|, so the algorithm
       converges in O(r^2) iterations in practice.

    Parameters
    ----------
    A : ndarray of shape (m, r)
        Tall matrix with m >= r.
    tol : float, optional
        Stop when max |B[i,j]| <= tol. Default is 1.05.
    max_iters : int, optional
        Maximum number of row-swap iterations. Default is 100.

    Returns
    -------
    ndarray of shape (r,)
        Row indices forming the maximum-volume submatrix.

    References
    ----------
    Goreinov, Tyrtyshnikov & Zamarashkin (1997), "A theory of
    pseudoskeleton approximations", Linear Algebra Appl.
    """
    from scipy.linalg import qr as scipy_qr

    m, r = A.shape
    if m <= r:
        return np.arange(m, dtype=np.intp)

    # Phase 1: Initialize via column-pivoted QR on A^T.
    # A^T has shape (r, m). Each step picks the row of A with the
    # largest part not yet explained by the rows already picked.
    _, _, piv = scipy_qr(A.T, pivoting=True)
    idx = piv[:r].copy().astype(np.intp)

    # Phase 2: Iterative refinement.
    # B = A @ inv(A[idx]) is the coefficient matrix, shape (m, r).
    # B[i,j] represents how well row i can be expressed as a linear
    # combination of the selected rows. If |B[i,j]| > 1, swapping
    # row j for row i increases |det(A[idx])|.
    try:
        B = np.linalg.solve(A[idx].T, A.T).T
    except np.linalg.LinAlgError:
        return idx

    for _ in range(max_iters):
        # Find the entry with largest magnitude — the most beneficial swap.
        i, j = np.unravel_index(np.argmax(np.abs(B)), B.shape)
        if np.abs(B[i, j]) <= tol:
            break
        # Swap: replace idx[j] with row i.
        idx[j] = i
        # Rank-1 update of B: avoids recomputing A @ inv(A[idx]) from scratch.
        # After swapping, the new B differs by a rank-1 correction.
        bij = B[i, j]
        col_j = B[:, j].copy()
        row_i = B[i, :].copy()
        B -= np.outer(col_j, row_i) / bij
        B[:, j] = col_j / bij

    return idx


def _residual(diagnostics):
    return max(diagnostics.selection_error, diagnostics.verification_error or 0.0)


def _sift(tt, passes):
    """Find a dimension order with smaller ranks by sifting (Rudell, 1993).

    Each pass moves every dimension through all positions and keeps the best.
    """
    from pychebyshev._algebra import _tt_swap_adjacent

    # Counting ranks below the model's own error would count noise.
    precision = max(tt.tolerance, 3 * _residual(tt.cross_diagnostics))
    last = tt.num_dimensions - 1

    def swap(state, left):
        """Swap positions ``left`` and ``left + 1``, leaving ``state`` as it was."""
        cores, order, center = list(state[0]), list(state[1]), state[2]
        # Every core outside the pair must be orthogonal. The swap keeps it so.
        for k in range(center, left):
            cores[k], cores[k + 1] = _orth_left_core(cores[k], cores[k + 1])
        for k in range(center, left + 1, -1):
            cores[k - 1], cores[k] = _orth_right_core(cores[k - 1], cores[k])
        cores[left:left + 2], _ = _tt_swap_adjacent(
            cores[left:left + 2], 0, 4 * tt.max_rank, precision
        )
        order[left], order[left + 1] = order[left + 1], order[left]
        return cores, order, left

    def size(state):
        return sum(core.shape[2] for core in state[0])

    cores = list(tt._coeff_cores)
    for k in range(last, 0, -1):
        cores[k - 1], cores[k] = _orth_right_core(cores[k - 1], cores[k])
    best = (cores, tt.dim_order, 0)
    for left in range(last):  # Swap there and back, to drop ranks below the precision.
        best = swap(swap(best, left), left)
    for _ in range(passes):
        start = size(best)
        for dim in range(tt.num_dimensions):
            origin = best
            position = origin[1].index(dim)
            for lefts in (range(position - 1, -1, -1), range(position, last)):
                moved = origin
                for left in lefts:
                    moved = swap(moved, left)
                    if size(moved) < size(best):
                        best = moved
        if size(best) == start:
            break
    return best[1]


class CrossDiagnostics(NamedTuple):
    """Residuals of the returned value cores before the coefficient transform."""

    stop_reason: str
    selection_error: float
    selection_count: int
    verification_error: float | None
    verification_count: int


def _tt_cross(
    func: Callable,
    grids: list[np.ndarray],
    max_rank: int,
    tol: float,
    max_sweeps: int,
    verbose: bool | int,
    seed: int | None = None,
    check_nodes: Sequence[tuple] = (),
) -> tuple[list[np.ndarray], int, CrossDiagnostics]:
    """Build TT cores from a callable via alternating TT-Cross.

    Uses one-site cross approximation with maxvol pivot selection
    (Oseledets & Tyrtyshnikov 2010). The algorithm alternates
    left-to-right and right-to-left sweeps, building TT cores via cross
    interpolation and refining the index sets via maxvol.

    Optimizations over a naive implementation
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    **Eval caching**:
        Function evaluations are cached in a dictionary keyed by the grid
        index tuple ``(i_0, i_1, ..., i_{d-1})``. Many grid points are
        visited multiple times across sweeps and between L→R / R→L passes.
        Each distinct grid point is evaluated only once per build.

    **Per-mode rank caps** (prevents over-ranking):
        At bond k, the theoretical maximum TT rank is
        ``min(prod(n[:k]), prod(n[k:]))``. For example, with 5 dims of 11
        nodes, the first bond can have rank at most min(11, 14641) = 11.
        Requesting ``max_rank=15`` won't exceed this — the algorithm caps
        automatically.

    **SVD-based adaptive rank** (smaller cores where possible):
        Instead of always using ``max_rank`` columns from a QR factorization,
        the cross matrix is decomposed via SVD. Only singular values above
        ``min(1e-12, tolerance) * sigma_max`` are kept, so dimensions where the function
        has low effective rank naturally get smaller cores. The interest rate
        dimension in Black-Scholes, for example, often needs lower rank
        than the spot price dimension.

    **Half-sweep convergence** (skip unnecessary R→L):
        Error is checked after the L→R half-sweep. If the
        error on the test points is within ``tolerance``, the R→L sweep is
        skipped entirely. For separable functions, this means convergence
        in a single L→R pass.

    **Best-cores tracking** (robust to oscillation):
        TT-Cross error can oscillate between L→R and R→L sweeps. The
        algorithm keeps a copy of the best cores (lowest test error) seen
        across all convergence checks, and returns those when stopping.
        A fit that meets the tolerance must also meet it on separate points,
        and on every value sampled so far. If it does not, the points that show
        the error join the test set and the sweeps go on.
        Stops after 3 checks without ≥10% improvement if the best error is below 0.001.

    Parameters
    ----------
    func : callable
        Takes an (m, d) array of points and returns m values.
    grids : list of 1D ndarray
        Chebyshev nodes per dimension, in the original domain.
    max_rank : int
        Maximum TT rank.
    tol : float
        Convergence tolerance on sampled grid points.
    max_sweeps : int
        Maximum number of full (L→R + R→L) sweeps.
    verbose : bool
        Print convergence info.
    seed : int or None
        Random seed for reproducibility of index initialization and
        convergence test points.
    check_nodes : sequence of tuple of int
        Grid indices that always belong to the convergence test points.

    Returns
    -------
    cores : list of ndarray
        TT cores, each of shape (r_{k-1}, n_k, r_k). These are
        **value** cores (function values at Chebyshev nodes); the
        caller (``build()``) converts them to coefficient cores via
        DCT-II.
    total_evals : int
        Number of **unique** function evaluations performed (cache size).
    diagnostics : CrossDiagnostics
        Check counts, residuals and reason for stopping.
    """
    if max_sweeps < 1 or not math.isfinite(tol) or tol <= 0:
        raise ValueError("TT-Cross requires positive max_sweeps and finite positive tolerance")
    rng = np.random.default_rng(seed)
    d = len(grids)
    n = [len(g) for g in grids]

    # --- Eval cache ---
    # Function evaluations are cached by grid index tuple. When the same
    # grid point is requested again (e.g., during the R→L sweep, or in
    # a subsequent sweep), the cached value is returned immediately.
    _cache: dict[tuple, float] = {}

    def _values(indices):
        """Evaluate func at each row of grid indices, in one call for those not in the cache."""
        keys = list(map(tuple, np.asarray(indices).tolist()))
        new = list(dict.fromkeys(key for key in keys if key not in _cache))
        if new:
            points = np.column_stack([g[list(i)] for g, i in zip(grids, zip(*new), strict=True)])
            _cache.update(zip(new, func(points).tolist(), strict=True))
        return np.array([_cache[key] for key in keys])

    def _cross(left, nk, right):
        """Function values for every left index, node and right index."""
        a, i, b = np.indices((len(left), nk, len(right))).reshape(3, -1)
        values = _values(np.column_stack((left[a], i, right[b])))
        return values.reshape(len(left), nk, len(right))

    def _eval_tt(cores, points):
        """Evaluate TT at many grid index tuples, grouping them by node."""
        v = np.ones((len(points), 1))
        for core, index in zip(cores, np.array(points).T, strict=True):
            new = np.empty((len(points), core.shape[2]))
            for i in range(core.shape[1]):
                new[index == i] = v[index == i] @ core[:, i]
            v = new
        return v[:, 0]

    # A fixed cutoff can erase modes above a tighter residual target.
    rank_cutoff = min(1e-12, tol)

    # --- Per-mode rank caps ---
    # At bond k (between dims k-1 and k), the theoretical maximum TT rank
    # equals the rank of the k-th unfolding matrix, which is bounded by
    # min(prod(n[:k]), prod(n[k:])). For 5D with n=11, the boundary bonds
    # can have rank at most 11. Interior bonds can have higher ranks.
    rank_caps = [1] * (d + 1)
    # Cap each prefix and suffix as we go. No unfolding is materialized.
    for k in range(1, d):
        rank_caps[k] = min(max_rank, rank_caps[k - 1] * n[k - 1])
    right_size = 1
    for k in range(d - 1, 0, -1):
        right_size = min(max_rank, right_size * n[k])
        rank_caps[k] = min(rank_caps[k], right_size)

    # --- Initialize ranks and index sets ---
    # r[k] = current rank at bond k. Starts conservative, updated each sweep.
    r = [1] * (d + 1)
    for k in range(1, d):
        r[k] = min(rank_caps[k], n[k - 1], n[k])

    # J_right[k] holds right multi-indices for dimension k. Shape (r_{k+1}, d-k-1).
    # Each row is a tuple of grid indices for dimensions k+1, ..., d-1.
    # These define which "columns" of the tensor unfolding the cross
    # approximation uses.
    J_right: list[np.ndarray | None] = [None] * d
    for k in range(d - 1):
        rk = r[k + 1]
        n_right = d - k - 1
        # rk <= n[k+1]. Distinct leading coordinates prevent repeated
        # columns from permanently reducing the rank on the first sweep.
        J_right[k] = np.column_stack([
            rng.choice(n[k + 1], size=rk, replace=False),
            *(rng.integers(0, n[k + 1 + j], size=rk) for j in range(1, n_right)),
        ])
    J_right[d - 1] = np.zeros((1, 0), dtype=np.intp)

    # J_left[k] holds left multi-indices for dimension k. Shape (r_k, k).
    # Each row is a tuple of grid indices for dimensions 0, ..., k-1.
    # These define which "rows" of the tensor unfolding the cross
    # approximation uses.
    J_left: list[np.ndarray | None] = [None] * d
    J_left[0] = np.zeros((1, 0), dtype=np.intp)

    # A fixed comparison set makes scores comparable across sweeps. Reserve
    # a disjoint sample for the winner only. Tiny grids can be checked exactly.
    seen: dict[tuple, None] = dict.fromkeys(check_nodes)

    def _draw_points():
        """Draw up to 32 grid points that have not been drawn before."""
        start = len(seen)
        while len(seen) < min(start + 32, math.prod(n)):
            seen[tuple(rng.integers(n))] = None
        return list(seen)[start:]

    if math.prod(n) <= 64:
        selection = list(np.ndindex(*n))
        verification = []
    else:
        selection, verification = [*seen, *_draw_points()], _draw_points()

    def _check_error(candidate, points):
        exact = _values(points)
        residual = _eval_tt(candidate, points) - exact
        error = math.hypot(*residual) / (math.hypot(*exact) or 1.0)
        return error, points[int(np.argmax(np.abs(residual)))]

    best_error = math.inf
    best_cores = None
    stale_checks = 0
    reason = "sweep_limit"

    def consider(candidate, error, last=False):
        nonlocal best_error, best_cores, stale_checks, reason, verification
        # The 10% threshold controls patience only. Keep every improvement.
        stale_checks = 0 if error < 0.9 * best_error else stale_checks + 1
        if best_cores is None or error < best_error:
            best_error = error
            best_cores = [c.copy() for c in candidate]
        if best_error < tol:
            if last or not verification or _check_error(best_cores, verification)[0] < tol:
                # The fit can still miss a value that an earlier sweep sampled.
                error, worst = _check_error(best_cores, list(_cache))
                if error < tol:
                    reason = "tolerance"
                    return True
                best_error = error
                if last:
                    reason = "verification_failed"
                    return True
                selection.append(worst)
            else:
                # The comparison points missed an error. Add the ones that show it and go on.
                selection.extend(verification)
                verification = _draw_points()
                best_error, _ = _check_error(best_cores, selection)
            stale_checks = 0
        elif stale_checks >= 3 and best_error < 1e-3:
            reason = "stagnation"
        return reason != "sweep_limit"

    # --- Sweep loop ---
    cores = [None] * d

    for sweep in _maybe_progress(range(max_sweeps), desc="TT-Cross sweeps", verbose=verbose):
        # ============================================================
        # Left-to-right half-sweep (k = 0, ..., d-2)
        #
        # For each dimension k, we:
        #   1. Build a cross matrix C from function evaluations
        #   2. Determine the effective rank via SVD
        #   3. Select pivot rows via maxvol
        #   4. Form the TT core via cross interpolation
        #   5. Update the left index set for the next dimension
        # ============================================================
        for k in range(d - 1):
            left = J_left[k]      # (r_left, k) — left multi-indices
            right = J_right[k]    # (r_right, d-k-1) — right multi-indices
            rl = left.shape[0]    # left rank
            rr = right.shape[0]   # right rank
            nk = n[k]             # nodes in this dimension
            cap = rank_caps[k + 1]  # theoretical rank bound at bond k+1

            # Step 1: Build cross matrix C of shape (rl * nk, rr).
            # Each row corresponds to a (left multi-index, node j_k) pair.
            # Each column corresponds to a right multi-index.
            # Entry C[a*nk + i, b] = f(left[a], j_k=i, right[b]).
            C = _cross(left, nk, right).reshape(rl * nk, rr)

            # Step 2: SVD-based adaptive rank selection.
            # Decompose C = U @ diag(S) @ Vt. Keep singular values above
            # min(1e-12, tol) * sigma_max.
            # The effective rank is further capped by per-mode bounds.
            U, S, _ = np.linalg.svd(C, full_matrices=False)
            if S[0] > 0:
                effective = int(np.sum(S > rank_cutoff * S[0]))
            else:
                effective = 1
            rank = max(1, min(cap, effective, U.shape[1]))
            U = U[:, :rank]

            # Step 3: Maxvol pivot selection.
            # Find the `rank` rows of U whose submatrix has approximately
            # maximal |det|. These pivots identify the most "informative"
            # (left, node) index pairs for cross interpolation.
            if U.shape[0] > U.shape[1]:
                pivots = _maxvol(U)
            else:
                pivots = np.arange(U.shape[0], dtype=np.intp)
            pivots = pivots[:rank]

            # Step 4: Form TT core via cross interpolation.
            # C_hat = U @ inv(U[pivots]) satisfies C_hat[pivots] = I,
            # meaning exact interpolation at the selected cross points.
            # Reshape to 3D core (r_left, n_k, rank).
            try:
                C_hat = U @ np.linalg.inv(U[pivots])
            except np.linalg.LinAlgError:
                C_hat = U  # fallback if pivot submatrix is singular
            cores[k] = C_hat.reshape(rl, nk, rank)

            # Step 5: Update left index set for dimension k+1.
            # Each pivot row p encodes a (left_index a, node_index i_k) pair.
            # The new left multi-index is left[a] extended with i_k.
            new_left = np.empty((rank, k + 1), dtype=np.intp)
            for p_idx, prow in enumerate(pivots):
                a, ik = divmod(int(prow), nk)
                a = min(a, rl - 1)
                if k == 0:
                    new_left[p_idx] = [ik]
                else:
                    new_left[p_idx] = list(J_left[k][a]) + [ik]
            J_left[k + 1] = new_left
            r[k + 1] = rank

        # ============================================================
        # Last core (from L→R): direct evaluation
        # ============================================================
        cores[d - 1] = _cross(J_left[d - 1], n[d - 1], J_right[d - 1])

        # ============================================================
        # Half-sweep convergence check (after L→R, before R→L)
        # ============================================================
        rel_error_lr, _ = _check_error(cores, selection)

        if verbose:
            ranks_str = str([1] + [c.shape[2] for c in cores])
            print(f"    Sweep {sweep + 1} L->R: rel error = {rel_error_lr:.2e}, "
                  f"unique evals = {len(_cache):,}, ranks = {ranks_str}")

        if consider(cores, rel_error_lr):
            break

        # ============================================================
        # Right-to-left half-sweep (k = d-1, ..., 1)
        #
        # Analogous to L→R but processes dimensions in reverse.
        # The cross matrix is transposed (rows = right indices,
        # cols = left indices), and maxvol pivots update the
        # *right* index sets (used by the next L→R sweep).
        # ============================================================
        for k in range(d - 1, 0, -1):
            left = J_left[k]      # (r_left, k) — left multi-indices
            right = J_right[k]    # (r_right, d-k-1) — right multi-indices
            rl = left.shape[0]
            rr = right.shape[0]
            nk = n[k]
            cap = rank_caps[k]

            # Build cross matrix C of shape (rl, nk * rr).
            # Rows = left multi-indices, columns = (node j_k, right multi-index).
            C = _cross(left, nk, right).reshape(rl, nk * rr)

            # Transpose to get shape (nk * rr, rl), then SVD.
            # Working with C^T lets us apply maxvol to the (node, right)
            # index space, selecting which right multi-indices to keep.
            Ct = C.T
            U, S, _ = np.linalg.svd(Ct, full_matrices=False)
            if S[0] > 0:
                effective = int(np.sum(S > rank_cutoff * S[0]))
            else:
                effective = 1
            rank = max(1, min(cap, effective, U.shape[1]))
            U = U[:, :rank]

            # Maxvol on the transposed space.
            if U.shape[0] > U.shape[1]:
                pivots = _maxvol(U)
            else:
                pivots = np.arange(U.shape[0], dtype=np.intp)
            pivots = pivots[:rank]

            # Cross interpolation on the transposed matrix.
            # C_hat^T = U @ inv(U[pivots]), then transpose back.
            try:
                C_hat_t = U @ np.linalg.inv(U[pivots])
            except np.linalg.LinAlgError:
                C_hat_t = U
            cores[k] = C_hat_t.T.reshape(rank, nk, rr)

            # Update right index set for dimension k-1.
            # Each pivot row p encodes a (node_index i_k, right_index b) pair.
            # The new right multi-index is [i_k] + right[b].
            n_right_new = d - k
            new_right = np.empty((rank, n_right_new), dtype=np.intp)
            for p_idx, prow in enumerate(pivots):
                ik, b = divmod(int(prow), max(rr, 1))
                ik = min(ik, nk - 1)
                b = min(b, max(rr, 1) - 1)
                if right.shape[1] == 0:
                    new_right[p_idx] = [ik]
                else:
                    new_right[p_idx] = [ik] + list(right[b])
            J_right[k - 1] = new_right
            r[k] = rank

        # ============================================================
        # First core (from R→L): direct evaluation
        # ============================================================
        cores[0] = _cross(J_left[0], n[0], J_right[0])

        # ============================================================
        # Full convergence check after R→L
        # ============================================================
        rel_error, _ = _check_error(cores, selection)

        if verbose:
            print(f"    Sweep {sweep + 1} R->L: rel error = {rel_error:.2e}, "
                  f"unique evals = {len(_cache):,}")

        if consider(cores, rel_error, last=sweep + 1 == max_sweeps):
            break

        # A deficient cross can only shrink on subsequent SVDs. Give the
        # next sweep one extra column from the largest observed residual.
        if sweep + 1 < max_sweeps:
            _, worst = _check_error(cores, selection)
            for k in range(d - 1):
                right = J_right[k]
                suffix = worst[k + 1:]
                if len(right) < rank_caps[k + 1] and not np.any(np.all(right == suffix, axis=1)):
                    J_right[k] = np.vstack((right, suffix))
    verification_error = None
    if verification:
        verification_error, _ = _check_error(best_cores, verification)
        if reason == "tolerance" and not verification_error < tol:
            reason = "verification_failed"
    diagnostics = CrossDiagnostics(
        reason, best_error, len(selection), verification_error, len(verification)
    )
    if verbose:
        print(f"    TT-Cross: {diagnostics}")
    return best_cores, len(_cache), diagnostics


def _tt_svd(
    func: Callable,
    grids: list[np.ndarray],
    max_rank: int,
    tol: float,
    verbose: bool,
) -> tuple[list[np.ndarray], int, bool]:
    """Build TT cores via SVD of the full tensor.

    Evaluates the function at **all** grid points ($O(n^d)$), constructs
    the full $d$-dimensional tensor, then sequentially decomposes it
    via truncated SVD. This produces optimal TT ranks (up to the SVD
    truncation tolerance) and is useful for:

    - Validating TT-Cross accuracy against the best possible TT.
    - Confirming the function's intrinsic TT rank structure.
    - Moderate-dimension problems ($d \\leq 6$) where the full tensor
      fits in memory.

    The algorithm reshapes the tensor into a matrix at each unfolding,
    computes the SVD, truncates small singular values, and absorbs
    the remainder into the next unfolding.

    Parameters
    ----------
    func : callable
        Takes an (m, d) array of points and returns m values.
    grids : list of 1D ndarray
        Chebyshev nodes per dimension, in the original domain.
    max_rank : int
        Maximum TT rank for truncation.
    tol : float
        Singular value truncation tolerance. Singular values below
        ``tol * sigma_max`` are discarded at each unfolding.
    verbose : bool
        Print progress info.

    Returns
    -------
    cores : list of ndarray
        TT cores, each of shape (r_{k-1}, n_k, r_k). These are
        **value** cores (function values); the caller converts to
        coefficient cores via DCT-II.
    total_evals : int
        Total number of function evaluations (= full tensor size).
    capped : bool
        Whether ``max_rank`` dropped singular values above the tolerance.
    """
    n = [len(g) for g in grids]
    full_size = math.prod(n)

    if verbose:
        print(f"  Building full tensor ({full_size:,} evaluations)...")

    # Build full tensor
    T = func(_grid_points(grids)).reshape(n)

    cores, capped = _tt_svd_from_tensor(T, max_rank, tol)

    if verbose:
        ranks = [1] + [c.shape[2] for c in cores]
        print(f"  TT-SVD ranks: {ranks}")

    return cores, full_size, capped


def _tt_svd_from_tensor(
    tensor: np.ndarray,
    max_rank: int,
    tol: float,
) -> tuple[list[np.ndarray], bool]:
    """TT-SVD decomposition of a precomputed dense tensor.

    Unfolds the tensor one axis at a time, truncates the SVD of each
    unfolding and absorbs the remainder into the next one.

    Parameters
    ----------
    tensor : np.ndarray
        Full N-D tensor of function values, shape ``(n_0, n_1, ..., n_{d-1})``.
    max_rank : int
        Maximum TT rank.
    tol : float
        Singular value truncation tolerance relative to ``sigma_max``.

    Returns
    -------
    cores : list of ndarray
        TT cores, each of shape ``(r_{k-1}, n_k, r_k)``. These are
        **value** cores (function values at Chebyshev nodes along axis 1).
    capped : bool
        Whether ``max_rank`` dropped singular values above the tolerance.
    """
    n = list(tensor.shape)
    d = len(n)

    cores = []
    C = tensor.astype(np.float64)
    r_prev = 1
    capped = False

    for k in range(d - 1):
        C = C.reshape(r_prev * n[k], -1)
        U, S, Vt = np.linalg.svd(C, full_matrices=False)

        # Determine rank: cap at max_rank, drop near-zero singular values
        rank = min(max_rank, len(S))
        if S[0] > 0:
            effective = int(np.sum(S > tol * S[0]))
            capped |= effective > max_rank
            rank = max(1, min(rank, effective))

        U = U[:, :rank]
        S = S[:rank]
        Vt = Vt[:rank, :]

        cores.append(U.reshape(r_prev, n[k], rank))
        C = np.diag(S) @ Vt
        r_prev = rank

    # Last core
    cores.append(C.reshape(r_prev, n[d - 1], 1))
    return cores, capped


def _check_truncation(max_rank, tolerance):
    if max_rank < 1:
        raise ValueError(f"max_rank must be at least 1, got {max_rank}")
    if not 0 <= tolerance < np.inf:
        raise ValueError(f"tolerance must be finite and not negative, got {tolerance}")


def _cap_warning(max_rank, tolerance, name="TT-SVD"):
    return f"{name} stopped at max_rank={max_rank} without meeting tolerance {tolerance:.2e}."


# ======================================================================
# Orthogonalization primitives
# ======================================================================

def _orth_left_core(
    core_k: np.ndarray, core_k1: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """QR-orthogonalize core_k from the left; absorb R into core_k1.

    Parameters
    ----------
    core_k : np.ndarray of shape (r_k, n_k, r_{k+1})
    core_k1 : np.ndarray of shape (r_{k+1}, n_{k+1}, r_{k+2})

    Returns
    -------
    new_core_k : left-orthogonal (Q^T Q = I after unfolding)
    new_core_k1 : R absorbed into the left bond
    """
    r0, n, r1 = core_k.shape
    Q, R = np.linalg.qr(core_k.reshape(r0 * n, r1))
    new_core_k = Q.reshape(r0, n, Q.shape[1])
    new_core_k1 = np.einsum("ij,jpk->ipk", R, core_k1)
    return new_core_k, new_core_k1


def _orth_right_core(
    core_k_minus_1: np.ndarray, core_k: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """LQ-orthogonalize core_k from the right; absorb L into core_{k-1}.

    Implemented via QR on the transposed unfolding.
    """
    r_prev, n, r_next = core_k.shape
    # Unfold core_k as (r_prev, n * r_next). Right-orthogonality means rows
    # of this matrix are orthonormal: M M^T = I. Achieve via QR of M^T.
    M = core_k.reshape(r_prev, n * r_next)
    Qt, Rt = np.linalg.qr(M.T)  # Qt: (n*r_next, k), Rt: (k, r_prev)
    new_core_k = Qt.T.reshape(Qt.shape[1], n, r_next)
    L = Rt.T  # (r_prev, k)
    new_core_k_minus_1 = np.einsum("ipk,kj->ipj", core_k_minus_1, L)
    return new_core_k_minus_1, new_core_k


def _value_core_to_coeff_core(value_core: np.ndarray) -> np.ndarray:
    """Value core at Chebyshev Type I nodes -> coefficient core.

    Parameters
    ----------
    value_core : np.ndarray of shape ``(r_left, n_k, r_right)``
        Values at Chebyshev Type I nodes along ``axis=1``.

    Returns
    -------
    np.ndarray of shape ``(r_left, n_k, r_right)``
        Chebyshev expansion coefficients along ``axis=1``.
    """
    n_k = value_core.shape[1]
    coeff = dct(value_core[:, ::-1, :], type=2, axis=1) / n_k
    coeff[:, 0, :] /= 2
    return coeff


def _coeff_core_to_value_core(coeff_core: np.ndarray) -> np.ndarray:
    """Inverse of ``_value_core_to_coeff_core()``.

    Given a coefficient core, reconstruct values at the Chebyshev Type I
    nodes along ``axis=1``.

    Derivation: the forward transform (scipy ``norm='backward'``) is

        y = dct(x_rev, type=2, axis=1) / n
        y[0] /= 2

    scipy's default backward-normalised pair satisfies
    ``idct(dct(x, type=2), type=2) = x`` exactly, so inverting only requires
    undoing the two scalings the forward applied: double ``y[0]`` and
    multiply by ``n``. No additional ``2n`` factor is needed.
    """
    n_k = coeff_core.shape[1]
    c = coeff_core.copy()
    c[:, 0, :] *= 2  # undo the halving baked into the coefficient convention
    val_reversed = idct(c * n_k, type=2, axis=1)
    value_core = val_reversed[:, ::-1, :]
    return value_core


# ======================================================================
# ChebyshevTT class
# ======================================================================

class ChebyshevTT(_Interpolant):
    """Chebyshev interpolation in Tensor Train format.

    For functions of 5+ dimensions where full tensor interpolation
    is infeasible. Uses TT-Cross to build from O(d * n * r^2) function
    evaluations instead of O(n^d), then evaluates via TT inner product.

    Parameters
    ----------
    function : callable
        Function to approximate. Signature: ``f(point) -> float``
        where ``point`` is a list of floats.
    domain : list of (float, float)
        Bounds [(lo, hi), ...] for each dimension.
    n_nodes : list of int
        Number of Chebyshev nodes per dimension.
    max_rank : int, optional
        Maximum TT rank. Higher = more accurate, more expensive.
        Default is 10.
    tolerance : float, optional
        Convergence tolerance for TT-Cross. Default is 1e-6.
    max_sweeps : int, optional
        Maximum number of TT-Cross sweeps. Default is 10.
    max_derivative_order : int, optional
        Highest derivative order per dimension. Default is 2.
    vectorized : bool, optional
        If True, ``function`` takes an array of shape ``(m, num_dimensions)``, one
        point per row, and returns ``m`` values. The build then needs few calls.
        TT-Cross never sends the same point twice. Default is False.

    Examples
    --------
    >>> import math
    >>> def f(x):
    ...     return math.sin(x[0]) + math.sin(x[1]) + math.sin(x[2])
    >>> tt = ChebyshevTT(f, [[-1, 1], [-1, 1], [-1, 1]], [11, 11, 11]).build(seed=0)
    >>> round(float(tt.eval([0.5, 0.3, 0.1])), 4)
    0.8748
    """

    cross_diagnostics: CrossDiagnostics | None = None

    def __init__(
        self,
        function: Callable,
        domain: DomainLike,
        n_nodes: NodesLike,
        *,
        max_rank: int = 10,
        tolerance: float = 1e-6,
        max_sweeps: int = 10,
        max_derivative_order: int = 2,
        vectorized: bool = False,
    ):
        self.function = function
        self.vectorized = vectorized
        self.domain, self.n_nodes = _own_grid(domain, n_nodes)
        _check_truncation(max_rank, tolerance)
        self.max_rank = max_rank
        self.tolerance = tolerance
        self.max_sweeps = max_sweeps
        self.max_derivative_order = max_derivative_order

        # Build-time state
        self._coeff_cores: list[np.ndarray] | None = None
        self._build_time: float = 0.0
        self._total_build_evals: int = 0
        self._cached_error_estimate: float | None = None
        self.method: str | None = None
        # Only the cores are stored in this order: _dim_order[k] is the caller's
        # dimension of core k. Everything else is in the caller's order.
        # Identity by default; set by with_auto_order() for permuted builds.
        self._dim_order: list[int] = list(range(self.num_dimensions))

    def build(
        self,
        *,
        verbose: bool | int = False,
        seed: int | None = 0,
        method: str = "cross",
        check_points: ArrayLike | None = None,
    ) -> ChebyshevTT:
        """Build TT approximation and convert to Chebyshev coefficient cores.

        The build process has three stages:

        1. **Generate Chebyshev grids.** Compute Type I Chebyshev nodes
           in each dimension, scaled to the specified domain.
        2. **Build value cores.** Either TT-Cross (evaluating at
           $O(d \\cdot n \\cdot r^2)$ strategically selected points) or
           TT-SVD (evaluating the full $O(n^d)$ tensor, then decomposing
           via sequential SVD).
        3. **Convert to coefficient cores.** Apply DCT-II along the node
           axis of each core to convert from function values at Chebyshev
           nodes to Chebyshev expansion coefficients. This enables
           evaluation at arbitrary (non-grid) points via the Chebyshev
           polynomial inner product.

        After a cross build, ``cross_diagnostics`` holds the residuals and the
        reason for stopping.

        Parameters
        ----------
        verbose : bool or int, optional
            If True or 1, print build progress. If 2, also show a tqdm
            progress bar on the sweep loop (requires ``pychebyshev[viz]``).
            Default is False.
        seed : int or None, optional
            Random seed for TT-Cross. Ignored when ``method='svd'``.
            The default, 0, makes builds repeatable. ``None`` starts at random.
        method : ``'cross'`` or ``'svd'``, optional
            Build algorithm. ``'cross'`` (default) uses TT-Cross to
            evaluate the function at $O(d \\cdot n \\cdot r^2)$ strategically
            selected points. ``'svd'`` builds the full tensor and decomposes
            via truncated SVD -- only feasible for moderate dimensions
            ($d \\leq 6$) but useful for validation.
        check_points : array_like of shape (N, num_dimensions), optional
            Points where something happens that a few random samples can miss, such as
            a narrow peak. TT-Cross must fit the grid node nearest to each one.
            The finished model is then compared with the function at the points
            themselves. If it is wrong there, use more nodes or a smaller ``tolerance``.

        Returns
        -------
        ChebyshevTT
            This model, so that you can write ``tt = ChebyshevTT(...).build()``.

        Warns
        -----
        RuntimeWarning
            If the build misses ``tolerance``. ``max_rank`` is then often too small.
            Also if the error at one of ``check_points`` is larger than ``tolerance``
            times the root mean square of the model on its grid.
        """
        self._check_function()
        warning = self._build(verbose, seed, method, check_points)
        if warning:
            warnings.warn(warning, RuntimeWarning, stacklevel=2)
        return self

    def _build(self, verbose, seed, method="cross", check_points=None):
        """Build, and return a message if the result misses the tolerance."""
        if method not in ("cross", "svd"):
            raise ValueError(
                f"method must be 'cross' or 'svd', got {method!r}"
            )
        if method != "cross":
            self._check_dense_size()
        start = time.time()
        if check_points is not None:
            check_points = _validate_points(check_points, self.domain)
            expected = _evaluate_points(self.function, check_points, self.vectorized)
        cross_diagnostics = warning = None

        full_tensor_size = self.get_num_evaluation_points()
        if verbose:
            print(
                f"Building {self.num_dimensions}D ChebyshevTT "
                f"(max_rank={self.max_rank}, method={method!r})..."
            )
            print(f"  Full tensor would need {full_tensor_size:,} evaluations")

        # Step 1: Chebyshev Type I nodes for every core
        from pychebyshev._extrude_slice import _make_nodes_for_dim

        grids = [_make_nodes_for_dim(*self.domain[d], self.n_nodes[d]) for d in self._dim_order]

        # Step 2: Build value cores
        columns = np.argsort(self._dim_order)

        def storage_function(points):
            return _evaluate_points(self.function, points[:, columns], self.vectorized)

        if method == "cross":
            if verbose:
                print("  Running TT-Cross...")
            check_nodes = ()
            if check_points is not None:
                check_nodes = list(zip(*(
                    np.abs(check_points[:, d, np.newaxis] - grid).argmin(axis=1).tolist()
                    for d, grid in zip(self._dim_order, grids, strict=True)
                ), strict=True))
            value_cores, n_evals, cross_diagnostics = _tt_cross(
                storage_function,
                grids,
                max_rank=self.max_rank,
                tol=self.tolerance,
                max_sweeps=self.max_sweeps,
                verbose=verbose,
                seed=seed,
                check_nodes=check_nodes,
            )
            if cross_diagnostics.stop_reason != "tolerance":
                warning = (
                    f"TT-Cross stopped ({cross_diagnostics.stop_reason}) "
                    f"without meeting tolerance {self.tolerance:.2e} "
                    f"(relative error {_residual(cross_diagnostics):.2e} at sampled points)."
                )
        else:
            value_cores, n_evals, capped = _tt_svd(
                storage_function,
                grids,
                max_rank=self.max_rank,
                tol=self.tolerance,
                verbose=verbose,
            )
            if capped:
                warning = _cap_warning(self.max_rank, self.tolerance)

        # Step 3: Convert value cores to Chebyshev coefficient cores via DCT-II.
        #
        # Each value core has shape (r_{k-1}, n_k, r_k), where the middle
        # axis contains function values at Chebyshev Type I nodes. We need
        # Chebyshev expansion coefficients for evaluation at arbitrary points.
        #
        # The transform for each core is:
        #   1. Reverse along the node axis ([:, ::-1, :]) to match DCT-II
        #      convention with Type I nodes.
        #   2. Apply DCT-II along axis=1 and normalize by n_k.
        #   3. Halve the zeroth coefficient (DCT-II convention for
        #      Chebyshev series).
        #
        # This is the same transform used by ChebyshevApproximation's
        # _chebyshev_coefficients_1d(), extended to 3D cores.
        coeff_cores = [_value_core_to_coeff_core(core) for core in value_cores]

        self._coeff_cores = coeff_cores
        self._total_build_evals = n_evals
        self.method = method
        self.cross_diagnostics = cross_diagnostics
        self._cached_error_estimate = None
        self.built = True

        if check_points is not None:
            # A good fit at the nodes can still be wrong between them.
            self._total_build_evals += len(expected)
            errors = np.abs(self.eval_batch(check_points) - expected)
            mean_square = np.ones((1, 1))
            for core in value_cores:
                mean_square = np.einsum("ab,anc,bnd->cd", mean_square, core, core) / core.shape[1]
            allowed = self.tolerance * math.sqrt(mean_square[0, 0])
            if warning is None and errors.max(initial=0) > allowed:
                worst = int(errors.argmax())
                warning = (
                    f"The model meets tolerance {self.tolerance:.2e} on average over its nodes but is off by "
                    f"{errors[worst]:.2e} at check point {check_points[worst].tolist()}. "
                    "Use more nodes or a smaller tolerance."
                )
        self._build_time = time.time() - start

        if verbose:
            tt_storage = sum(c.size for c in self._coeff_cores)
            print(f"  Built in {self._build_time:.3f}s "
                  f"({self._total_build_evals:,} function evaluations)")
            print(f"  TT ranks: {self.tt_ranks}")
            print(f"  Compression: {full_tensor_size:,} -> {tt_storage:,} elements "
                  f"({full_tensor_size / tt_storage:.1f}x)")
        return warning

    def orth_left(self, position: int) -> None:
        """Left-orthogonalize cores ``[0..position-1]`` in place.

        After the call, each core ``C_k`` for ``k < position``, reshaped as
        an ``(r_k * n_k, r_{k+1})`` matrix, satisfies ``C^T C = I``. The R
        factors are absorbed rightward into ``core[position]``; the
        represented tensor is unchanged.

        Parameters
        ----------
        position : int
            Pivot core index, must be in ``range(1, num_dimensions)``.

        Raises
        ------
        RuntimeError
            If the TT has not been built.
        ValueError
            If ``position`` is outside ``[1, num_dimensions - 1]``.
        """
        self._check_built()
        d = self.num_dimensions
        if not (1 <= position < d):
            raise ValueError(
                f"position must be in [1, {d - 1}] for orth_left, got {position}"
            )
        for k in range(position):
            self._coeff_cores[k], self._coeff_cores[k + 1] = _orth_left_core(
                self._coeff_cores[k], self._coeff_cores[k + 1]
            )
        self._cached_error_estimate = None

    def orth_right(self, position: int) -> None:
        """Right-orthogonalize cores ``[position+1..d-1]`` in place.

        Mirror of ``orth_left()``. Each core ``C_k`` for ``k > position``,
        reshaped as an ``(r_k, n_k * r_{k+1})`` matrix, satisfies
        ``C C^T = I``. L factors are absorbed leftward; the tensor is
        unchanged.

        Parameters
        ----------
        position : int
            Pivot core index, must be in ``range(0, num_dimensions - 1)``.

        Raises
        ------
        RuntimeError
            If the TT has not been built.
        ValueError
            If ``position`` is outside ``[0, num_dimensions - 2]``.
        """
        self._check_built()
        d = self.num_dimensions
        if not (0 <= position < d - 1):
            raise ValueError(
                f"position must be in [0, {d - 2}] for orth_right, got {position}"
            )
        for k in range(d - 1, position, -1):
            self._coeff_cores[k - 1], self._coeff_cores[k] = _orth_right_core(
                self._coeff_cores[k - 1], self._coeff_cores[k]
            )
        self._cached_error_estimate = None

    def _remaining_order(self, removed):
        """Order of the cores that are left without some dimensions, renumbered from 0."""
        kept = [d for d in self._dim_order if d not in removed]
        return [sorted(kept).index(d) for d in kept]

    def inner_product(self, other: ChebyshevTT) -> float:
        """Frobenius inner product of the Chebyshev coefficient tensors of two TTs.

        Because ``_coeff_cores`` stores Chebyshev expansion coefficients
        (DCT-II applied during ``build()``), contracting the cores core-by-core
        yields $\\sum_{i_1,\\ldots,i_d} C_{\\text{self}}[i_1,\\ldots,i_d] \\,
        C_{\\text{other}}[i_1,\\ldots,i_d]$, where $C$ denotes the full
        coefficient tensor. The core-by-core contraction costs
        $O(d \\cdot n \\cdot r_s \\cdot r_o \\cdot (r_s + r_o))$ operations and
        $O(n \\cdot r_s \\cdot r_o)$ extra memory, where $r_s, r_o$ are the TT ranks
        of ``self`` and ``other``.

        Parameters
        ----------
        other : ChebyshevTT
            Must have the same ``domain`` and the same ``n_nodes`` as ``self``.

        Returns
        -------
        float
            Frobenius inner product of the two Chebyshev coefficient tensors,
            $\\sum_{i_1,\\ldots,i_d} C_{\\text{self}}[i] \\, C_{\\text{other}}[i]$.

        Raises
        ------
        RuntimeError
            If either TT is not built.
        ValueError
            If ``other`` is not a ChebyshevTT, or has a different ``domain``
            or ``n_nodes``.
        """
        self._check_built()
        if not isinstance(other, ChebyshevTT):
            raise ValueError(
                f"other must be a ChebyshevTT, got {type(other).__name__}"
            )
        other._check_built()
        if list(self._dim_order) != list(other._dim_order):
            raise ValueError(
                f"inner_product requires matching _dim_order: "
                f"{self._dim_order} vs {other._dim_order}. "
                f"Call other = other.reorder(self._dim_order) "
                f"(or self = self.reorder(other._dim_order)) to align "
                f"before computing inner_product."
            )
        if not _same_domain(self.domain, other.domain):
            raise ValueError(
                "inner_product requires matching domains; "
                f"got {self.domain} vs {other.domain}"
            )
        if list(self.n_nodes) != list(other.n_nodes):
            raise ValueError(
                "inner_product requires matching n_nodes; "
                f"got {self.n_nodes} vs {other.n_nodes}"
            )

        M = np.array([[1.0]])  # (r_self_0, r_other_0) = (1, 1)
        for k in range(self.num_dimensions):
            A = self._coeff_cores[k]   # (r_self_k, n_k, r_self_{k+1})
            B = other._coeff_cores[k]  # (r_other_k, n_k, r_other_{k+1})
            # M[i,j] * B[j,p,b], then A[i,p,a] -> new_M[a,b]. All three at once cost r^4.
            M = np.tensordot(A, np.tensordot(M, B, 1), ((0, 1), (0, 1)))
        return float(M[0, 0])

    def integrate(
        self,
        dims: Sequence[int] | int | None = None,
        bounds: Sequence | None = None,
    ) -> float | ChebyshevTT:
        """Integrate the TT-approximated function over selected dimensions.

        Parameters
        ----------
        dims : list of int, int, or None
            Dimensions to integrate out, but not every one. Without them, the
            result is the integral over all dimensions, a number.
        bounds : list of (lo, hi), (lo, hi), or None
            Bounds in the order of ``dims``, or of all dimensions without ``dims``. ``None``
            means each dim's full domain. Individual ``None`` entries also
            mean full domain for that dim.

        Returns
        -------
        float
            Integral over all dimensions, without ``dims``.
        ChebyshevTT
            TT over the other dimensions, with ``dims``.

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        ValueError
            If ``dims`` contains out-of-range or repeated indices or every dimension, or
            ``bounds`` are invalid (outside domain, lo > hi, or length mismatch).
        """
        from pychebyshev._calculus import (
            _integrate_tt_along_dim,
            _integration_dims,
            _normalize_bounds,
            _quadrature_weights,
        )
        from pychebyshev._extrude_slice import _make_nodes_for_dim

        self._check_built()

        dims = _integration_dims(dims, self.num_dimensions)

        if any(d < 0 or d >= self.num_dimensions for d in dims):
            raise ValueError(
                f"dims contains out-of-range index "
                f"(num_dimensions={self.num_dimensions}, dims={dims})"
            )
        normalized_bounds = _normalize_bounds(dims, bounds, self.domain)

        # Contract the core of each integrated dimension with scaled quadrature
        # weights. Keys are positions in the train.
        contracted = {}
        for d, bd in zip(dims, normalized_bounds, strict=True):
            nodes = _make_nodes_for_dim(*self.domain[d], self.n_nodes[d])
            weights = _quadrature_weights(nodes, self.domain[d], bd)
            k = self._dim_order.index(d)
            val_core = _coeff_core_to_value_core(self._coeff_cores[k])
            contracted[k] = _integrate_tt_along_dim(val_core, weights)

        if len(dims) == self.num_dimensions:
            # Full integration: chain-multiply all M_k matrices → scalar
            result = contracted[0]
            for k in range(1, self.num_dimensions):
                result = result @ contracted[k]
            return float(result.ravel()[0])

        # Partial integration: absorb each contracted matrix into a
        # neighboring kept core via matrix multiplication on the rank dim.
        new_coeff_cores = []
        pending = None  # accumulated product of consecutive M_k matrices

        for k in range(self.num_dimensions):
            if k in contracted:
                M = contracted[k]
                if pending is not None:
                    M = pending @ M
                pending = M
                continue
            # A kept core absorbs any pending matrix into its left rank dimension
            core = self._coeff_cores[k].copy()
            if pending is not None:
                core = np.einsum("lr,rjs->ljs", pending, core)
                pending = None
            new_coeff_cores.append(core)

        # If pending remains (trailing integrated dims), absorb into the
        # right rank of the last kept core
        if pending is not None and new_coeff_cores:
            last = new_coeff_cores[-1]
            last = np.einsum("ljs,sr->ljr", last, pending)
            new_coeff_cores[-1] = last

        # Construct result TT via factory bypass (skip __init__ / build()).
        result_tt = self.__class__.__new__(self.__class__)
        result_tt.function = None
        result_tt.domain = [list(b) for d, b in enumerate(self.domain) if d not in dims]
        result_tt.n_nodes = [n for d, n in enumerate(self.n_nodes) if d not in dims]
        result_tt._coeff_cores = new_coeff_cores
        result_tt.built = True
        result_tt._build_time = 0.0
        result_tt._total_build_evals = 0
        result_tt._cached_error_estimate = None
        result_tt.max_rank = self.max_rank
        result_tt.tolerance = self.tolerance
        result_tt.max_sweeps = self.max_sweeps
        result_tt.max_derivative_order = self.max_derivative_order
        result_tt.method = self.method
        result_tt._dim_order = self._remaining_order(dims)
        return result_tt

    def _to_1d_chebyshev(self, sliced_1d):
        """Build a 1-D ChebyshevApproximation from a 1-D ChebyshevTT.

        Uses ``to_dense()`` to extract the values vector, then constructs
        a ChebyshevApproximation via ``from_values``. ``to_dense()``
        already applies the inverse permutation so values are in user
        frame.

        Parameters
        ----------
        sliced_1d : ChebyshevTT
            A 1-D TT (``num_dimensions == 1``).

        Returns
        -------
        ChebyshevApproximation
            1-D Chebyshev approximation matching *sliced_1d*'s values.
        """
        from pychebyshev.barycentric import ChebyshevApproximation

        assert sliced_1d.num_dimensions == 1, (
            f"_to_1d_chebyshev expects a 1-D TT, got {sliced_1d.num_dimensions}-D"
        )

        values = np.asarray(sliced_1d.to_dense(), dtype=float).reshape(-1)
        return ChebyshevApproximation.from_values(values, sliced_1d.domain)

    def roots(self, dim=None, fixed=None):
        """Find the roots of the TT-approximated function along *dim*.

        Roots where the function touches zero without crossing it can be missed.

        Reduces to a 1-D problem by slicing all other dimensions to
        their fixed values, then delegates to
        ``ChebyshevApproximation.roots()``.

        Parameters
        ----------
        dim : int or None
            Dimension index. Defaults to 0 for 1-D.
        fixed : dict or None
            ``{dim_index: value}`` for all dimensions except *dim*.

        Returns
        -------
        ndarray
            Sorted real root locations in the physical domain.

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        ValueError
            If validation fails or values are out of domain.
        """
        self._check_built()

        from pychebyshev._calculus import _validate_calculus_args

        dim, slice_params = _validate_calculus_args(
            self.num_dimensions, dim, fixed, self.domain
        )

        sliced = self.slice(slice_params) if slice_params else self
        cheb_1d = self._to_1d_chebyshev(sliced)
        return cheb_1d.roots()

    def minimize(self, dim=None, fixed=None):
        """Find the minimum value of the TT along a dimension.

        Reduces to a 1-D problem by slicing all other dimensions to
        their fixed values, then delegates to
        ``ChebyshevApproximation.minimize()``. See ``roots()`` for
        parameter details.

        Parameters
        ----------
        dim : int or None
            Dimension index. Defaults to 0 for 1-D.
        fixed : dict or None
            ``{dim_index: value}`` for all dimensions except *dim*.

        Returns
        -------
        (value, location) : (float, float)
            The minimum value and its location in the physical domain.

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        ValueError
            If validation fails or values are out of domain.
        """
        self._check_built()

        from pychebyshev._calculus import _validate_calculus_args

        dim, slice_params = _validate_calculus_args(
            self.num_dimensions, dim, fixed, self.domain
        )

        sliced = self.slice(slice_params) if slice_params else self
        cheb_1d = self._to_1d_chebyshev(sliced)
        return cheb_1d.minimize()

    def maximize(self, dim=None, fixed=None):
        """Find the maximum value of the TT along a dimension.

        Reduces to a 1-D problem by slicing all other dimensions to
        their fixed values, then delegates to
        ``ChebyshevApproximation.maximize()``. See ``minimize()`` for
        parameter details.

        Parameters
        ----------
        dim : int or None
            Dimension index. Defaults to 0 for 1-D.
        fixed : dict or None
            ``{dim_index: value}`` for all dimensions except *dim*.

        Returns
        -------
        (value, location) : (float, float)
            The maximum value and its location in the physical domain.

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        ValueError
            If validation fails or values are out of domain.
        """
        self._check_built()

        from pychebyshev._calculus import _validate_calculus_args

        dim, slice_params = _validate_calculus_args(
            self.num_dimensions, dim, fixed, self.domain
        )

        sliced = self.slice(slice_params) if slice_params else self
        cheb_1d = self._to_1d_chebyshev(sliced)
        return cheb_1d.maximize()

    def _check_dense_size(self, columns=1):
        """Reject grids whose float64 result cannot be indexed by NumPy."""
        count = self.get_num_evaluation_points() * columns
        if count > np.iinfo(np.intp).max // np.dtype(float).itemsize:
            raise OverflowError(f"Dense grid of {count} floats exceeds NumPy's addressable size")

    def to_dense(self) -> np.ndarray:
        """Materialize the TT chain into a full N-D tensor of values.

        Returns
        -------
        np.ndarray
            Shape ``tuple(n_nodes)``. ``dense[i_0, i_1, ..., i_{d-1}]`` equals
            ``self.eval([nodes_0[i_0], ..., nodes_{d-1}[i_{d-1}]])`` to machine
            precision.

        Notes
        -----
        Use sparingly: storage is ``prod(n_nodes)`` floats. Useful for
        inspection, conversion, or piping through
        ``ChebyshevApproximation.from_values()`` to convert TT → barycentric.
        The axes are in your order, also after ``reorder()``.
        """
        self._check_built()

        self._check_dense_size()
        # Convert all coefficient cores to value cores
        value_cores = [_coeff_core_to_value_core(c) for c in self._coeff_cores]

        # Einsum chain: G_1[1, j_0, a_0] G_2[a_0, j_1, a_1] ... G_d[a_{d-1}, j_{d-1}, 1]
        # Result shape: (1, n_0, n_1, ..., n_{d-1}, 1)
        result = value_cores[0]  # shape (1, n_0, r_0)
        for k in range(1, self.num_dimensions):
            # result has shape (1, n_0, ..., n_{k-1}, r_{k-1})
            # multiply by value_cores[k] of shape (r_{k-1}, n_k, r_k)
            # → (1, n_0, ..., n_{k-1}, n_k, r_k)
            result = np.einsum("...r,rjs->...js", result, value_cores[k])

        # Squeeze the rank-1 boundary dimensions and put the axes in the caller's order.
        result = result.reshape([self.n_nodes[d] for d in self._dim_order])
        return np.transpose(result, np.argsort(self._dim_order))

    def extrude(self, params):
        """Add one or more dimensions where the function is constant.

        Inserts a rank-preserving TT core encoding the constant function 1
        at the specified position(s). The extruded TT evaluates identically
        to the original over the existing dimensions, regardless of the new
        dimension's coordinate.

        Parameters
        ----------
        params : tuple | list[tuple]
            Either a single tuple ``(dim_idx, (lo, hi), n_nodes_new)`` or a
            list of such tuples. ``dim_idx`` is the insertion index (0-based)
            in the result's dimensions.

        Returns
        -------
        ChebyshevTT
            TT over ``(num_dimensions + len(params))`` dims; the function is
            constant (equal to the original) over each newly added dim.

        Notes
        -----
        The new core has shape ``(r_at, n_new, r_at)`` where ``r_at`` is the
        rank at the insertion boundary. Only the ``c_0`` coefficient slot is
        nonzero (set to 1.0), encoding the constant function 1 in DCT-II
        Chebyshev coefficient space.
        """
        self._check_built()

        from pychebyshev._extrude_slice import (
            _extrude_tt_core,
            _normalize_extrusion_params,
        )

        norm_params = _normalize_extrusion_params(params, self.num_dimensions)
        identity = self._dim_order == list(range(self.num_dimensions))

        new_cores = list(self._coeff_cores)
        new_domain = [list(b) for b in self.domain]
        new_n_nodes = list(self.n_nodes)
        new_dim_order = list(self._dim_order)

        # Ascending, so that each index is one in the result. Dimensions at or
        # above it move up by 1. A reordered train gets its new cores at the end.
        for dim_idx, (lo, hi), n_new in norm_params:
            position = dim_idx if identity else len(new_cores)
            new_cores = _extrude_tt_core(new_cores, position, lo, hi, n_new)
            new_domain.insert(dim_idx, [lo, hi])
            new_n_nodes.insert(dim_idx, n_new)
            new_dim_order = [d + (d >= dim_idx) for d in new_dim_order]
            new_dim_order.insert(position, dim_idx)

        obj = self.__class__.__new__(self.__class__)
        obj.function = None
        obj.domain = new_domain
        obj.n_nodes = new_n_nodes
        obj.max_rank = self.max_rank
        obj.tolerance = self.tolerance
        obj.max_sweeps = self.max_sweeps
        obj.max_derivative_order = self.max_derivative_order
        obj.method = self.method
        obj._coeff_cores = new_cores
        obj.built = True
        obj._build_time = 0.0
        obj._total_build_evals = 0
        obj._cached_error_estimate = None
        obj._dim_order = new_dim_order
        return obj

    def slice(self, *params):
        """Fix one or more dimensions at given values, returning a lower-dim TT.

        Contracts each targeted TT core at the given value via barycentric
        interpolation (converting from coefficient space to value space first),
        then absorbs the resulting matrix into a neighboring core.

        Parameters
        ----------
        *params
            A dimension and a value, ``slice(0, 0.5)``, one such pair, or a list
            of pairs. Each value must lie within the domain of its dimension.

        Returns
        -------
        ChebyshevTT
            TT over the other dimensions.

        Raises
        ------
        RuntimeError
            If the interpolant has not been built yet.
        ValueError
            If a slice value is outside the domain, if slicing all
            dimensions, or if ``dim_index`` is out of range or duplicated.
        """
        self._check_built()

        from pychebyshev._extrude_slice import (
            _make_nodes_for_dim,
            _normalize_slicing_params,
            _slice_tt_core,
        )

        norm_params = _normalize_slicing_params(params, self.num_dimensions)

        # Validate values within domain before modifying anything.
        for dim_idx, value in norm_params:
            lo, hi = self.domain[dim_idx]
            if not lo <= value <= hi:
                raise ValueError(
                    f"Slice value {value} for dim {dim_idx} is outside "
                    f"domain [{lo}, {hi}]"
                )

        # The last core first, so that the positions of the others stay valid.
        new_cores = list(self._coeff_cores)
        for dim_idx, value in sorted(norm_params, key=lambda p: -self._dim_order.index(p[0])):
            lo, hi = self.domain[dim_idx]
            nodes = _make_nodes_for_dim(lo, hi, self.n_nodes[dim_idx])
            new_cores = _slice_tt_core(
                new_cores, self._dim_order.index(dim_idx), value, lo, hi, nodes
            )
        sliced = [dim_idx for dim_idx, _ in norm_params]

        obj = self.__class__.__new__(self.__class__)
        obj.function = None
        obj.domain = [list(b) for d, b in enumerate(self.domain) if d not in sliced]
        obj.n_nodes = [n for d, n in enumerate(self.n_nodes) if d not in sliced]
        obj.max_rank = self.max_rank
        obj.tolerance = self.tolerance
        obj.max_sweeps = self.max_sweeps
        obj.max_derivative_order = self.max_derivative_order
        obj.method = self.method
        obj._coeff_cores = new_cores
        obj.built = True
        obj._build_time = 0.0
        obj._total_build_evals = 0
        obj._cached_error_estimate = None
        obj._dim_order = self._remaining_order(sliced)
        return obj

    def _basis(self, k, x, order):
        """Chebyshev polynomials of core ``k`` at each ``x``, or their derivative on [-1, 1]."""
        d = self._dim_order[k]
        a, b = self.domain[d]
        # T_j(cos t) = cos(j t). An endpoint can round to just outside [-1, 1].
        angle = np.arccos(np.clip(2.0 * (x - a) / (b - a) - 1.0, -1.0, 1.0))
        polynomials = np.cos(angle[:, np.newaxis] * np.arange(self.n_nodes[d]))
        if not order:
            return polynomials
        derivative = _derivative_coefficients(self.n_nodes[d], order)
        return polynomials[:, : len(derivative)] @ derivative

    def _chain_rule(self, values, order):
        """Scale derivatives on [-1, 1] to the domain, with the order in storage order.

        One factor at a time: a power of 2 / (b - a) can overflow when the
        derivative itself does not.
        """
        for d, n in zip(self._dim_order, order, strict=True):
            a, b = self.domain[d]
            for _ in range(n):
                values = values * (2.0 / (b - a))
        return values

    def _sweep(self, points, orders):
        """Evaluate at points that have already been checked, one column per order.

        An order differentiates some cores. Those before the first and after the last
        of them give the same product for every order, so it is computed once.
        """
        cores, last, N = self._coeff_cores, self.num_dimensions - 1, len(points)
        orders = [[order[d] for d in self._dim_order] for order in orders]
        spans = []
        for order in orders:
            # A value differentiates nothing, so it can end at the last core.
            active = np.flatnonzero(order) if any(order) else [last]
            spans.append((active[0], active[-1]))
        bases = {
            (k, n): self._basis(k, points[:, d], n)
            for k, d in enumerate(self._dim_order)
            for n in {0, *(order[k] for order in orders)}
        }

        def times_core(left, k):
            # Leaves the polynomial axis of core k open: (N, n_k, rank).
            core = cores[k]
            return (left @ core.reshape(len(core), -1)).reshape(N, *core.shape[1:])

        # right[k] is the product of all cores after core k, one row per point.
        right = {last: np.ones((N, 1))}
        for k in range(last, min((stop for _, stop in spans), default=last), -1):
            core = cores[k]
            open_core = (right[k] @ core.reshape(-1, core.shape[2]).T).reshape(N, *core.shape[:2])
            right[k - 1] = np.einsum("nij,nj->ni", open_core, bases[k, 0])

        results = np.empty((N, len(orders)))
        left = np.ones((N, 1))
        for k in range(max((first for first, _ in spans), default=-1) + 1):
            open_core = times_core(left, k)
            for column, (order, (first, stop)) in enumerate(zip(orders, spans, strict=True)):
                if first == k:
                    row = np.einsum("nj,njk->nk", bases[k, order[k]], open_core)
                    for i in range(k + 1, stop + 1):
                        row = np.einsum("nj,njk->nk", bases[i, order[i]], times_core(row, i))
                    values = np.einsum("nk,nk->n", row, right[stop])
                    results[:, column] = self._chain_rule(values, order)
            left = np.einsum("nj,njk->nk", bases[k, 0], open_core)
        return results

    def _evaluate_batch(self, points, orders):
        """Evaluate at points that have already been checked, one column per order."""
        # A few thousand points at a time keep the intermediate arrays small.
        results = np.empty((len(points), len(orders)))
        for start in range(0, len(points), 2048):
            block = slice(start, start + 2048)
            results[block] = self._sweep(points[block], orders)
        return results

    def _evaluate(self, point, orders):
        """Evaluate several derivatives at a point that has already been checked."""
        return self._sweep(np.array([point]), orders)[0].tolist()

    # ------------------------------------------------------------------
    # Error estimation
    # ------------------------------------------------------------------

    def error_estimate(self) -> float:
        """Estimate interpolation error from Chebyshev coefficient cores.

        For each dimension, takes the root sum of squares of every
        coefficient of the full tensor at the last index of that dimension,
        or at the one before it if larger. Returns the sum across dimensions.
        The constant term is not counted.

        This is an approximate analog of the ex ante error estimation
        from Ruiz & Zeron (2022), Section 3.4, adapted for TT format.

        Returns
        -------
        float
            Estimated interpolation error.

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        """
        self._check_built()

        if self._cached_error_estimate is not None:
            return self._cached_error_estimate

        # With every other core orthogonal, one core's slices hold the norms
        # of the full tensor's slices.
        cores = list(self._coeff_cores)
        for d in range(self.num_dimensions - 1, 0, -1):
            cores[d - 1], cores[d] = _orth_right_core(cores[d - 1], cores[d])
        total_error = 0.0
        for d in range(self.num_dimensions):
            tail = cores[d][:, _tail_start(cores[d].shape[1]):]
            total_error += float(np.sqrt((tail**2).sum(axis=(0, 2))).max())
            if d + 1 < self.num_dimensions:
                cores[d], cores[d + 1] = _orth_left_core(cores[d], cores[d + 1])

        self._cached_error_estimate = total_error
        return total_error

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def tt_ranks(self) -> list[int]:
        """TT ranks [1, r_1, r_2, ..., r_{d-1}, 1].

        Returns
        -------
        list of int
            The TT rank vector. Only available after ``build()``.

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        """
        self._check_built()
        return [1] + [core.shape[2] for core in self._coeff_cores]

    @property
    def compression_ratio(self) -> float:
        """Ratio of full tensor elements to TT storage elements.

        Returns
        -------
        float
            Compression ratio (> 1 means TT is more compact).

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        """
        self._check_built()
        full_size = self.get_num_evaluation_points()
        tt_size = sum(c.size for c in self._coeff_cores)
        return full_size / tt_size

    @property
    def total_build_evals(self) -> int:
        """Total number of function evaluations used during build.

        Returns
        -------
        int
            Number of function evaluations. Only meaningful after
            ``build()``.
        """
        return self._total_build_evals

    @property
    def dim_order(self) -> list[int]:
        """The order in which the train stores the dimensions.

        ``dim_order[k]`` is the dimension of core ``k``. It is
        ``[0, 1, ..., d-1]`` unless ``with_auto_order()`` or ``reorder()``
        chose another order. Points, ``domain``, ``n_nodes`` and every
        dimension index stay in your order. Only ``tt_ranks``, ``orth_left()``
        and ``orth_right()`` count cores.

        Returns
        -------
        list of int
            A copy of the internal permutation vector.
        """
        return list(self._dim_order)

    def reorder(
        self,
        new_order,
        *,
        max_rank=None,
        tolerance=None,
    ) -> ChebyshevTT:
        """Return a new TT whose storage permutation matches ``new_order``.

        Implements the realignment via TT-swap (adjacent-axis SVDs in
        coefficient space). The swap sequence is determined by bubble-sorting
        the current ``self._dim_order`` into ``new_order``; each swap costs
        an SVD over the merged 2-core block.

        Parameters
        ----------
        new_order : sequence of int
            Target permutation. Must be a permutation of
            ``range(self.num_dimensions)``. The result has ``dim_order ==
            list(new_order)``.
        max_rank : int, optional
            Cap for the rank introduced by each swap's SVD. Defaults to
            ``self.max_rank``. The result keeps the larger of the two caps.
        tolerance : float, optional
            Relative singular-value cutoff for each swap's SVD. Defaults to
            ``self.tolerance``.

        Returns
        -------
        ChebyshevTT
            New TT representing the same function with storage permuted to
            ``new_order``. ``self`` is not mutated.

        Raises
        ------
        ValueError
            If ``new_order`` is not a permutation of
            ``range(self.num_dimensions)``.

        Warns
        -----
        RuntimeWarning
            If ``max_rank`` is too small for ``tolerance``.
        """
        from pychebyshev._algebra import _tt_swap_adjacent

        self._check_built()
        new_order = list(new_order)
        d = self.num_dimensions
        if sorted(new_order) != list(range(d)):
            raise ValueError(
                f"new_order must be a permutation of range({d}); got {new_order!r}"
            )
        eff_max_rank = self.max_rank if max_rank is None else max_rank
        eff_tol = self.tolerance if tolerance is None else tolerance
        _check_truncation(eff_max_rank, eff_tol)
        if new_order == self._dim_order:
            obj = self.clone()
            obj.max_rank = max(self.max_rank, eff_max_rank)
            return obj

        # Bubble-sort current_order into new_order via adjacent swaps.
        current_order = list(self._dim_order)
        cores = [c.copy() for c in self._coeff_cores]

        # Truncating a swap is only accurate when every other core is orthogonal.
        for i in range(d - 1, 0, -1):
            cores[i - 1], cores[i] = _orth_right_core(cores[i - 1], cores[i])

        # For each target position k, find where the desired orig dim lives
        # right now and bubble it leftward into place.
        capped = False
        for k in range(d):
            target_orig = new_order[k]
            j = current_order.index(target_orig)
            for i in range(j - 1):
                cores[i], cores[i + 1] = _orth_left_core(cores[i], cores[i + 1])
            while j > k:
                cores, dropped = _tt_swap_adjacent(
                    cores, j - 1, max_rank=eff_max_rank, tolerance=eff_tol
                )
                capped |= dropped
                current_order[j - 1], current_order[j] = (
                    current_order[j], current_order[j - 1]
                )
                j -= 1

        assert current_order == new_order
        if capped:
            warnings.warn(
                _cap_warning(eff_max_rank, eff_tol, "reorder()"), RuntimeWarning, stacklevel=2
            )

        obj = self.__class__.__new__(self.__class__)
        obj.function = None
        obj.domain = [list(b) for b in self.domain]
        obj.n_nodes = list(self.n_nodes)
        obj.max_rank = max(self.max_rank, eff_max_rank)
        obj.tolerance = self.tolerance
        obj.max_sweeps = self.max_sweeps
        obj.max_derivative_order = self.max_derivative_order
        obj.descriptor = self.descriptor
        obj.method = self.method
        obj._coeff_cores = cores
        obj.built = True
        obj._build_time = 0.0
        obj._total_build_evals = 0
        obj._cached_error_estimate = None
        obj._dim_order = list(new_order)
        return obj

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def get_constructor_type(self) -> str:
        """Return the class name."""
        return type(self).__name__

    def get_num_evaluation_points(self) -> int:
        """Return the number of points in the underlying Cartesian evaluation
        grid (``prod(n_nodes)``).

        Note: TT-Cross actually queries a sparse subset of size
        ``O(d·n·r²)``; this method returns the full Cartesian grid size to
        match ``get_evaluation_points()``. The actual
        TT-Cross f-evaluation count is exposed separately as
        ``self.total_build_evals``.

        Returns
        -------
        int
            Size of the full Cartesian Chebyshev grid.
        """
        return math.prod(map(int, self.n_nodes))

    def get_evaluation_points(self) -> np.ndarray:
        """Return the full Cartesian grid of node positions across all
        dimensions. Note: TT-Cross only queries a sparse subset; this method
        returns the underlying full grid the cross algorithm samples from
        (matching ``get_num_evaluation_points()``).

        Returns
        -------
        np.ndarray
            Shape ``(N, num_dimensions)`` where ``N = prod(n_nodes)``.
            Rows and columns follow the caller's axis order, also after
            ``reorder()``: row ``i`` is the point of ``to_dense().ravel()[i]``.
        """
        self._check_dense_size(self.num_dimensions)
        nodes = self.nodes(self.domain, self.n_nodes)["nodes_per_dim"]
        return _grid_points(nodes)

    def clone(self) -> ChebyshevTT:
        """Return an independent deep copy of this interpolant.

        All mutable state (TT cores, descriptor) is
        duplicated. Mutating the clone does not affect the original.

        Note
        ----
        Like ``save()`` / ``load()``, the source ``function`` callable is
        not duplicated -- the clone has ``function = None``. Evaluation,
        algebra and saving still work; ``build()`` needs a function.

        Returns
        -------
        ChebyshevTT
            A new instance with deep-copied state.
        """
        import copy
        return copy.deepcopy(self)

    def sobol_indices(self, distributions: Sequence | None = None) -> dict:
        """Compute first-order + total-order Sobol sensitivity indices.

        Parameters
        ----------
        distributions : sequence, optional
            One entry per dimension: a frozen continuous ``scipy.stats`` distribution, or
            None for uniform on the domain. By default every input is uniform. The inputs
            are independent. A model knows nothing outside its domain, so each
            distribution is conditioned on the domain.

        Returns
        -------
        dict
            ``{"first_order": {dim: index}, "total_order": {dim: index},
            "variance": float}``

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        ValueError
            If a distribution has no probability in the domain, or the count is wrong.

        Notes
        -----
        Computed natively by contracting through the TT coefficient cores;
        no dense materialization. Cost O(d * n * r^2) per dim. Mathematically
        equivalent to ``ChebyshevApproximation.sobol_indices()`` on the
        dense version of the same function.
        """
        self._check_built()

        from pychebyshev._sensitivity import _compute_sobol_from_tt_cores, _input_laws

        laws = _input_laws(distributions, self.domain)
        indices = _compute_sobol_from_tt_cores(  # Keyed by core.
            self._coeff_cores,
            [self.domain[d] for d in self._dim_order],
            [laws[d] for d in self._dim_order],
        )
        for name in ("first_order", "total_order"):
            indices[name] = {
                d: indices[name][self._dim_order.index(d)] for d in range(self.num_dimensions)
            }
        return indices

    @classmethod
    def from_values(
        cls,
        values: ArrayLike,
        domain: DomainLike,
        *,
        max_rank: int | None = None,
        tolerance: float = 1e-6,
        max_derivative_order: int = 2,
        descriptor: str = "",
    ) -> ChebyshevTT:
        """Build a TT interpolant directly from a precomputed dense tensor.

        Skips TT-Cross — runs TT-SVD compression on the supplied dense
        tensor of function values at the Chebyshev grid.

        Parameters
        ----------
        values : array_like
            Values at the Chebyshev grid returned by ``nodes()``, with one
            axis per dimension. The shape gives the node counts.
        domain : list[tuple[float, float]] | Domain
        max_rank : int or None
            Maximum TT rank.  ``None`` uses the largest node count, but at least 10.
        tolerance : float
            TT-SVD singular-value truncation tolerance.
        max_derivative_order : int
        descriptor : str

        Returns
        -------
        ChebyshevTT
            Function-less interpolant (``function=None``).  Equivalent to a
            ``build()`` (``method='svd'``) round-trip up to TT-SVD
            precision.

        Raises
        ------
        ValueError
            If ``values`` does not have one axis per dimension, or contains
            non-finite values.

        Warns
        -----
        RuntimeWarning
            If ``max_rank`` is too small for ``tolerance``.
        """
        values, domain, n_nodes = _own_values(values, domain)
        if max_rank is None:
            max_rank = max(10, *n_nodes)
        _check_truncation(max_rank, tolerance)

        # TT-SVD on the value-space tensor
        value_cores, capped = _tt_svd_from_tensor(values, max_rank=max_rank, tol=tolerance)
        if capped:
            warnings.warn(_cap_warning(max_rank, tolerance), RuntimeWarning, stacklevel=2)
        # Convert each value-core to coefficient-core (DCT-II)
        coeff_cores = [_value_core_to_coeff_core(c) for c in value_cores]

        # Factory bypass — skip __init__ / build()
        obj = cls.__new__(cls)
        obj.function = None
        obj.domain = domain
        obj.n_nodes = n_nodes
        obj.max_rank = max_rank
        obj.tolerance = tolerance
        obj.max_sweeps = 10
        obj.max_derivative_order = max_derivative_order
        obj.descriptor = descriptor
        obj.method = "svd"
        obj._coeff_cores = coeff_cores
        obj.built = True
        obj._build_time = 0.0
        obj._total_build_evals = 0
        obj._cached_error_estimate = None
        obj._dim_order = list(range(len(domain)))
        return obj

    @classmethod
    def with_auto_order(
        cls,
        function: Callable,
        domain: DomainLike,
        n_nodes: NodesLike,
        *,
        max_rank: int = 10,
        tolerance: float = 1e-6,
        max_sweeps: int = 10,
        n_trials: int = 5,
        seed: int | None = 0,
        check_points: ArrayLike | None = None,
        vectorized: bool = False,
    ) -> ChebyshevTT:
        """Build a TT, looking for a dimension order that needs smaller ranks.

        TT ranks depend on the order of the dimensions: inputs that interact
        should sit next to each other. This builds the given order, searches for
        a better one on the finished model, and builds the best order it finds.

        The result is the build that met ``tolerance`` with the smaller ranks. If
        neither met it, the one with the smaller residual is returned, with a
        ``RuntimeWarning``.

        The result takes points in the caller's order. ``dim_order`` holds
        the order that was chosen.

        Parameters
        ----------
        function : callable
            Function ``f(point) -> float`` in the *original* dimension
            order (i.e., ``point[0]`` is the first user dimension, etc.).
        domain : list of (float, float)
            Bounds for each dimension in the original order.
        n_nodes : list of int
            Node counts per dimension in the original order.
        max_rank : int, optional
            Maximum TT rank. Default is 10.
        tolerance : float, optional
            Convergence tolerance. Default is 1e-6.
        max_sweeps : int, optional
            Maximum TT-Cross sweeps. Default is 10.
        n_trials : int, optional
            Maximum number of passes over the dimensions. The search stops earlier
            when a pass finds nothing better. 0 keeps the given order. Default is 5.
        seed : int or None, optional
            Random seed for the builds. See ``build()``.
        check_points : array_like of shape (N, num_dimensions), optional
            Points that every build must fit, in the original dimension order.
            See ``build()``.
        vectorized : bool, optional
            Whether ``function`` takes an array of points, as in the constructor.

        Returns
        -------
        ChebyshevTT

        Notes
        -----
        The search does not call ``function``. There are two full builds at most. When
        the given order misses ``tolerance``, there is also one with at most four nodes
        per dimension and a higher rank limit. ``total_build_evals`` counts the calls
        of all these builds.
        """
        domain, n_nodes = _own_grid(domain, n_nodes)
        calls = 0

        def build(order, counts=n_nodes, rank=max_rank):
            nonlocal calls
            tt = cls(
                function, domain, counts,
                max_rank=rank, tolerance=tolerance, max_sweeps=max_sweeps,
                vectorized=vectorized,
            )
            tt._dim_order = list(order)
            warning = tt._build(verbose=False, seed=seed, check_points=check_points)
            calls += tt._total_build_evals
            return tt, warning

        def quality(result):
            tt, _ = result
            if tt.cross_diagnostics.stop_reason == "tolerance":
                return 0, sum(tt.tt_ranks)
            return 1, _residual(tt.cross_diagnostics)

        given = list(range(len(domain)))
        best = build(given)
        if n_trials > 0 and len(domain) > 2:
            model, _ = best
            if model.cross_diagnostics.stop_reason != "tolerance":
                # Its ranks are not reliable, so search a coarser model with more room.
                model, _ = build(given, [min(n, 4) for n in n_nodes], 4 * max_rank)
            order = _sift(model, n_trials)
            if order != given:
                best = min(best, build(order), key=quality)
        tt, warning = best
        tt._total_build_evals = calls
        if warning:
            warnings.warn(warning, RuntimeWarning, stacklevel=2)
        return tt

    @staticmethod
    def nodes(domain: DomainLike, n_nodes: NodesLike) -> dict:
        """Return the Chebyshev grid for the given configuration without
        evaluating any function.

        Parameters
        ----------
        domain : list[tuple[float, float]] | Domain
        n_nodes : list[int] | Ns

        Returns
        -------
        dict
            ``{"nodes_per_dim": [np.ndarray of shape (n_d,) for each dim d]}``.
            Unlike ``ChebyshevApproximation.nodes()``, there is no ``full_grid`` or ``shape``.
        """
        from pychebyshev._extrude_slice import _make_nodes_for_dim

        domain, n_nodes = _own_grid(domain, n_nodes)
        nodes_per_dim = [
            _make_nodes_for_dim(lo, hi, n) for (lo, hi), n in zip(domain, n_nodes, strict=True)
        ]
        return {"nodes_per_dim": nodes_per_dim}

    @staticmethod
    def is_dimensionality_allowed(num_dimensions: int) -> bool:
        """Return whether this interpolant class supports the given number of
        dimensions. Returns True for any ``num_dimensions >= 1``. Provided as
        a hook for future per-class capability caps."""
        return isinstance(num_dimensions, int) and num_dimensions >= 1

    def save(self, path: str | os.PathLike) -> None:
        """Save the built TT interpolant to a file.

        The original function is **not** saved -- only the numerical
        data needed for evaluation. The saved file can be loaded with
        ``load()`` without access to the original function.

        Parameters
        ----------
        path : str or path-like
            Destination file path.

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        """
        self._check_built()
        from pychebyshev import _binary

        _binary.write_file(path, _binary.write_pickle, self)

    @classmethod
    def load(cls, path: str | os.PathLike) -> ChebyshevTT:
        """Load a previously saved TT interpolant from a file.

        The loaded object can evaluate immediately; no rebuild is needed.
        The ``function`` attribute will be ``None``. Assign a new function
        before calling ``build()`` again if a rebuild is desired.

        Parameters
        ----------
        path : str or path-like
            Path to the saved file.

        Returns
        -------
        ChebyshevTT
            The restored TT interpolant.

        Raises
        ------
        ValueError
            If the file is a pickle from version 0.21.1 or older.

        Warns
        -----
        UserWarning
            If the file was saved with a different PyChebyshev version.

        **Only load files you trust.** This method uses ``pickle``, which can run
        arbitrary code while loading.
        """
        with open(os.fspath(path), "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(
                f"Expected a {cls.__name__} instance, got {type(obj).__name__}"
            )
        return obj

    # ------------------------------------------------------------------
    # Printing
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"ChebyshevTT("
            f"dims={self.num_dimensions}, "
            f"nodes={self.n_nodes}, "
            f"max_rank={self.max_rank}, "
            f"built={self.built})"
        )

    def __str__(self) -> str:
        status = "built" if self.built else "not built"
        full_tensor_size = self.get_num_evaluation_points()

        # Truncate display for high-dimensional objects (>6 dims)
        max_display = 6
        if self.num_dimensions > max_display:
            nodes_str = (
                "[" + ", ".join(str(n) for n in self.n_nodes[:max_display])
                + ", ...]"
            )
            domain_str = (
                " x ".join(
                    f"[{lo}, {hi}]"
                    for lo, hi in self.domain[:max_display]
                )
                + " x ..."
            )
        else:
            nodes_str = str(self.n_nodes)
            domain_str = " x ".join(
                f"[{lo}, {hi}]" for lo, hi in self.domain
            )

        lines = [
            self._heading(f"{self.num_dimensions}D, {status}"),
            f"  Nodes:       {nodes_str}",
        ]

        if self.built:
            tt_storage = sum(c.size for c in self._coeff_cores)
            lines.append(f"  TT ranks:    {self.tt_ranks}")
            lines.append(
                f"  Compression: {full_tensor_size:,} -> "
                f"{tt_storage:,} elements "
                f"({full_tensor_size / tt_storage:.1f}x)"
            )
            lines.append(
                f"  Build:       {self._build_time:.3f}s "
                f"({self._total_build_evals:,} function evals)"
            )
            lines.append(f"  Domain:      {domain_str}")
            lines.append(f"  Error est:   {self.error_estimate():.2e}")
        else:
            lines.append(f"  Domain:      {domain_str}")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Algebra: __add__, __sub__, __neg__
    # ------------------------------------------------------------------

    def _check_compatible_tt(self, other) -> None:
        """Validate that two TTs can be combined algebraically."""
        if not isinstance(other, ChebyshevTT):
            raise TypeError(
                f"unsupported operand type for ChebyshevTT: "
                f"{type(other).__name__}"
            )
        self._check_built()
        other._check_built()
        if self.num_dimensions != other.num_dimensions:
            raise ValueError(
                f"num_dimensions mismatch: "
                f"{self.num_dimensions} vs {other.num_dimensions}"
            )
        # Binary algebra requires both operands to share the same dim_order.
        # Use ``self.reorder(other.dim_order)`` (or vice versa) to align.
        if self._dim_order != other._dim_order:
            raise ValueError(
                f"TT dim_order mismatch: {self._dim_order} vs {other._dim_order}. "
                "Call other = other.reorder(self.dim_order) (or self = "
                "self.reorder(other.dim_order)) to align before adding/subtracting."
            )
        if list(self.n_nodes) != list(other.n_nodes):
            raise ValueError(
                f"n_nodes mismatch: {self.n_nodes} vs {other.n_nodes}"
            )
        if not _same_domain(self.domain, other.domain):
            raise ValueError(
                f"domain mismatch: {self.domain} vs {other.domain}"
            )

    def __add__(self, other: ChebyshevTT) -> ChebyshevTT:
        """Sum two TTs via block-diagonal core stacking + TT-SVD rounding.

        Block-diagonal stacking gives an exact TT representation of the sum,
        but with combined ranks ``r_a + r_b``. The result is then rounded to
        ``max(self.max_rank, other.max_rank)`` via TT-SVD recompression.
        Singular values below 1e-12 of the largest are dropped, so a term
        about 1e12 times smaller than the other can be lost.
        """
        from pychebyshev._algebra import _tt_add_cores, _tt_round_cores

        self._check_compatible_tt(other)

        stacked = _tt_add_cores(self._coeff_cores, other._coeff_cores)
        target_rank = max(self.max_rank, other.max_rank)
        rounded = _tt_round_cores(stacked, max_rank=target_rank)

        obj = self.__class__.__new__(self.__class__)
        obj.function = None
        obj.domain = [list(b) for b in self.domain]
        obj.n_nodes = list(self.n_nodes)
        obj.max_rank = target_rank
        obj.tolerance = self.tolerance
        obj.max_sweeps = self.max_sweeps
        obj.max_derivative_order = self.max_derivative_order
        obj.method = self.method
        obj._coeff_cores = rounded
        obj.built = True
        obj._build_time = 0.0
        obj._total_build_evals = 0
        obj._cached_error_estimate = None
        obj._dim_order = list(self._dim_order)
        return obj

    def __neg__(self) -> ChebyshevTT:
        """Return the negation of this TT (scale one core by -1)."""
        self._check_built()
        new_cores = [c.copy() for c in self._coeff_cores]
        new_cores[0] = -new_cores[0]

        obj = self.__class__.__new__(self.__class__)
        obj.function = None
        obj.domain = [list(b) for b in self.domain]
        obj.n_nodes = list(self.n_nodes)
        obj.max_rank = self.max_rank
        obj.tolerance = self.tolerance
        obj.max_sweeps = self.max_sweeps
        obj.max_derivative_order = self.max_derivative_order
        obj.method = self.method
        obj._coeff_cores = new_cores
        obj.built = True
        obj._build_time = 0.0
        obj._total_build_evals = 0
        obj._cached_error_estimate = None
        obj._dim_order = list(self._dim_order)
        return obj

    def __sub__(self, other: ChebyshevTT) -> ChebyshevTT:
        """Difference of two TTs: ``self + (-other)``."""
        return self + (-other)

    def __mul__(self, scalar) -> ChebyshevTT:
        """Scale this TT by a scalar (leftmost core is multiplied)."""
        from pychebyshev._algebra import _is_scalar

        if not _is_scalar(scalar):
            raise TypeError(
                f"ChebyshevTT * {type(scalar).__name__} is not supported "
                "(only scalar multiplication is defined for TT)"
            )
        self._check_built()
        s = float(scalar)
        new_cores = [c.copy() for c in self._coeff_cores]
        new_cores[0] = new_cores[0] * s

        obj = self.__class__.__new__(self.__class__)
        obj.function = None
        obj.domain = [list(b) for b in self.domain]
        obj.n_nodes = list(self.n_nodes)
        obj.max_rank = self.max_rank
        obj.tolerance = self.tolerance
        obj.max_sweeps = self.max_sweeps
        obj.max_derivative_order = self.max_derivative_order
        obj.method = self.method
        obj._coeff_cores = new_cores
        obj.built = True
        obj._build_time = 0.0
        obj._total_build_evals = 0
        obj._cached_error_estimate = None
        obj._dim_order = list(self._dim_order)
        return obj

    def __rmul__(self, scalar) -> ChebyshevTT:
        """Support ``scalar * tt`` (commutative scalar multiplication)."""
        return self.__mul__(scalar)

    def __truediv__(self, scalar) -> ChebyshevTT:
        """Divide this TT by a scalar: equivalent to ``self * (1/scalar)``."""
        from pychebyshev._algebra import _is_scalar

        if not _is_scalar(scalar):
            raise TypeError(
                f"ChebyshevTT / {type(scalar).__name__} is not supported"
            )
        if float(scalar) == 0.0:
            raise ZeroDivisionError("division by zero")
        return self.__mul__(1.0 / float(scalar))

    def _become(self, result: ChebyshevTT) -> ChebyshevTT:
        """Take over the cores of ``result``, which has the same grid and axis order."""
        self._coeff_cores = result._coeff_cores
        self.max_rank = result.max_rank
        self._cached_error_estimate = None
        self.cross_diagnostics = None  # It describes the fit of the old cores.
        return self

    def __iadd__(self, other) -> ChebyshevTT:
        """Add ``other`` to this TT in place."""
        return self._become(self + other)

    def __isub__(self, other) -> ChebyshevTT:
        """Subtract ``other`` from this TT in place."""
        return self._become(self - other)

    def __imul__(self, scalar) -> ChebyshevTT:
        """Scale this TT in place."""
        return self._become(self * scalar)

    def __itruediv__(self, scalar) -> ChebyshevTT:
        """Divide this TT by a scalar in place."""
        return self._become(self / scalar)

    def plot_1d(self, ax=None, n_points=200, fixed=None):
        """Plot the 1-D slice of this interpolant.

        Requires the optional ``pychebyshev[viz]`` dependency group.

        Parameters
        ----------
        ax : matplotlib.axes.Axes | None
            Pre-existing axes (creates a new figure if None).
        n_points : int
            Number of sample points along the free dim.
        fixed : dict[int, float] | None
            Map of dim → value to constrain other dims, leaving exactly one free.

        Returns
        -------
        matplotlib.axes.Axes
        """
        from pychebyshev._viz import _plot_1d_impl
        return _plot_1d_impl(self, ax=ax, n_points=n_points, fixed=fixed)

    def plot_2d_surface(self, ax=None, n_points=50, fixed=None):
        """Plot a 3-D surface for the 2-D slice. Requires matplotlib."""
        from pychebyshev._viz import _plot_2d_surface_impl
        return _plot_2d_surface_impl(self, ax=ax, n_points=n_points, fixed=fixed)

    def plot_2d_contour(self, ax=None, n_points=50, n_levels=20, fixed=None):
        """Plot a filled-contour 2-D slice. Requires matplotlib."""
        from pychebyshev._viz import _plot_2d_contour_impl
        return _plot_2d_contour_impl(
            self, ax=ax, n_points=n_points, n_levels=n_levels, fixed=fixed
        )
