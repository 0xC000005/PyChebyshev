"""Chebyshev interpolation in Tensor Train (TT) format.

Implements TT-Cross approximation for building Chebyshev interpolants
of high-dimensional functions from O(d * n * r^2) function evaluations
instead of O(n^d). Evaluation uses vectorized TT inner products via
numpy einsum.

References
----------
- Oseledets & Tyrtyshnikov (2010), "TT-cross approximation for
  multidimensional arrays", Linear Algebra and its Applications
- Oseledets (2011), "Tensor-Train Decomposition", SIAM J. Sci. Comput.
- Ruiz & Zeron (2021), "Machine Learning for Risk Calculations",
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
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from numpy.polynomial.chebyshev import chebpts1
from scipy.fft import dct, idct

from pychebyshev._algebra import _same_domain
from pychebyshev._progress import _maybe_progress

# ======================================================================
# Module-level helpers
# ======================================================================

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
    # A^T has shape (r, m). Column pivoting selects the m columns of A^T
    # (= rows of A) that are most linearly independent — a good starting
    # set for iterative refinement.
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
) -> tuple[list[np.ndarray], int, CrossDiagnostics]:
    """Build TT cores from a callable via alternating TT-Cross.

    Uses the DMRG-style cross approximation algorithm with maxvol pivot
    selection (Oseledets & Tyrtyshnikov 2010). The algorithm alternates
    left-to-right and right-to-left sweeps, building TT cores via cross
    interpolation and refining the index sets via maxvol.

    Optimizations over a naive implementation
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    **Eval caching** (10x fewer evaluations):
        Function evaluations are cached in a dictionary keyed by the grid
        index tuple ``(i_0, i_1, ..., i_{d-1})``. Many grid points are
        visited multiple times across sweeps and between L→R / R→L passes.
        For 5D Black-Scholes with ``max_rank=15``, caching reduces unique
        evaluations from ~85,000 to ~7,400.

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
        Error is checked after the L→R half-sweep. If the TT already
        reproduces the function within ``tolerance``, the R→L sweep is
        skipped entirely. For separable functions, this means convergence
        in a single L→R pass.

    **Best-cores tracking** (robust to oscillation):
        TT-Cross error can oscillate between L→R and R→L sweeps. The
        algorithm keeps a copy of the best cores (lowest test error) seen
        across all convergence checks, and returns those when stopping.
        Stops after 3 checks without ≥10% improvement if the best error is below 0.001.

    Parameters
    ----------
    func : callable
        Function f(point, data) -> float where point is a list of floats.
    grids : list of 1D ndarray
        Chebyshev nodes per dimension, in the original domain.
    max_rank : int
        Maximum TT rank.
    tol : float
        Convergence tolerance on fixed grid points.
    max_sweeps : int
        Maximum number of full (L→R + R→L) sweeps.
    verbose : bool
        Print convergence info.
    seed : int or None
        Random seed for reproducibility of index initialization and
        convergence test points.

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
    # This is the single largest optimization: for 5D BS with max_rank=15,
    # caching reduces evaluations from ~85K to ~7.4K.
    _cache: dict[tuple, float] = {}

    def _eval_func(grid_indices):
        """Evaluate func at grid point, using cache to avoid redundant calls."""
        key = tuple(int(grid_indices[dim]) for dim in range(d))
        if key not in _cache:
            point = [float(grids[dim][key[dim]]) for dim in range(d)]
            _cache[key] = func(point, None)
        return _cache[key]

    def _eval_tt(cores, grid_indices):
        """Evaluate TT at grid indices via chain of matrix multiplications."""
        v = np.ones((1, 1))
        for dim in range(d):
            v = v @ cores[dim][:, grid_indices[dim], :]
        return v[0, 0]

    # A fixed cutoff can erase modes above a tighter residual target.
    rank_cutoff = min(1e-12, tol)

    # --- Per-mode rank caps ---
    # At bond k (between dims k-1 and k), the theoretical maximum TT rank
    # equals the rank of the k-th unfolding matrix, which is bounded by
    # min(prod(n[:k]), prod(n[k:])). For 5D with n=11, the boundary bonds
    # can have rank at most 11 (not 14641), so setting max_rank > 11 has
    # no effect.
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
    if math.prod(n) <= 64:
        selection = list(np.ndindex(*n))
        verification = []
    else:
        points = {}
        while len(points) < 64:
            points[tuple(rng.integers(n))] = None
        selection, verification = list(points)[:32], list(points)[32:]

    def _check_error(candidate, points):
        exact = [_eval_func(p) for p in points]
        residual = [abs(_eval_tt(candidate, p) - y) for p, y in zip(points, exact, strict=True)]
        error = math.hypot(*residual) / (math.hypot(*exact) or 1.0)
        return error, points[int(np.argmax(residual))]

    best_error = math.inf
    best_cores = None
    stale_checks = 0
    reason = "sweep_limit"

    def consider(candidate, error):
        nonlocal best_error, best_cores, stale_checks, reason
        # The 10% threshold controls patience only. Keep every improvement.
        stale_checks = 0 if error < 0.9 * best_error else stale_checks + 1
        if best_cores is None or error < best_error:
            best_error = error
            best_cores = [c.copy() for c in candidate]
        if best_error < tol:
            reason = "tolerance"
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
            C = np.empty((rl * nk, rr))
            for a in range(rl):
                for i in range(nk):
                    for b in range(rr):
                        idx = list(left[a]) + [i] + list(right[b])
                        C[a * nk + i, b] = _eval_func(idx)

            # Step 2: SVD-based adaptive rank selection.
            # Decompose C = U @ diag(S) @ Vt. Keep singular values above
            # min(1e-12, tol) * sigma_max.
            # The effective rank is further capped by per-mode bounds.
            U, S, Vt = np.linalg.svd(C, full_matrices=False)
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
        k = d - 1
        left = J_left[k]
        rl = left.shape[0]
        nk = n[k]
        C_last = np.empty((rl, nk))
        for a in range(rl):
            for i in range(nk):
                idx = list(left[a]) + [i]
                C_last[a, i] = _eval_func(idx)
        cores[d - 1] = C_last[:, :, np.newaxis]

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
            C = np.empty((rl, nk * rr))
            for a in range(rl):
                for i in range(nk):
                    for b in range(rr):
                        idx = list(left[a]) + [i] + list(right[b])
                        C[a, i * rr + b] = _eval_func(idx)

            # Transpose to get shape (nk * rr, rl), then SVD.
            # Working with C^T lets us apply maxvol to the (node, right)
            # index space, selecting which right multi-indices to keep.
            Ct = C.T
            U, S, Vt = np.linalg.svd(Ct, full_matrices=False)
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
        right = J_right[0]
        rr = right.shape[0]
        nk = n[0]
        C_first = np.empty((nk, rr))
        for i in range(nk):
            for b in range(rr):
                idx = [i] + list(right[b])
                C_first[i, b] = _eval_func(idx)
        cores[0] = C_first[np.newaxis, :, :]  # (1, n_0, rr)

        # ============================================================
        # Full convergence check after R→L
        # ============================================================
        rel_error, worst = _check_error(cores, selection)

        if verbose:
            print(f"    Sweep {sweep + 1} R->L: rel error = {rel_error:.2e}, "
                  f"unique evals = {len(_cache):,}")

        if consider(cores, rel_error):
            break

        # A deficient cross can only shrink on subsequent SVDs. Give the
        # next sweep one extra column from the largest observed residual.
        if sweep + 1 < max_sweeps:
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
) -> tuple[list[np.ndarray], int]:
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
        Function f(point, data) -> float.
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
    """
    d = len(grids)
    n = [len(g) for g in grids]
    full_size = math.prod(n)

    if verbose:
        print(f"  Building full tensor ({full_size:,} evaluations)...")

    # Build full tensor
    T = np.empty(n)
    total_evals = 0
    for idx in np.ndindex(*n):
        point = [float(grids[dim][idx[dim]]) for dim in range(d)]
        T[idx] = func(point, None)
        total_evals += 1

    # Sequential SVD decomposition
    cores = []
    C = T  # will be reshaped progressively
    r_prev = 1

    for k in range(d - 1):
        C = C.reshape(r_prev * n[k], -1)
        U, S, Vt = np.linalg.svd(C, full_matrices=False)

        # Determine rank: cap at max_rank, drop near-zero singular values
        rank = min(max_rank, len(S))
        if S[0] > 0:
            # Keep singular values above tol * sigma_max
            effective = np.sum(S > tol * S[0])
            rank = max(1, min(rank, int(effective)))

        U = U[:, :rank]
        S = S[:rank]
        Vt = Vt[:rank, :]

        cores.append(U.reshape(r_prev, n[k], rank))
        C = np.diag(S) @ Vt
        r_prev = rank

    # Last core
    cores.append(C.reshape(r_prev, n[d - 1], 1))

    if verbose:
        ranks = [1] + [c.shape[2] for c in cores]
        print(f"  TT-SVD ranks: {ranks}")

    return cores, total_evals


def _tt_svd_from_tensor(
    tensor: np.ndarray,
    max_rank: int,
    tol: float,
) -> list[np.ndarray]:
    """TT-SVD decomposition of a precomputed dense tensor.

    Same sequential SVD algorithm as :func:`_tt_svd` but accepts a
    pre-built tensor directly instead of evaluating a function on a grid.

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
    """
    n = list(tensor.shape)
    d = len(n)

    cores = []
    C = tensor.astype(np.float64)
    r_prev = 1

    for k in range(d - 1):
        C = C.reshape(r_prev * n[k], -1)
        U, S, Vt = np.linalg.svd(C, full_matrices=False)

        # Determine rank: cap at max_rank, drop near-zero singular values
        rank = min(max_rank, len(S))
        if S[0] > 0:
            effective = int(np.sum(S > tol * S[0]))
            rank = max(1, min(rank, effective))

        U = U[:, :rank]
        S = S[:rank]
        Vt = Vt[:rank, :]

        cores.append(U.reshape(r_prev, n[k], rank))
        C = np.diag(S) @ Vt
        r_prev = rank

    # Last core
    cores.append(C.reshape(r_prev, n[d - 1], 1))
    return cores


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
    r_prev_prev, n_prev, _ = core_k_minus_1.shape
    new_core_k_minus_1 = np.einsum("ipk,kj->ipj", core_k_minus_1, L)
    return new_core_k_minus_1, new_core_k


def _relative_difference(current, reference):
    """Relative Frobenius change without squaring unscaled entries."""
    difference = np.hypot.reduce((current - reference).ravel())
    norm = np.hypot.reduce(reference.ravel())
    if norm == 0:
        return 0.0 if difference == 0 else math.inf
    return float(difference / norm)


def _als_fixed_rank_sweeps(
    cores: list[np.ndarray],
    evals_at: Callable[[tuple[int, ...]], float],
    n_nodes: list[int],
    tolerance: float,
    max_iter: int,
    verbose: bool = False,
) -> list[np.ndarray]:
    """Alternating LS sweeps at fixed TT rank.

    At each core position k, hold all other cores fixed and solve a linear
    least-squares problem for the coefficients of core k against the target
    function values on the Chebyshev grid. Sweep left-to-right then
    right-to-left; repeat up to ``max_iter`` outer iterations or until
    tolerance reached.

    Parameters
    ----------
    cores : list of np.ndarray
        Initial TT cores, shapes ``(r_k, n_k, r_{k+1})`` with ``r_0 = r_d = 1``.
    evals_at : callable
        ``evals_at((i_0, i_1, ..., i_{d-1}))`` returns the target function's
        value at grid index tuple. May cache internally.
    n_nodes : list of int
        Grid size per dimension.
    tolerance : float
        Stop when ``||T_new - T_old||_F / ||T_old||_F < tolerance``.
    max_iter : int
        Maximum outer iterations (one outer iter = L->R sweep + R->L sweep).
    verbose : bool
        Print per-sweep residuals.

    Returns
    -------
    list of np.ndarray
        Refined cores, mutating the input list.

    Notes
    -----
    Reference: Holtz, Rohwedder, Schneider (2012),
    "The Alternating Linear Scheme for Tensor Optimization in the
    Tensor Train Format," *SIAM J. Sci. Comput.* 34(2), A683-A713.

    This implementation uses the dense LS formulation: at position k,
    we build design matrix ``A`` of shape
    ``(prod(n_nodes), r_k * n_k * r_{k+1})`` and solve
    ``A @ vec(C_k) = b`` via ``np.linalg.lstsq``. For small-to-moderate
    problems (grid size up to ~1e5) this is direct and robust.
    """
    d = len(cores)
    total_points = math.prod(map(int, n_nodes))
    # Precompute b (grid values in C-order index) once per call.
    b = np.empty(total_points, dtype=float)
    multi_indices = list(np.ndindex(*n_nodes))
    for flat, idx in enumerate(multi_indices):
        b[flat] = evals_at(idx)

    def reconstruct(cores_list):
        T = cores_list[0]
        for c in cores_list[1:]:
            T = np.einsum("...i,ijk->...jk", T, c)
        return T.squeeze(axis=0).squeeze(axis=-1)  # (n_0, n_1, ..., n_{d-1})

    if max_iter <= 0:
        return cores
    # Scale the common right-hand side once for all local solves.
    scale = float(np.max(np.abs(b))) or 1.0
    b /= scale
    prev_T = reconstruct(cores)
    for outer in range(max_iter):
        for direction in ("left_to_right", "right_to_left"):
            order = range(d) if direction == "left_to_right" else range(d - 1, -1, -1)
            for k in order:
                # Canonicalize around k: cores [0..k-1] left-orth, [k+1..d-1] right-orth.
                # This is standard ALS and ensures the LS system is well-conditioned.
                # Brute-force re-canonicalize each step to keep the code simple;
                # amortized over a sweep this is O(d^2) QRs instead of O(d) but
                # correctness is the priority.
                for j in range(k):
                    cores[j], cores[j + 1] = _orth_left_core(cores[j], cores[j + 1])
                for j in range(d - 1, k, -1):
                    cores[j - 1], cores[j] = _orth_right_core(cores[j - 1], cores[j])

                r_left, n_k, r_right = cores[k].shape
                # Build design matrix A for the LS system A @ vec(C_k) = b.
                # At flat grid index (i_0, ..., i_{d-1}):
                # T[i] = (C_0[0, i_0] @ ... @ C_{k-1}[..., i_{k-1}])_alpha
                #        * C_k[alpha, i_k, beta]
                #        * (C_{k+1}[beta, i_{k+1}] @ ... @ C_{d-1}[..., i_{d-1}])
                # So A[flat, alpha*n_k*r_right + i_k*r_right + beta] =
                #    L_factor[flat, alpha] * delta(i_k, idx[k]) * R_factor[flat, beta]
                A = np.zeros((total_points, r_left * n_k * r_right), dtype=float)

                # Precompute left and right factor rows for each flat index.
                # L_factor: (total_points, r_left) -- product of cores [0..k-1]
                # R_factor: (total_points, r_right) -- product of cores [k+1..d-1]
                # Initialize with the boundary bond dimension 1 (r_0 = r_d = 1);
                # the iterated einsum then grows the middle dim to r_left / r_right.
                L_rows = np.ones((total_points, 1), dtype=float)
                for j in range(k):
                    Cj = cores[j]  # (rj, n_j, rj1)
                    idx_j = np.array([idx[j] for idx in multi_indices])  # (total_points,)
                    # L_rows @= Cj[:, idx_j, :] slice per-row
                    # New shape: (total_points, rj1)
                    slices = Cj[:, idx_j, :]  # (rj, total_points, rj1)
                    slices = np.transpose(slices, (1, 0, 2))  # (total_points, rj, rj1)
                    L_rows = np.einsum("pa,pab->pb", L_rows, slices)

                R_rows = np.ones((total_points, 1), dtype=float)
                for j in range(d - 1, k, -1):
                    Cj = cores[j]
                    idx_j = np.array([idx[j] for idx in multi_indices])
                    slices = Cj[:, idx_j, :]
                    slices = np.transpose(slices, (1, 0, 2))  # (total_points, rj, rj1)
                    R_rows = np.einsum("pab,pb->pa", slices, R_rows)

                i_k_arr = np.array([idx[k] for idx in multi_indices])
                for flat in range(total_points):
                    alpha_range = np.arange(r_left)
                    beta_range = np.arange(r_right)
                    # Fill the r_left * r_right entries for i_k = i_k_arr[flat]
                    col_base = i_k_arr[flat] * r_right
                    for alpha in alpha_range:
                        row_offset = alpha * n_k * r_right + col_base
                        A[flat, row_offset:row_offset + r_right] = (
                            L_rows[flat, alpha] * R_rows[flat]
                        )

                # Solve LS: A @ c = b
                c_vec, *_ = np.linalg.lstsq(A, b, rcond=None)
                cores[k] = c_vec.reshape(r_left, n_k, r_right)

        # Check convergence via reconstruction norm
        T_new = reconstruct(cores) * scale
        rel_change = _relative_difference(T_new, prev_T)
        if verbose:
            print(f"  ALS iter {outer + 1}: rel_change = {rel_change:.3e}")
        if rel_change < tolerance:
            break
        prev_T = T_new

    # The reverse sweep leaves the amplitude in the first core.
    cores[0] *= scale
    return cores


def _tt_als(
    function,
    grids: list[np.ndarray],
    max_rank: int,
    tol: float,
    random_state: int | None,
    verbose: bool = False,
) -> tuple[list[np.ndarray], int]:
    """Rank-adaptive ALS build.

    Returns VALUE cores at the provided grid points (same convention as
    ``_tt_cross`` and ``_tt_svd``). The caller (``build()``) converts them
    to coefficient cores via DCT-II.

    Parameters mirror ``_tt_cross`` — in particular ``grids`` is a list of
    1-D arrays of Chebyshev Type I nodes already scaled to the user's
    domain. Produced by ``build()`` and passed in unchanged.

    Starts at rank 1 and increments rank by 1 per outer iteration until
    the grid residual
    ``||reconstruct(cores) - target_tensor||_F / ||target_tensor||_F``
    falls below ``tol`` or ``rank`` reaches ``max_rank``.

    Parameters
    ----------
    function : callable
        ``function(point, data) -> float`` where ``point`` is a list of
        floats and ``data`` is arbitrary (passed as ``None``).
    grids : list of np.ndarray
        1-D Chebyshev Type I nodes per dimension, already scaled to
        the user's domain.
    max_rank : int
        Maximum TT rank cap.
    tol : float
        Target relative Frobenius residual on the full grid.
    random_state : int or None
        Seed for deterministic core initialization.
    verbose : bool
        If True, print per-rank residuals.

    Returns
    -------
    cores : list of np.ndarray
        Value cores at the grid points. Shape ``(r_{k-1}, n_k, r_k)``.
    n_evals : int
        Number of unique function evaluations (cache size).
    """
    rng = np.random.default_rng(random_state)
    d = len(grids)
    n_nodes = [len(g) for g in grids]

    # Eval cache by grid-index tuple (same pattern as _tt_cross).
    cache: dict[tuple, float] = {}

    def evals_at(idx: tuple) -> float:
        key = tuple(int(i) for i in idx)
        if key not in cache:
            pt = [float(grids[k][key[k]]) for k in range(d)]
            # Match the (point, data) convention used by _tt_cross/_tt_svd.
            cache[key] = function(pt, None)
        return cache[key]

    # Precompute target tensor once (full grid). For d=5, n=8 uniformly:
    # 32K floats ≈ 256 KB. Feasible for small/moderate problems.
    target = np.empty(n_nodes, dtype=float)
    for idx in np.ndindex(*n_nodes):
        target[idx] = evals_at(idx)

    def make_cores(rank: int) -> list[np.ndarray]:
        shapes = []
        for k in range(d):
            r_left = 1 if k == 0 else rank
            r_right = 1 if k == d - 1 else rank
            shapes.append((r_left, n_nodes[k], r_right))
        return [rng.standard_normal(s) for s in shapes]

    def reconstruct(cores_list: list[np.ndarray]) -> np.ndarray:
        T = cores_list[0]
        for c in cores_list[1:]:
            T = np.einsum("...i,ijk->...jk", T, c)
        return T.squeeze(axis=0).squeeze(axis=-1)

    def grid_residual(cores_list: list[np.ndarray]) -> float:
        T = reconstruct(cores_list)
        return _relative_difference(T, target)

    rank = 1
    cores = make_cores(rank)
    while True:
        # Inner loop measures relative change between ALS sweeps; outer loop
        # measures grid residual vs. target tensor -- two different quantities.
        # The 0.1 factor tightens inner convergence so the outer check isn't
        # starved; max_iter=5 caps inner work because rank growth, not more
        # sweeps, handles residuals the current rank can't reach.
        cores = _als_fixed_rank_sweeps(
            cores, evals_at, n_nodes=list(n_nodes),
            tolerance=tol * 0.1, max_iter=5, verbose=verbose,
        )
        err = grid_residual(cores)
        if verbose:
            print(f"[ALS] rank {rank}: grid_residual = {err:.3e} (target {tol:.1e})")
        if err < tol:
            break
        if rank >= max_rank:
            if verbose:
                print(f"[ALS] reached max_rank={max_rank} before tolerance")
            break
        rank += 1
        cores = make_cores(rank)

    return cores, len(cache)


# ======================================================================
# Value <-> Chebyshev coefficient core conversion
# ======================================================================

def _value_core_to_coeff_core(value_core: np.ndarray) -> np.ndarray:
    """Value core at Chebyshev Type I nodes -> coefficient core.

    Matches the inline transform originally in ``build()``. Extracted so
    ALS completion can re-apply it after refinement.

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
    """Inverse of :func:`_value_core_to_coeff_core`.

    Given a coefficient core, reconstruct values at the Chebyshev Type I
    nodes along ``axis=1``. Used by ``run_completion`` to pull the current
    TT cores back into value-space before ALS sweeps.

    Derivation: the forward transform (scipy ``norm='backward'``) is

        y = dct(x_rev, type=2, axis=1) / n
        y[0] /= 2

    scipy's default backward-normalised pair satisfies
    ``idct(dct(x, type=2), type=2) = x`` exactly, so inverting only requires
    undoing the two scalings the forward applied: double ``y[0]`` and
    multiply by ``n``. No additional ``2n`` factor is needed (the plan's
    earlier formula double-compensated, hence the ``/(2*n_k)`` was removed
    after verifying against the round-trip test).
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

class ChebyshevTT:
    """Chebyshev interpolation in Tensor Train format.

    For functions of 5+ dimensions where full tensor interpolation
    is infeasible. Uses TT-Cross to build from O(d * n * r^2) function
    evaluations instead of O(n^d), then evaluates via TT inner product.

    Parameters
    ----------
    function : callable
        Function to approximate. Signature: ``f(point, data) -> float``
        where ``point`` is a list of floats and ``data`` is arbitrary
        additional data (can be None).
    num_dimensions : int
        Number of input dimensions.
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

    Examples
    --------
    >>> import math
    >>> def f(x, _):
    ...     return math.sin(x[0]) + math.sin(x[1]) + math.sin(x[2])
    >>> tt = ChebyshevTT(f, 3, [[-1, 1], [-1, 1], [-1, 1]], [11, 11, 11])
    >>> tt.build(verbose=False)  # doctest: +SKIP
    >>> tt.eval([0.5, 0.3, 0.1])  # doctest: +SKIP
    0.8764...
    """

    cross_diagnostics: CrossDiagnostics | None = None

    def __init__(
        self,
        function: Callable,
        num_dimensions: int,
        domain: list[tuple[float, float]],
        n_nodes: list[int],
        max_rank: int = 10,
        tolerance: float = 1e-6,
        max_sweeps: int = 10,
        additional_data: object = None,
        *,
        max_derivative_order: int = 2,
    ):
        # Unwrap typed helpers (v0.16). Lazy import avoids circular dependency.
        from pychebyshev import Domain, Ns
        if isinstance(domain, Domain):
            domain = list(domain.bounds)
        if isinstance(n_nodes, Ns):
            n_nodes = list(n_nodes.counts)
        # Validate inputs
        if len(domain) != num_dimensions:
            raise ValueError(
                f"domain has {len(domain)} entries but num_dimensions={num_dimensions}"
            )
        if len(n_nodes) != num_dimensions:
            raise ValueError(
                f"n_nodes has {len(n_nodes)} entries but num_dimensions={num_dimensions}"
            )

        self.function = function
        self.num_dimensions = num_dimensions
        self.domain = domain
        self.n_nodes = n_nodes
        self.max_rank = max_rank
        self.tolerance = tolerance
        self.max_sweeps = max_sweeps
        self.max_derivative_order = max_derivative_order

        # Build-time state
        self._coeff_cores: list[np.ndarray] | None = None
        self._built: bool = False
        self.descriptor: str = ""
        self.additional_data = additional_data
        self._tt_ranks: list[int] | None = None
        self._build_time: float = 0.0
        self._total_build_evals: int = 0
        self._cached_error_estimate: float | None = None
        self.method: str | None = None
        # Dimension order: _dim_order[k] = original dim index stored at TT position k.
        # Identity by default; set by with_auto_order() for permuted builds.
        self._dim_order: list[int] = list(range(num_dimensions))

    def build(
        self,
        verbose: bool | int = True,
        seed: int | None = None,
        method: str = "cross",
    ) -> None:
        """Build TT approximation and convert to Chebyshev coefficient cores.

        The build process has three stages:

        1. **Generate Chebyshev grids.** Compute Type I Chebyshev nodes
           in each dimension, scaled to the specified domain.
        2. **Build value cores.** Either TT-Cross (evaluating at
           $O(d \\cdot n \\cdot r^2)$ strategically selected points),
           TT-SVD (evaluating the full $O(n^d)$ tensor, then decomposing
           via sequential SVD), or TT-ALS (rank-adaptive alternating
           least squares against the full Chebyshev-grid tensor).
        3. **Convert to coefficient cores.** Apply DCT-II along the node
           axis of each core to convert from function values at Chebyshev
           nodes to Chebyshev expansion coefficients. This enables
           evaluation at arbitrary (non-grid) points via the Chebyshev
           polynomial inner product.

        Inspect ``cross_diagnostics`` after a cross build. Only a stop reason
        of ``tolerance`` means the selected fit passed all grid checks.

        Parameters
        ----------
        verbose : bool or int, optional
            If True or 1, print build progress. If 2, also show a tqdm
            progress bar on the sweep loop (requires ``pychebyshev[viz]``).
            Default is True.
        seed : int or None, optional
            Random seed for initialization. Used by ``method='cross'`` to
            seed TT-Cross initialization and by ``method='als'`` to
            deterministically seed the initial cores. Ignored when
            ``method='svd'``.
        method : ``'cross'``, ``'svd'``, or ``'als'``, optional
            Build algorithm. ``'cross'`` (default) uses TT-Cross to
            evaluate the function at $O(d \\cdot n \\cdot r^2)$ strategically
            selected points. ``'svd'`` builds the full tensor and decomposes
            via truncated SVD -- only feasible for moderate dimensions
            ($d \\leq 6$) but useful for validation. ``'als'`` runs
            rank-adaptive alternating least squares: it starts at rank 1
            and grows the TT rank by $+1$ per outer iteration until the
            grid residual falls below ``tolerance`` or the rank reaches
            ``max_rank``. The residual is the relative Frobenius norm
            $\\|T_{\\text{als}} - T_{\\text{grid}}\\|_F / \\|T_{\\text{grid}}\\|_F$
            measured over the Chebyshev grid. Like ``'svd'``, ALS
            materializes a target tensor of $\\prod_k n_k$ floats, so it
            is feasible for typical grids; users with very large grids
            should prefer ``'cross'``.
        """
        if method not in ("cross", "svd", "als"):
            raise ValueError(
                f"method must be 'cross', 'svd', or 'als', got {method!r}"
            )
        if method != "cross":
            self._check_dense_size()
        self.method = method
        self.cross_diagnostics = None

        start = time.time()
        self._cached_error_estimate = None

        full_tensor_size = self.get_num_evaluation_points()
        if verbose:
            print(
                f"Building {self.num_dimensions}D ChebyshevTT "
                f"(max_rank={self.max_rank}, method={method!r})..."
            )
            print(f"  Full tensor would need {full_tensor_size:,} evaluations")

        # Step 1: Generate Chebyshev Type I nodes per dimension (in original domain)
        grids = []
        for d in range(self.num_dimensions):
            nodes_std = chebpts1(self.n_nodes[d])  # [-1, 1], ascending
            a, b = self.domain[d]
            nodes_scaled = 0.5 * (a + b) + 0.5 * (b - a) * nodes_std
            grids.append(np.sort(nodes_scaled))

        # Step 2: Build value cores
        # Wrap function so that additional_data is threaded through.
        _data = self.additional_data
        _raw_func = self.function

        def _func_with_data(point, _ignored_data):
            return _raw_func(point, _data)

        if method == "cross":
            if verbose:
                print("  Running TT-Cross...")
            value_cores, n_evals, self.cross_diagnostics = _tt_cross(
                _func_with_data,
                grids,
                max_rank=self.max_rank,
                tol=self.tolerance,
                max_sweeps=self.max_sweeps,
                verbose=verbose,
                seed=seed,
            )
        elif method == "svd":
            value_cores, n_evals = _tt_svd(
                _func_with_data,
                grids,
                max_rank=self.max_rank,
                tol=self.tolerance,
                verbose=verbose,
            )
        else:  # als
            if verbose:
                print("  Running TT-ALS...")
            value_cores, n_evals = _tt_als(
                _func_with_data,
                grids,
                max_rank=self.max_rank,
                tol=self.tolerance,
                random_state=seed,
                verbose=verbose,
            )
        self._total_build_evals = n_evals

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

        # Step 4: Extract TT ranks
        self._tt_ranks = [1]
        for core in self._coeff_cores:
            self._tt_ranks.append(core.shape[2])

        self._build_time = time.time() - start
        self._built = True

        if verbose:
            tt_storage = sum(c.size for c in self._coeff_cores)
            print(f"  Built in {self._build_time:.3f}s "
                  f"({n_evals:,} function evaluations)")
            print(f"  TT ranks: {self._tt_ranks}")
            print(f"  Compression: {full_tensor_size:,} -> {tt_storage:,} elements "
                  f"({full_tensor_size / tt_storage:.1f}x)")

    def _check_built(self) -> None:
        """Raise RuntimeError if build() has not been called."""
        if not self._built:
            raise RuntimeError("Call build() before using this method.")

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

    def orth_right(self, position: int) -> None:
        """Right-orthogonalize cores ``[position+1..d-1]`` in place.

        Mirror of :meth:`orth_left`. Each core ``C_k`` for ``k > position``,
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

    def run_completion(
        self,
        tolerance: float = 1e-8,
        max_iter: int = 50,
        verbose: bool = False,
    ) -> None:
        """Refine the TT at its current rank via ALS sweeps.

        Works on any built TT (from ``cross``, ``svd``, or ``als``). Rank
        does not grow; only per-core coefficients are refined.

        Requires ``self.function`` to be callable -- completion re-samples
        the grid to build the LS right-hand side. TTs loaded from pickle
        typically retain the function unless it was pickled without a
        closure; see Notes.

        Parameters
        ----------
        tolerance : float
            Stop when inner-sweep relative change falls below this value.
        max_iter : int
            Maximum number of outer sweeps.
        verbose : bool
            Print per-sweep residuals.

        Raises
        ------
        RuntimeError
            If the TT has not been built, or if ``self.function`` is None.

        Notes
        -----
        Completion evaluates ``self.function`` on the full tensor-product grid
        (``prod(n_nodes)`` points), which may dwarf the cost of a prior
        ``method='cross'`` build. The eval cache is rebuilt fresh, not reused
        from the original build.
        """
        self._check_built()
        if self.function is None:
            raise RuntimeError(
                "run_completion requires self.function to be callable; "
                "the TT was loaded from a source without the original function."
            )

        # Convert coeff cores back to value cores at Chebyshev Type I nodes.
        value_cores = [
            _coeff_core_to_value_core(c) for c in self._coeff_cores
        ]

        # Rebuild the grids that build() used (same construction as
        # tensor_train.py:1082-1087 inside build()).
        grids = []
        for k in range(self.num_dimensions):
            nodes_std = chebpts1(self.n_nodes[k])
            a, b = self.domain[k]
            nodes_scaled = 0.5 * (a + b) + 0.5 * (b - a) * nodes_std
            grids.append(np.sort(nodes_scaled))

        cache: dict[tuple, float] = {}

        def evals_at(idx: tuple) -> float:
            key = tuple(int(i) for i in idx)
            if key not in cache:
                pt = [float(grids[k][key[k]]) for k in range(self.num_dimensions)]
                # Match the (point, data) convention used by _tt_cross/_tt_svd/_tt_als.
                cache[key] = self.function(pt, self.additional_data)
            return cache[key]

        # Run fixed-rank ALS on the value cores.
        refined_value_cores = _als_fixed_rank_sweeps(
            value_cores, evals_at, n_nodes=list(self.n_nodes),
            tolerance=tolerance, max_iter=max_iter, verbose=verbose,
        )

        # Convert back to coefficient cores and store.
        self._coeff_cores = [
            _value_core_to_coeff_core(c) for c in refined_value_cores
        ]
        self._cached_error_estimate = None

    def inner_product(self, other: ChebyshevTT) -> float:
        """Frobenius inner product of the Chebyshev coefficient tensors of two TTs.

        Because ``_coeff_cores`` stores Chebyshev expansion coefficients
        (DCT-II applied during ``build()``), contracting the cores core-by-core
        yields $\\sum_{i_1,\\ldots,i_d} C_{\\text{self}}[i_1,\\ldots,i_d] \\,
        C_{\\text{other}}[i_1,\\ldots,i_d]$, where $C$ denotes the full
        coefficient tensor. The core-by-core contraction costs
        $O(d \\cdot n \\cdot r_s^2 \\cdot r_o^2)$ operations and
        $O(r_s \\cdot r_o)$ extra memory, where $r_s, r_o$ are the TT ranks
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
        if list(self._dim_order) != list(other._dim_order):
            raise ValueError(
                f"inner_product requires matching _dim_order: "
                f"{self._dim_order} vs {other._dim_order}. "
                f"Call other = other.reorder(self._dim_order) "
                f"(or self = self.reorder(other._dim_order)) to align "
                f"before computing inner_product."
            )

        M = np.array([[1.0]])  # (r_self_0, r_other_0) = (1, 1)
        for k in range(self.num_dimensions):
            A = self._coeff_cores[k]   # (r_self_k, n_k, r_self_{k+1})
            B = other._coeff_cores[k]  # (r_other_k, n_k, r_other_{k+1})
            # M[i,j] * A[i,p,a] * B[j,p,b] -> new_M[a,b]
            M = np.einsum("ij,ipa,jpb->ab", M, A, B)
        return float(M[0, 0])

    def integrate(
        self,
        dims: list[int] | int | None = None,
        bounds: list[tuple] | tuple | None = None,
    ) -> float | ChebyshevTT:
        """Integrate the TT-approximated function over selected dimensions.

        Parameters
        ----------
        dims : list of int, int, or None
            Dimensions to integrate over. ``None`` (default) integrates over
            all dimensions (full integration → scalar).
        bounds : list of (lo, hi), (lo, hi), or None
            Bounds in the order of the distinct entries in ``dims``. ``None``
            means each dim's full domain. Individual ``None`` entries also
            mean full domain for that dim.

        Returns
        -------
        float
            Scalar result when all dimensions are integrated.
        ChebyshevTT
            TT over surviving dimensions when only some dims are integrated.

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        ValueError
            If ``dims`` contains out-of-range indices, or ``bounds`` are
            invalid (outside domain, lo > hi, or length mismatch).
        """
        from pychebyshev._calculus import (
            _compute_fejer1_weights,
            _compute_sub_interval_weights,
            _integrate_tt_along_dim,
            _integration_dims,
            _normalize_bounds,
        )

        self._check_built()

        # Normalize dims (None = all). dims is in *user* frame
        # (original-dim numbering). The user's dim labels are independent of
        # the storage permutation `self._dim_order`.
        dims = _integration_dims(dims, self.num_dimensions)

        if any(d < 0 or d >= self.num_dimensions for d in dims):
            raise ValueError(
                f"dims contains out-of-range index "
                f"(num_dimensions={self.num_dimensions}, dims={dims})"
            )

        # Translate user-frame dim indices to storage positions. The cores,
        # domain, and n_nodes are all in storage frame after a reorder().
        canonical = list(range(self.num_dimensions))
        if self._dim_order != canonical:
            # storage_pos for orig dim d == self._dim_order.index(d)
            storage_for = {d: self._dim_order.index(d) for d in dims}
        else:
            storage_for = {d: d for d in dims}
        integrated_storage = sorted(storage_for.values())
        integrated_set = set(integrated_storage)

        # Normalize bounds: validates against domain in *storage* frame using
        # storage positions (since `self.domain[storage_pos]` gives the
        # physical domain of the corresponding original dim after reorder).
        # Pass dims as dim_labels so error messages reference the
        # user-frame dim the caller passed, not the storage-frame index.
        bounds_storage_dims = [storage_for[d] for d in dims]
        normalized_bounds = _normalize_bounds(
            bounds_storage_dims, bounds, self.domain,
            dim_labels=dims,
        )

        # Compute scaled quadrature weights per *storage* position.
        # Cores are in Chebyshev coefficient space; convert to value space
        # first via _coeff_core_to_value_core before applying Fejer-1 weights.
        weights_per_storage = {}
        for sp, bd in zip(bounds_storage_dims, normalized_bounds):
            n = self.n_nodes[sp]
            a, b = self.domain[sp]
            if bd is None:
                # Full domain: use standard Fejer-1 weights scaled by (b-a)/2
                weights_unscaled = _compute_fejer1_weights(n)
                scale = (b - a) / 2.0
                weights_per_storage[sp] = weights_unscaled * scale
            else:
                # Sub-interval: map bounds to reference [-1, 1], use
                # _compute_sub_interval_weights which already returns the
                # integral over [t_lo, t_hi] in reference space.
                # We then scale by (b-a)/2 to account for the physical domain.
                b_lo, b_hi = bd
                t_lo = 2.0 * (b_lo - a) / (b - a) - 1.0
                t_hi = 2.0 * (b_hi - a) / (b - a) - 1.0
                weights_sub = _compute_sub_interval_weights(n, t_lo, t_hi)
                scale = (b - a) / 2.0
                weights_per_storage[sp] = weights_sub * scale

        # Contract each integrated core (by storage position):
        # coefficient core → value core → M_k
        contracted = {}
        for sp in integrated_storage:
            val_core = _coeff_core_to_value_core(self._coeff_cores[sp])
            contracted[sp] = _integrate_tt_along_dim(
                val_core, weights_per_storage[sp]
            )

        if len(dims) == self.num_dimensions:
            # Full integration: chain-multiply all M_k matrices → scalar
            # Full integration is dim_order-invariant (sum is commutative),
            # so no dim_order guard is needed here. We chain in storage order
            # to keep rank dims compatible.
            result = contracted[integrated_storage[0]]
            for sp in integrated_storage[1:]:
                result = result @ contracted[sp]
            return float(result.ravel()[0])

        # Partial integration: absorb each contracted matrix into a
        # neighboring kept core via matrix multiplication on the rank dim.
        # We iterate over *storage* positions because rank dims chain in
        # storage order.
        new_coeff_cores = []
        pending = None  # accumulated product of consecutive M_k matrices

        for k in range(self.num_dimensions):
            if k in integrated_set:
                M = contracted[k]
                if pending is not None:
                    M = pending @ M
                pending = M
                continue
            # k is a kept storage position — absorb any pending matrix into
            # this core's left rank dimension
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
        # `kept_dims` are *storage* positions of surviving cores.
        kept_dims = [
            sp for sp in range(self.num_dimensions) if sp not in integrated_set
        ]
        new_domain = [self.domain[sp] for sp in kept_dims]
        new_n_nodes = [self.n_nodes[sp] for sp in kept_dims]

        # Build result _dim_order: surviving original-dim indices renumbered
        # to 0..len(kept)-1 in original-order ascending order. Each surviving
        # storage position k corresponds to original dim self._dim_order[k];
        # that original dim gets a new index based on its rank among the
        # surviving original dims sorted ascending.
        integrated_orig = set(dims)
        new_dim_index = {}
        next_idx = 0
        for orig_d in range(self.num_dimensions):
            if orig_d in integrated_orig:
                continue
            new_dim_index[orig_d] = next_idx
            next_idx += 1
        new_dim_order = [
            new_dim_index[self._dim_order[sp]] for sp in kept_dims
        ]

        result_tt = self.__class__.__new__(self.__class__)
        result_tt.function = None
        result_tt.num_dimensions = len(kept_dims)
        result_tt.domain = new_domain
        result_tt.n_nodes = new_n_nodes
        result_tt._coeff_cores = new_coeff_cores
        result_tt._tt_ranks = (
            [c.shape[0] for c in new_coeff_cores] + [new_coeff_cores[-1].shape[2]]
        )
        result_tt._built = True
        result_tt._build_time = 0.0
        result_tt._total_build_evals = 0
        result_tt._cached_error_estimate = None
        result_tt.max_rank = self.max_rank
        result_tt.tolerance = self.tolerance
        result_tt.max_sweeps = self.max_sweeps
        result_tt.max_derivative_order = self.max_derivative_order
        result_tt.descriptor = self.descriptor
        result_tt.additional_data = self.additional_data
        result_tt.method = self.method
        result_tt._dim_order = new_dim_order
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
        a, b = sliced_1d.domain[0]
        return ChebyshevApproximation.from_values(
            values,
            num_dimensions=1,
            domain=[(float(a), float(b))],
            n_nodes=[int(sliced_1d.n_nodes[0])],
        )

    def _user_frame_domain(self) -> list:
        """Return ``self.domain`` reordered into user-frame indexing.

        For canonical ``_dim_order``, this returns ``self.domain`` unchanged
        (in semantic terms — a fresh list either way).
        For non-identity ``_dim_order``, ``self.domain[d]`` is the
        storage-frame domain at storage position ``d``; user-frame dim ``u``
        lives at storage position ``self._dim_order.index(u)``.
        """
        return [self.domain[self._dim_order.index(u)]
                for u in range(self.num_dimensions)]

    def roots(self, dim=None, fixed=None):
        """Find all roots of the TT-approximated function along *dim*.

        Reduces to a 1-D problem by slicing all other dimensions to
        their fixed values, then delegates to
        ``ChebyshevApproximation.roots()``. The user-frame dim/fixed
        keys translate to storage frame transparently inside
        ``self.slice()`` and ``self.to_dense()`` per v0.20.1 frame
        discipline.

        Parameters
        ----------
        dim : int or None
            User-frame dimension index. Defaults to 0 for 1-D.
        fixed : dict or None
            ``{dim_index: value}`` for all dimensions except *dim*.
            User-frame indices.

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
        if not self._built:
            raise RuntimeError("Call build() first")

        from pychebyshev._calculus import _validate_calculus_args

        dim, slice_params = _validate_calculus_args(
            self.num_dimensions, dim, fixed, self._user_frame_domain()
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
            User-frame dimension index. Defaults to 0 for 1-D.
        fixed : dict or None
            ``{dim_index: value}`` for all dimensions except *dim*.
            User-frame indices.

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
        if not self._built:
            raise RuntimeError("Call build() first")

        from pychebyshev._calculus import _validate_calculus_args

        dim, slice_params = _validate_calculus_args(
            self.num_dimensions, dim, fixed, self._user_frame_domain()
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
            User-frame dimension index. Defaults to 0 for 1-D.
        fixed : dict or None
            ``{dim_index: value}`` for all dimensions except *dim*.
            User-frame indices.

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
        if not self._built:
            raise RuntimeError("Call build() first")

        from pychebyshev._calculus import _validate_calculus_args

        dim, slice_params = _validate_calculus_args(
            self.num_dimensions, dim, fixed, self._user_frame_domain()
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
        :meth:`ChebyshevApproximation.from_values` to convert TT → barycentric.
        For TTs built with a non-identity ``_dim_order`` (e.g. via
        :meth:`with_auto_order`), the returned tensor is transposed into
        original-dim axis order so ``dense[i_0, ..., i_{d-1}]`` always
        indexes axes by user-frame dim numbering.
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

        # Squeeze the rank-1 boundary dimensions and reshape to n_nodes
        result = result.reshape(tuple(self.n_nodes))
        # If non-identity dim_order, transpose into original-dim axis order.
        canonical = list(range(self.num_dimensions))
        if self._dim_order != canonical:
            inv = [0] * self.num_dimensions
            for storage_pos, orig_dim in enumerate(self._dim_order):
                inv[orig_dim] = storage_pos
            result = np.transpose(result, axes=inv)
        return result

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
        canonical = list(range(self.num_dimensions))
        identity = self._dim_order == canonical

        new_cores = list(self._coeff_cores)
        new_domain = list(self.domain)
        new_n_nodes = list(self.n_nodes)
        new_dim_order = list(self._dim_order)

        # Sort by dim_idx ascending so user-facing indices stay coherent
        # as we insert. Each new dim's "original" index is the dim_idx the
        # user passed for it (in the result's natural numbering); existing
        # original-dim indices >= dim_idx shift up by 1.
        for dim_idx, (lo, hi), n_new in sorted(norm_params, key=lambda p: p[0]):
            if identity:
                # In identity mode, storage position == original-dim index;
                # insert at storage position dim_idx (preserves v0.18
                # canonical behavior bit-for-bit).
                new_cores = _extrude_tt_core(new_cores, dim_idx, lo, hi, n_new)
                new_domain.insert(dim_idx, [lo, hi])
                new_n_nodes.insert(dim_idx, n_new)
                new_dim_order = list(range(len(new_cores)))
            else:
                # Non-identity: append the new core at storage end; encode
                # user's dim_idx via _dim_order.
                storage_pos = len(new_cores)
                new_cores = _extrude_tt_core(new_cores, storage_pos, lo, hi, n_new)
                new_domain.append([lo, hi])
                new_n_nodes.append(n_new)
                # Increment every existing original-dim entry that the new
                # dim is inserted before.
                new_dim_order = [
                    d if d < dim_idx else d + 1 for d in new_dim_order
                ]
                new_dim_order.append(dim_idx)

        new_tt_ranks = [c.shape[0] for c in new_cores] + [new_cores[-1].shape[2]]

        obj = self.__class__.__new__(self.__class__)
        obj.function = None
        obj.num_dimensions = len(new_n_nodes)
        obj.domain = new_domain
        obj.n_nodes = new_n_nodes
        obj.max_rank = self.max_rank
        obj.tolerance = self.tolerance
        obj.max_sweeps = self.max_sweeps
        obj.max_derivative_order = self.max_derivative_order
        obj.additional_data = self.additional_data
        obj.descriptor = self.descriptor
        obj.method = self.method
        obj._coeff_cores = new_cores
        obj._tt_ranks = new_tt_ranks
        obj._built = True
        obj._build_time = 0.0
        obj._total_build_evals = 0
        obj._cached_error_estimate = None
        obj._dim_order = list(new_dim_order)
        return obj

    def slice(self, params):
        """Fix one or more dimensions at given values, returning a lower-dim TT.

        Contracts each targeted TT core at the given value via barycentric
        interpolation (converting from coefficient space to value space first),
        then absorbs the resulting matrix into a neighboring core.

        Parameters
        ----------
        params : tuple | list[tuple]
            Either a single tuple ``(dim_idx, value)`` or a list of such
            tuples. ``value`` must lie within the domain for that dimension.

        Returns
        -------
        ChebyshevTT
            TT over ``(num_dimensions - len(params))`` dims.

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

        canonical = list(range(self.num_dimensions))
        identity = self._dim_order == canonical

        # Validate values within domain before modifying anything. The user's
        # dim_idx is in original-dim frame; translate to the storage position
        # to look up the storage-frame domain.
        for dim_idx, value in norm_params:
            storage_pos = (
                dim_idx if identity else self._dim_order.index(dim_idx)
            )
            lo, hi = self.domain[storage_pos]
            if value < lo or value > hi:
                raise ValueError(
                    f"Slice value {value} for dim {dim_idx} is outside "
                    f"domain [{lo}, {hi}]"
                )

        new_cores = list(self._coeff_cores)
        new_domain = list(self.domain)
        new_n_nodes = list(self.n_nodes)
        live_dim_order = list(self._dim_order)

        # Translate every (orig_dim, value) to (storage_pos, value).
        translated = []
        for dim_idx, value in norm_params:
            storage_pos = live_dim_order.index(dim_idx)
            translated.append((storage_pos, value))
        # Process in descending storage_pos so earlier indices remain valid
        # as cores are popped.
        for storage_pos, value in sorted(translated, key=lambda t: -t[0]):
            lo, hi = new_domain[storage_pos]
            nodes = _make_nodes_for_dim(lo, hi, new_n_nodes[storage_pos])
            new_cores = _slice_tt_core(
                new_cores, storage_pos, value, lo, hi, nodes
            )
            new_domain.pop(storage_pos)
            new_n_nodes.pop(storage_pos)
            live_dim_order.pop(storage_pos)

        if len(new_cores) == 0:
            raise RuntimeError("internal error: cannot slice all dimensions")

        new_tt_ranks = [c.shape[0] for c in new_cores] + [new_cores[-1].shape[2]]

        # Build the result _dim_order. live_dim_order contains the surviving
        # original-dim indices in storage order; renumber to 0..len(kept)-1
        # in original-order ascending order.
        sliced_orig = {dim_idx for dim_idx, _ in norm_params}
        new_dim_index = {}
        next_idx = 0
        for orig_d in range(self.num_dimensions):
            if orig_d in sliced_orig:
                continue
            new_dim_index[orig_d] = next_idx
            next_idx += 1
        result_dim_order = [new_dim_index[d] for d in live_dim_order]

        obj = self.__class__.__new__(self.__class__)
        obj.function = None
        obj.num_dimensions = len(new_n_nodes)
        obj.domain = new_domain
        obj.n_nodes = new_n_nodes
        obj.max_rank = self.max_rank
        obj.tolerance = self.tolerance
        obj.max_sweeps = self.max_sweeps
        obj.max_derivative_order = self.max_derivative_order
        obj.additional_data = self.additional_data
        obj.descriptor = self.descriptor
        obj.method = self.method
        obj._coeff_cores = new_cores
        obj._tt_ranks = new_tt_ranks
        obj._built = True
        obj._build_time = 0.0
        obj._total_build_evals = 0
        obj._cached_error_estimate = None
        obj._dim_order = result_dim_order
        return obj

    def eval(self, point: list[float]) -> float:
        """Evaluate at a single point via TT inner product.

        Computes the Chebyshev interpolant value at an arbitrary point by
        contracting the pre-computed coefficient cores with Chebyshev
        polynomial values. For each dimension $k$:

        1. Scale the query coordinate to $[-1, 1]$.
        2. Evaluate all Chebyshev polynomials $T_0, \\ldots, T_{n_k-1}$.
        3. Contract with the coefficient core:
           $v = \\sum_j q_j \\cdot \\text{core}[:, j, :]$

        The chain of contractions reduces to a scalar.
        Cost: $O(d \\cdot n \\cdot r^2)$ per point.

        Parameters
        ----------
        point : list of float
            Query point, one coordinate per dimension.

        Returns
        -------
        float
            Interpolated value at the query point.

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        """
        self._check_built()

        # Remap user coordinates to internal TT storage order when a non-identity
        # dim_order was set by with_auto_order().  Identity order is a no-op.
        canonical = list(range(self.num_dimensions))
        if self._dim_order != canonical:
            point_storage = [
                point[self._dim_order[k]] for k in range(self.num_dimensions)
            ]
        else:
            point_storage = list(point)

        zero_deriv = [0] * self.num_dimensions
        return self._eval_storage_frame(point_storage, zero_deriv)

    def _eval_storage_frame(
        self,
        point_storage: list[float],
        derivative_order_storage: list[int],
    ) -> float:
        """Evaluate at a single point assuming storage-frame inputs.

        This is the structural workhorse used by both :meth:`eval` (after
        a single user→storage permutation) and :meth:`eval_multi` (which
        permutes once then calls this helper N times).  Eliminates the
        need for any temporary mutation of ``self._dim_order``.

        Parameters
        ----------
        point_storage : list of float
            Query coordinates in **storage frame** — i.e., already
            permuted by ``self._dim_order`` if non-canonical.
        derivative_order_storage : list of int
            Derivative orders in **storage frame**.  ``[0, 0, ..., 0]``
            triggers the core-contraction value path; otherwise the
            finite-difference machinery is used.

        Returns
        -------
        float
            Interpolated value (or FD derivative) at the query point.
        """
        if all(d == 0 for d in derivative_order_storage):
            result = np.ones((1, 1))
            for d in range(self.num_dimensions):
                # Map point_storage[d] from [a, b] to [-1, 1]
                a, b = self.domain[d]
                scaled = 2.0 * (point_storage[d] - a) / (b - a) - 1.0
                # Evaluate all Chebyshev polynomials T_0..T_{n-1} at scaled point
                q = np.polynomial.chebyshev.chebval(
                    scaled, np.eye(self.n_nodes[d])
                )  # shape (n_d,)
                # Contract polynomial values with coefficient core:
                # v[i,k] = sum_j q[j] * core[i,j,k]  →  shape (r_{d-1}, r_d)
                v = np.einsum("j,ijk->ik", q, self._coeff_cores[d])
                # Chain multiply: result = result @ v
                result = result @ v
            return float(result[0, 0])
        return self._fd_derivative(point_storage, derivative_order_storage)

    def eval_batch(self, points: np.ndarray) -> np.ndarray:
        """Evaluate at multiple points simultaneously.

        Vectorizes the TT inner product over all N points using
        ``np.einsum`` for batched matrix contractions. For each
        dimension, all N polynomial vectors are contracted with the
        coefficient core in a single einsum call, then all N chain
        multiplications proceed in parallel. Typical speedup is
        15--20x over calling :meth:`eval` in a loop.

        Parameters
        ----------
        points : ndarray of shape (N, num_dimensions)
            Query points.

        Returns
        -------
        ndarray of shape (N,)
            Interpolated values at each query point.

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        """
        self._check_built()

        points = np.asarray(points)
        # Remap columns from user's original dim order to internal storage order.
        canonical = list(range(self.num_dimensions))
        if self._dim_order != canonical:
            points = points[:, self._dim_order]
        N = points.shape[0]
        result = np.ones((N, 1, 1))

        for d in range(self.num_dimensions):
            a, b = self.domain[d]
            scaled = 2.0 * (points[:, d] - a) / (b - a) - 1.0  # (N,)
            # Evaluate T_0..T_{n-1} at all N scaled points simultaneously.
            # chebval with identity matrix gives polynomials as columns.
            eye = np.eye(self.n_nodes[d])
            Q = np.polynomial.chebyshev.chebval(scaled, eye)  # (n_d, N)
            Q = Q.T  # (N, n_d)
            # Batched contraction: V[n,i,k] = sum_j Q[n,j] * core[i,j,k]
            V = np.einsum("nj,ijk->nik", Q, self._coeff_cores[d])
            # Batched chain multiply: result[n,i,k] = sum_j result[n,i,j] * V[n,j,k]
            result = np.einsum("nij,njk->nik", result, V)

        return result[:, 0, 0]

    def eval_multi(
        self, point: list[float], derivative_orders: list[list[int]]
    ) -> list[float]:
        """Evaluate with finite-difference derivatives at a single point.

        Uses central finite differences. The first entry in
        ``derivative_orders`` is typically ``[0, 0, ..., 0]`` for the
        function value; subsequent entries specify derivative orders
        per dimension.

        Parameters
        ----------
        point : list of float
            Evaluation point in the full n-dimensional space.
        derivative_orders : list of list of int
            Each inner list specifies derivative order per dimension.
            Supports 0 (value), 1 (first derivative), and 2 (second
            derivative).

        Returns
        -------
        list of float
            One result per derivative order specification.

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        """
        self._check_built()

        # Structural fix (issue #19): permute user-frame coords ONCE into
        # storage frame, then call :meth:`_eval_storage_frame` for each
        # derivative.  The previous implementation temporarily mutated
        # ``self._dim_order`` via try/finally to neutralize re-permutation
        # inside the inner ``self.eval`` calls, which raced under
        # concurrent invocations.  No mutation occurs here.
        canonical = list(range(self.num_dimensions))
        if self._dim_order != canonical:
            point_storage = [
                point[self._dim_order[k]] for k in range(self.num_dimensions)
            ]
            derivs_storage = [
                [d[self._dim_order[k]] for k in range(self.num_dimensions)]
                for d in derivative_orders
            ]
        else:
            point_storage = list(point)
            derivs_storage = [list(d) for d in derivative_orders]

        return [
            self._eval_storage_frame(point_storage, d_storage)
            for d_storage in derivs_storage
        ]

    def _fd_derivative(self, point: list[float], deriv_order: list[int]) -> float:
        """Compute a single derivative via central finite differences.

        Parameters
        ----------
        point : list of float
            Evaluation point.
        deriv_order : list of int
            Derivative order per dimension.

        Returns
        -------
        float
            Finite-difference derivative estimate.
        """
        # Identify which dimensions have nonzero derivative order
        active_dims = [
            (d, order) for d, order in enumerate(deriv_order) if order > 0
        ]

        if len(active_dims) == 1:
            d, order = active_dims[0]
            return self._fd_single_dim(point, d, order)
        elif len(active_dims) == 2:
            (d1, o1), (d2, o2) = active_dims
            if o1 == 1 and o2 == 1:
                return self._fd_cross_deriv(point, d1, d2)
            else:
                # Higher-order cross derivatives: nest single-dim FD
                # Approximate by applying FD sequentially
                return self._fd_nested(point, active_dims)
        else:
            return self._fd_nested(point, active_dims)

    def _fd_step(self, d: int) -> float:
        """Compute FD step size for dimension d."""
        a, b = self.domain[d]
        return (b - a) * 1e-4

    def _nudge_point(self, point: list[float], d: int, h: float) -> list[float]:
        """Nudge point away from domain boundary if needed."""
        pt = list(point)
        a, b = self.domain[d]
        needed = h * 1.5
        if pt[d] - a < needed:
            pt[d] = a + needed
        if b - pt[d] < needed:
            pt[d] = b - needed
        return pt

    def _fd_single_dim(self, point: list[float], d: int, order: int) -> float:
        """Central FD for a single dimension.

        Operates entirely in storage frame: ``point`` is assumed already
        permuted, ``d`` is a storage-frame dim index, and the inner
        evaluations go through :meth:`_eval_storage_frame` to skip the
        user→storage permutation.
        """
        h = self._fd_step(d)
        pt = self._nudge_point(point, d, h)
        zero = [0] * self.num_dimensions

        if order == 1:
            pt_plus = list(pt)
            pt_minus = list(pt)
            pt_plus[d] += h
            pt_minus[d] -= h
            return (
                self._eval_storage_frame(pt_plus, zero)
                - self._eval_storage_frame(pt_minus, zero)
            ) / (2.0 * h)
        elif order == 2:
            pt_plus = list(pt)
            pt_minus = list(pt)
            pt_plus[d] += h
            pt_minus[d] -= h
            f_plus = self._eval_storage_frame(pt_plus, zero)
            f_center = self._eval_storage_frame(pt, zero)
            f_minus = self._eval_storage_frame(pt_minus, zero)
            return (f_plus - 2.0 * f_center + f_minus) / (h * h)
        else:
            raise ValueError(f"Derivative order {order} not supported (use 1 or 2)")

    def _fd_cross_deriv(self, point: list[float], d1: int, d2: int) -> float:
        """Central FD for mixed partial d^2f / dx_{d1} dx_{d2}.

        Operates entirely in storage frame.
        """
        h1 = self._fd_step(d1)
        h2 = self._fd_step(d2)
        pt = self._nudge_point(point, d1, h1)
        pt = self._nudge_point(pt, d2, h2)
        zero = [0] * self.num_dimensions

        def make_pt(delta1: float, delta2: float) -> list[float]:
            p = list(pt)
            p[d1] += delta1
            p[d2] += delta2
            return p

        f_pp = self._eval_storage_frame(make_pt(+h1, +h2), zero)
        f_pm = self._eval_storage_frame(make_pt(+h1, -h2), zero)
        f_mp = self._eval_storage_frame(make_pt(-h1, +h2), zero)
        f_mm = self._eval_storage_frame(make_pt(-h1, -h2), zero)
        return (f_pp - f_pm - f_mp + f_mm) / (4.0 * h1 * h2)

    def _fd_nested(
        self, point: list[float], active_dims: list[tuple[int, int]]
    ) -> float:
        """Nested FD for higher-order or multi-dimensional derivatives.

        Operates entirely in storage frame.
        """
        # Apply FD one dimension at a time
        if len(active_dims) == 0:
            zero = [0] * self.num_dimensions
            return self._eval_storage_frame(point, zero)

        d, order = active_dims[0]
        remaining = active_dims[1:]
        h = self._fd_step(d)
        pt = self._nudge_point(point, d, h)

        if order == 1:
            pt_plus = list(pt)
            pt_minus = list(pt)
            pt_plus[d] += h
            pt_minus[d] -= h
            f_plus = self._fd_nested(pt_plus, remaining)
            f_minus = self._fd_nested(pt_minus, remaining)
            return (f_plus - f_minus) / (2.0 * h)
        elif order == 2:
            pt_plus = list(pt)
            pt_minus = list(pt)
            pt_plus[d] += h
            pt_minus[d] -= h
            f_plus = self._fd_nested(pt_plus, remaining)
            f_center = self._fd_nested(pt, remaining)
            f_minus = self._fd_nested(pt_minus, remaining)
            return (f_plus - 2.0 * f_center + f_minus) / (h * h)
        else:
            raise ValueError(f"Derivative order {order} not supported (use 1 or 2)")

    # ------------------------------------------------------------------
    # Error estimation
    # ------------------------------------------------------------------

    def error_estimate(self) -> float:
        """Estimate interpolation error from Chebyshev coefficient cores.

        For each dimension d, takes the maximum magnitude of the last
        Chebyshev coefficient across all "rows" and "columns" of the
        core (i.e., max over left-rank and right-rank indices of
        ``|core[:, -1, :]|``). Returns the sum across dimensions.

        This is an approximate analog of the ex ante error estimation
        from Ruiz & Zeron (2021), Section 3.4, adapted for TT format.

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

        total_error = 0.0
        for d in range(self.num_dimensions):
            core = self._coeff_cores[d]
            # Last coefficient along the Chebyshev axis
            last_coeff_slice = core[:, -1, :]  # shape (r_{d-1}, r_d)
            max_last = np.max(np.abs(last_coeff_slice))
            total_error += max_last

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
            The TT rank vector. Only available after :meth:`build`.

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.
        """
        self._check_built()
        return list(self._tt_ranks)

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
            :meth:`build`.
        """
        return self._total_build_evals

    @property
    def dim_order(self) -> list[int]:
        """Permutation of original dimension indices applied at construction.

        ``dim_order[k]`` is the original dimension index stored at TT position
        ``k``.  For a default (non-permuted) TT this is ``[0, 1, ..., d-1]``.
        For a TT built by :meth:`with_auto_order` it reflects the chosen
        ordering.  :meth:`eval` uses this to transparently remap user-supplied
        coordinates into the internal storage order.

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
            ``self.max_rank``.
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
        """
        from pychebyshev._algebra import _tt_swap_adjacent

        self._check_built()
        new_order = list(new_order)
        d = self.num_dimensions
        if sorted(new_order) != list(range(d)):
            raise ValueError(
                f"new_order must be a permutation of range({d}); got {new_order!r}"
            )
        if new_order == self._dim_order:
            return self.clone()

        eff_max_rank = self.max_rank if max_rank is None else max_rank
        eff_tol = self.tolerance if tolerance is None else tolerance

        # Bubble-sort current_order into new_order via adjacent swaps.
        current_order = list(self._dim_order)
        cores = [c.copy() for c in self._coeff_cores]
        n_nodes = list(self.n_nodes)
        domain = list(self.domain)

        # For each target position k, find where the desired orig dim lives
        # right now and bubble it leftward into place.
        for k in range(d):
            target_orig = new_order[k]
            j = current_order.index(target_orig)
            while j > k:
                cores = _tt_swap_adjacent(
                    cores, j - 1, max_rank=eff_max_rank, tolerance=eff_tol
                )
                current_order[j - 1], current_order[j] = (
                    current_order[j], current_order[j - 1]
                )
                n_nodes[j - 1], n_nodes[j] = n_nodes[j], n_nodes[j - 1]
                domain[j - 1], domain[j] = domain[j], domain[j - 1]
                j -= 1

        assert current_order == new_order

        obj = self.__class__.__new__(self.__class__)
        obj.function = None
        obj.num_dimensions = d
        obj.domain = domain
        obj.n_nodes = n_nodes
        obj.max_rank = self.max_rank
        obj.tolerance = self.tolerance
        obj.max_sweeps = self.max_sweeps
        obj.max_derivative_order = self.max_derivative_order
        obj.additional_data = self.additional_data
        obj.descriptor = self.descriptor
        obj.method = self.method
        obj._coeff_cores = cores
        obj._tt_ranks = [c.shape[0] for c in cores] + [cores[-1].shape[2]]
        obj._built = True
        obj._build_time = 0.0
        obj._total_build_evals = 0
        obj._cached_error_estimate = None
        obj._dim_order = list(new_order)
        return obj

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def __getstate__(self) -> dict:
        """Return picklable state, excluding the original function."""
        from pychebyshev._version import __version__

        state = self.__dict__.copy()
        state["function"] = None
        state["_pychebyshev_version"] = __version__
        return state

    def __setstate__(self, state: dict) -> None:
        """Restore state from a pickled dict."""
        from pychebyshev._version import __version__

        saved_version = state.pop("_pychebyshev_version", None)
        if saved_version is not None and saved_version != __version__:
            warnings.warn(
                f"This object was saved with pychebyshev {saved_version}, "
                f"but you are loading it with {__version__}. "
                f"Evaluation results may differ if internal data layout changed.",
                UserWarning,
                stacklevel=2,
            )

        self.__dict__.update(state)
        self.function = None

        # Ensure fields added in later versions exist (backward compat)
        if not hasattr(self, "_cached_error_estimate"):
            self._cached_error_estimate = None
        if not hasattr(self, "additional_data"):
            self.additional_data = None
        if not hasattr(self, "descriptor"):
            self.descriptor = ""
        if not hasattr(self, "max_derivative_order"):
            self.max_derivative_order = 2
        # v0.20: backfill dim_order for pickles saved before with_auto_order existed
        if not hasattr(self, "_dim_order"):
            self._dim_order = list(range(self.num_dimensions))

    def is_construction_finished(self) -> bool:
        """Return True iff this TT interpolant is built and usable."""
        return self._built

    def get_constructor_type(self) -> str:
        """Return the class name."""
        return type(self).__name__

    def get_used_ns(self) -> list:
        """Return the per-dim node count list."""
        return list(self.n_nodes)

    def set_descriptor(self, descriptor: str) -> None:
        """Set a free-form text label on this TT interpolant.

        Parameters
        ----------
        descriptor : str
            Label to attach to this TT interpolant.

        Raises
        ------
        TypeError
            If ``descriptor`` is not a string.
        """
        if not isinstance(descriptor, str):
            raise TypeError(
                f"descriptor must be str, got {type(descriptor).__name__}"
            )
        self.descriptor = descriptor

    def get_descriptor(self) -> str:
        """Return the descriptor label (default ``""``)."""
        return self.descriptor

    def get_max_derivative_order(self) -> int:
        """Return the maximum derivative order this interpolant was constructed
        with. Derivative orders up to and including this value are queryable
        via ``eval_multi(point, derivative_orders=...)``."""
        return self.max_derivative_order

    def get_num_evaluation_points(self) -> int:
        """Return the number of points in the underlying Cartesian evaluation
        grid (``prod(n_nodes)``).

        Note: TT-Cross actually queries a sparse subset of size
        ``O(d·n·r²)``; this method returns the full Cartesian grid size to
        match :meth:`get_evaluation_points` and MoCaX semantics. The actual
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
        (matching :meth:`get_num_evaluation_points`).

        Returns
        -------
        np.ndarray
            Shape ``(N, num_dimensions)`` where ``N = prod(n_nodes)``.
            Columns are in user-frame order: column ``d`` corresponds to
            user-frame dim ``d`` regardless of internal ``_dim_order``.
        """
        self._check_dense_size(self.num_dimensions)
        per_dim = []
        for d in range(self.num_dimensions):
            nodes_std = chebpts1(self.n_nodes[d])  # [-1, 1], ascending
            a, b = self.domain[d]
            per_dim.append(np.sort(0.5 * (a + b) + 0.5 * (b - a) * nodes_std))
        grids = np.meshgrid(*per_dim, indexing="ij")
        # grids columns are in storage frame. Permute back to user frame:
        # user-frame dim u corresponds to storage position
        # self._dim_order.index(u), so grids[self._dim_order.index(u)] is
        # the array of values for user-frame dim u.
        user_frame_grids = [grids[self._dim_order.index(u)]
                            for u in range(self.num_dimensions)]
        return np.stack([g.ravel() for g in user_frame_grids], axis=-1).astype(np.float64)

    def clone(self) -> ChebyshevTT:
        """Return an independent deep copy of this interpolant.

        All mutable state (TT cores, descriptor, additional_data) is
        duplicated. Mutating the clone does not affect the original.

        Note
        ----
        Like :meth:`save` / :meth:`load`, the source ``function`` callable is
        not duplicated -- the clone has ``function = None``. All evaluation,
        algebra, serialization, and v0.16 surface methods continue to work;
        only :meth:`build` (which requires a function) does not.

        Returns
        -------
        ChebyshevTT
            A new instance with deep-copied state.
        """
        import copy
        return copy.deepcopy(self)

    def sobol_indices(self) -> dict:
        """Compute first-order + total-order Sobol sensitivity indices.

        Returns
        -------
        dict
            ``{"first_order": {dim: index}, "total_order": {dim: index},
            "variance": float}`` (variance under the Chebyshev probability law) -- keyed by user-frame dim indices.

        Raises
        ------
        RuntimeError
            If ``build()`` has not been called.

        Notes
        -----
        Computed natively by contracting through the TT coefficient cores;
        no dense materialization. Cost O(d * n * r^2) per dim. Mathematically
        equivalent to ``ChebyshevApproximation.sobol_indices()`` on the
        dense version of the same function.

        Under non-identity ``_dim_order`` (after ``with_auto_order`` /
        ``reorder``), result keys are user-frame dim indices.
        """
        if not self._built:
            raise RuntimeError("Call build() first")

        from pychebyshev._sensitivity import _compute_sobol_from_tt_cores

        # Helper returns dict keyed by storage-frame indices (0..d-1)
        storage = _compute_sobol_from_tt_cores(self._coeff_cores)

        # Translate keys to user-frame: storage position s holds
        # original-dim self._dim_order[s].
        user_first = {}
        user_total = {}
        for s in range(self.num_dimensions):
            user_d = self._dim_order[s]
            user_first[user_d] = storage["first_order"][s]
            user_total[user_d] = storage["total_order"][s]

        return {
            "first_order": user_first,
            "total_order": user_total,
            "variance": storage["variance"],
        }

    @classmethod
    def from_values(
        cls,
        tensor_values,
        num_dimensions: int,
        domain,
        n_nodes,
        max_rank: int | None = None,
        tolerance: float = 1e-6,
        max_derivative_order: int = 2,
        additional_data=None,
        descriptor: str = "",
    ) -> ChebyshevTT:
        """Build a TT interpolant directly from a precomputed dense tensor.

        Skips TT-Cross — runs TT-SVD compression on the supplied dense
        tensor of function values at the Chebyshev grid.

        Parameters
        ----------
        tensor_values : array-like
            Shape ``tuple(n_nodes)``. Values at the Chebyshev grid returned
            by :meth:`nodes`.
        num_dimensions : int
        domain : list[tuple[float, float]] | Domain
        n_nodes : list[int] | Ns
        max_rank : int or None
            Maximum TT rank.  ``None`` defaults to ``max(n_nodes)``.
        tolerance : float
            TT-SVD singular-value truncation tolerance.
        max_derivative_order : int
        additional_data : object or None
        descriptor : str

        Returns
        -------
        ChebyshevTT
            Function-less interpolant (``function=None``).  Equivalent to a
            :meth:`build` (``method='svd'``) round-trip up to TT-SVD
            precision.

        Raises
        ------
        ValueError
            If ``tensor_values`` has the wrong shape or contains non-finite
            values.
        """
        from pychebyshev import Domain, Ns

        if isinstance(domain, Domain):
            domain = list(domain.bounds)
        if isinstance(n_nodes, Ns):
            n_nodes = list(n_nodes.counts)

        arr = np.asarray(tensor_values, dtype=np.float64)
        expected_shape = tuple(n_nodes)
        if arr.shape != expected_shape:
            raise ValueError(
                f"tensor_values shape {arr.shape} does not match expected "
                f"{expected_shape}"
            )
        if not np.isfinite(arr).all():
            raise ValueError(
                "tensor_values contains NaN or Inf — all values must be finite"
            )

        if max_rank is None:
            max_rank = max(n_nodes)

        # TT-SVD on the value-space tensor
        value_cores = _tt_svd_from_tensor(arr, max_rank=max_rank, tol=tolerance)
        # Convert each value-core to coefficient-core (DCT-II)
        coeff_cores = [_value_core_to_coeff_core(c) for c in value_cores]
        tt_ranks = [c.shape[0] for c in coeff_cores] + [coeff_cores[-1].shape[2]]

        # Factory bypass — skip __init__ / build()
        obj = cls.__new__(cls)
        obj.function = None
        obj.num_dimensions = num_dimensions
        obj.domain = list(domain)
        obj.n_nodes = list(n_nodes)
        obj.max_rank = max_rank
        obj.tolerance = tolerance
        obj.max_sweeps = 10
        obj.max_derivative_order = max_derivative_order
        obj.additional_data = additional_data
        obj.descriptor = descriptor
        obj.method = "svd"
        obj._coeff_cores = coeff_cores
        obj._tt_ranks = tt_ranks
        obj._built = True
        obj._build_time = 0.0
        obj._total_build_evals = 0
        obj._cached_error_estimate = None
        obj._dim_order = list(range(num_dimensions))
        return obj

    @classmethod
    def with_auto_order(
        cls,
        function,
        num_dimensions: int,
        domain,
        n_nodes,
        *,
        max_rank: int = 10,
        tolerance: float = 1e-6,
        max_sweeps: int = 10,
        additional_data=None,
        n_trials: int = 5,
        method: str = "greedy_swap",
    ) -> ChebyshevTT:
        """Build a TT, trying multiple dim orderings, returning the lowest-rank result.

        TT-Cross compression depends on the order in which dimensions are
        processed.  Different orderings yield different TT ranks for the same
        function.  This classmethod tries several permutations via the chosen
        ``method`` and returns the TT whose total rank (sum of all bond
        dimensions) is smallest.

        The returned TT has its :attr:`dim_order` set to the chosen permutation.
        :meth:`eval` and :meth:`eval_batch` transparently remap user-supplied
        coordinates so the caller never needs to permute by hand.

        Parameters
        ----------
        function : callable
            Function ``f(point, data) -> float`` in the *original* dimension
            order (i.e., ``point[0]`` is the first user dimension, etc.).
        num_dimensions : int
            Number of input dimensions.
        domain : list of (float, float)
            Bounds for each dimension in the original order.
        n_nodes : list of int
            Node counts per dimension in the original order.
        max_rank : int, optional
            Maximum TT rank passed to each trial build.  Default is 10.
        tolerance : float, optional
            Convergence tolerance passed to each trial build.  Default is 1e-6.
        max_sweeps : int, optional
            Maximum TT-Cross sweeps per trial.  Default is 10.
        additional_data : object, optional
            Passed through to ``function`` as its second argument.
        n_trials : int, optional
            Number of swap iterations / random permutations to attempt.
            Default is 5.
        method : ``"greedy_swap"`` or ``"random"``, optional
            Ordering strategy.

            ``"greedy_swap"`` (default) starts from the canonical order and
            greedily performs adjacent transpositions that reduce total rank,
            repeating up to ``n_trials`` outer iterations.

            ``"random"`` samples ``n_trials`` random permutations in addition
            to the canonical order and picks the best.

        Returns
        -------
        ChebyshevTT
            Built TT with possibly-permuted dim order; the :attr:`dim_order`
            property records the chosen permutation.

        Raises
        ------
        ValueError
            If ``method`` is not one of the supported values.

        Notes
        -----
        Each trial is a full TT-Cross build.  With ``greedy_swap`` and
        ``n_trials=5`` on a 5-D function, up to ~13 builds may be performed.
        For expensive functions use a small ``n_trials`` or ``method='random'``
        with a small ``n_trials``.

        Factory-derived objects (``slice``, ``extrude``, algebra results) have
        an identity dim_order regardless of the source TT's order, because
        dimension indices shift when dims are added/removed.
        """
        import numpy as np

        def build_with_order(order):
            """Build a TT with dimensions permuted according to *order*.

            ``order[k]`` is the original dimension index placed at TT position k.
            The permuted function and domain/n_nodes are constructed internally;
            the returned TT has ``_dim_order = list(order)`` so that ``eval``
            can remap back to the original ordering transparently.
            """
            perm_domain = [domain[order[k]] for k in range(num_dimensions)]
            perm_n_nodes = [n_nodes[order[k]] for k in range(num_dimensions)]

            def perm_f(point, ad):
                # point is in PERMUTED order; map each coordinate back to orig dim
                orig = [0.0] * num_dimensions
                for k in range(num_dimensions):
                    orig[order[k]] = point[k]
                return function(orig, ad)

            tt = cls(
                perm_f, num_dimensions, perm_domain, perm_n_nodes,
                max_rank=max_rank, tolerance=tolerance, max_sweeps=max_sweeps,
                additional_data=additional_data,
            )
            tt.build(verbose=False)
            # Record which original dim lives at each TT position
            tt._dim_order = list(order)
            return tt

        def total_rank(tt):
            return sum(tt.tt_ranks)

        canonical = list(range(num_dimensions))
        best_tt = build_with_order(canonical)
        best_rank = total_rank(best_tt)

        if method == "random":
            rng = np.random.default_rng(42)
            for _ in range(n_trials):
                perm = rng.permutation(num_dimensions).tolist()
                tt = build_with_order(perm)
                r = total_rank(tt)
                if r < best_rank:
                    best_tt = tt
                    best_rank = r
        elif method == "greedy_swap":
            improved = True
            trial = 0
            while improved and trial < n_trials:
                improved = False
                current = best_tt.dim_order
                for i in range(num_dimensions - 1):
                    trial_order = list(current)
                    trial_order[i], trial_order[i + 1] = (
                        trial_order[i + 1], trial_order[i]
                    )
                    tt = build_with_order(trial_order)
                    r = total_rank(tt)
                    if r < best_rank:
                        best_tt = tt
                        best_rank = r
                        improved = True
                        break
                trial += 1
        else:
            raise ValueError(
                f"with_auto_order: unknown method {method!r}; "
                "expected 'greedy_swap' or 'random'"
            )

        return best_tt

    @staticmethod
    def nodes(num_dimensions, domain, n_nodes):
        """Return the Chebyshev grid for the given configuration without
        evaluating any function.

        Parameters
        ----------
        num_dimensions : int
        domain : list[tuple[float, float]] | Domain
        n_nodes : list[int] | Ns

        Returns
        -------
        dict
            ``{"nodes_per_dim": [np.ndarray of shape (n_d,) for each dim d]}``.
            Identical layout to :meth:`ChebyshevApproximation.nodes`.
        """
        from pychebyshev import Domain, Ns
        from pychebyshev._extrude_slice import _make_nodes_for_dim

        if isinstance(domain, Domain):
            domain = list(domain.bounds)
        if isinstance(n_nodes, Ns):
            n_nodes = list(n_nodes.counts)

        if len(domain) != num_dimensions or len(n_nodes) != num_dimensions:
            raise ValueError(
                f"domain and n_nodes must have length {num_dimensions}"
            )

        nodes_per_dim = [
            _make_nodes_for_dim(domain[d][0], domain[d][1], n_nodes[d])
            for d in range(num_dimensions)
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
        :meth:`load` without access to the original function.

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
        with open(os.fspath(path), "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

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

        Warns
        -----
        UserWarning
            If the file was saved with a different PyChebyshev version.

        .. warning::

            This method uses :mod:`pickle` internally. Pickle can execute
            arbitrary code during deserialization. **Only load files you
            trust.**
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
            f"built={self._built})"
        )

    def __str__(self) -> str:
        status = "built" if self._built else "not built"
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
            f"ChebyshevTT ({self.num_dimensions}D, {status})",
            f"  Nodes:       {nodes_str}",
        ]

        if self._built:
            tt_storage = sum(c.size for c in self._coeff_cores)
            lines.append(f"  TT ranks:    {self._tt_ranks}")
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
        if list(self.n_nodes) != list(other.n_nodes):
            raise ValueError(
                f"n_nodes mismatch: {self.n_nodes} vs {other.n_nodes}"
            )
        if not _same_domain(self.domain, other.domain):
            raise ValueError(
                f"domain mismatch: {self.domain} vs {other.domain}"
            )
        # Binary algebra requires both operands to share the same dim_order.
        # Use ``self.reorder(other.dim_order)`` (or vice versa) to align.
        if self._dim_order != other._dim_order:
            raise ValueError(
                f"TT dim_order mismatch: {self._dim_order} vs {other._dim_order}. "
                "Call other = other.reorder(self.dim_order) (or self = "
                "self.reorder(other.dim_order)) to align before adding/subtracting."
            )

    def __add__(self, other: ChebyshevTT) -> ChebyshevTT:
        """Sum two TTs via block-diagonal core stacking + TT-SVD rounding.

        Block-diagonal stacking gives an exact TT representation of the sum,
        but with combined ranks ``r_a + r_b``. The result is then rounded to
        ``max(self.max_rank, other.max_rank)`` via TT-SVD recompression
        using ``self.tolerance`` as the relative singular-value cutoff.
        """
        from pychebyshev._algebra import _tt_add_cores, _tt_round_cores

        self._check_compatible_tt(other)

        stacked = _tt_add_cores(self._coeff_cores, other._coeff_cores)
        target_rank = max(self.max_rank, other.max_rank)
        rounded = _tt_round_cores(
            stacked, max_rank=target_rank, tolerance=self.tolerance
        )

        obj = self.__class__.__new__(self.__class__)
        obj.function = None
        obj.num_dimensions = self.num_dimensions
        obj.domain = list(self.domain)
        obj.n_nodes = list(self.n_nodes)
        obj.max_rank = target_rank
        obj.tolerance = self.tolerance
        obj.max_sweeps = self.max_sweeps
        obj.max_derivative_order = self.max_derivative_order
        obj.additional_data = self.additional_data
        obj.descriptor = self.descriptor
        obj.method = self.method
        obj._coeff_cores = rounded
        obj._tt_ranks = (
            [c.shape[0] for c in rounded] + [rounded[-1].shape[2]]
        )
        obj._built = True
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
        obj.num_dimensions = self.num_dimensions
        obj.domain = list(self.domain)
        obj.n_nodes = list(self.n_nodes)
        obj.max_rank = self.max_rank
        obj.tolerance = self.tolerance
        obj.max_sweeps = self.max_sweeps
        obj.max_derivative_order = self.max_derivative_order
        obj.additional_data = self.additional_data
        obj.descriptor = self.descriptor
        obj.method = self.method
        obj._coeff_cores = new_cores
        obj._tt_ranks = list(self._tt_ranks)
        obj._built = True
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
        obj.num_dimensions = self.num_dimensions
        obj.domain = list(self.domain)
        obj.n_nodes = list(self.n_nodes)
        obj.max_rank = self.max_rank
        obj.tolerance = self.tolerance
        obj.max_sweeps = self.max_sweeps
        obj.max_derivative_order = self.max_derivative_order
        obj.additional_data = self.additional_data
        obj.descriptor = self.descriptor
        obj.method = self.method
        obj._coeff_cores = new_cores
        obj._tt_ranks = list(self._tt_ranks)
        obj._built = True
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

    def __iadd__(self, other) -> ChebyshevTT:
        """In-place addition: ``tt += other`` (returns new object)."""
        return self + other

    def __isub__(self, other) -> ChebyshevTT:
        """In-place subtraction: ``tt -= other`` (returns new object)."""
        return self - other

    def __imul__(self, scalar) -> ChebyshevTT:
        """In-place scalar multiplication: ``tt *= scalar`` (returns new object)."""
        return self * scalar

    def __itruediv__(self, scalar) -> ChebyshevTT:
        """In-place scalar division: ``tt /= scalar`` (returns new object)."""
        return self / scalar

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
