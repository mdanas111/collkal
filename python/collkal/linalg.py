"""Pure-Python numerical linear algebra toolkit for Collkal."""

from __future__ import annotations

import math
import random
from typing import Sequence

Vector = list[float]
Matrix = list[list[float]]


def zeros(rows: int, cols: int) -> Matrix:
    return [[0.0] * cols for _ in range(rows)]


def identity(size: int) -> Matrix:
    mat = zeros(size, size)
    for i in range(size):
        mat[i][i] = 1.0
    return mat


def transpose(mat: Sequence[Sequence[float]]) -> Matrix:
    if not mat:
        return []
    rows = len(mat)
    cols = len(mat[0])
    return [[float(mat[r][c]) for r in range(rows)] for c in range(cols)]


def matmul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Matrix:
    if not a or not b:
        return []
    m, k_a = len(a), len(a[0])
    k_b, n = len(b), len(b[0])
    if k_a != k_b:
        raise ValueError(f"Incompatible shapes for matmul: ({m},{k_a}) x ({k_b},{n})")
    out = zeros(m, n)
    for i in range(m):
        row_a = a[i]
        row_out = out[i]
        for p in range(k_a):
            ap = float(row_a[p])
            if ap == 0.0:
                continue
            row_b = b[p]
            for j in range(n):
                row_out[j] += ap * float(row_b[j])
    return out


def matvec(mat: Sequence[Sequence[float]], vec: Sequence[float]) -> Vector:
    if not mat:
        return []
    cols = len(mat[0])
    if cols != len(vec):
        raise ValueError(f"Shape mismatch: ({len(mat)},{cols}) x ({len(vec)},)")
    return [sum(float(a) * float(b) for a, b in zip(row, vec)) for row in mat]


def vec_add(a: Sequence[float], b: Sequence[float]) -> Vector:
    return [float(x) + float(y) for x, y in zip(a, b)]


def vec_sub(a: Sequence[float], b: Sequence[float]) -> Vector:
    return [float(x) - float(y) for x, y in zip(a, b)]


def vec_scale(a: Sequence[float], s: float) -> Vector:
    return [float(x) * s for x in a]


def vec_dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(float(x) * float(y) for x, y in zip(a, b))


def vec_norm(a: Sequence[float]) -> float:
    return math.sqrt(vec_dot(a, a))


def vec_normalize(a: Sequence[float]) -> Vector:
    n = vec_norm(a)
    if n <= 1e-18:
        return [0.0 for _ in a]
    return vec_scale(a, 1.0 / n)


def weighted_average(vectors: Sequence[Sequence[float]], weights: Sequence[float] | None = None) -> Vector:
    if not vectors:
        return []
    dim = len(vectors[0])
    if weights is None:
        inv = 1.0 / len(vectors)
        out = [0.0] * dim
        for v in vectors:
            for d in range(dim):
                out[d] += float(v[d])
        return [x * inv for x in out]
    total_w = sum(float(w) for w in weights)
    if total_w <= 1e-18:
        raise ValueError("Sum of weights must be positive")
    out = [0.0] * dim
    for v, w in zip(vectors, weights):
        fw = float(w)
        for d in range(dim):
            out[d] += float(v[d]) * fw
    inv = 1.0 / total_w
    return [x * inv for x in out]


def column_means(mat: Sequence[Sequence[float]]) -> Vector:
    if not mat:
        return []
    n = len(mat)
    cols = len(mat[0])
    return [sum(float(row[c]) for row in mat) / n for c in range(cols)]


def column_stds(mat: Sequence[Sequence[float]]) -> Vector:
    if not mat:
        return []
    means = column_means(mat)
    n = len(mat)
    cols = len(mat[0])
    stds: Vector = []
    for c in range(cols):
        var = sum((float(row[c]) - means[c]) ** 2 for row in mat) / max(1, n)
        stds.append(math.sqrt(var))
    return stds


def standardize_matrix(mat: Sequence[Sequence[float]]) -> tuple[Matrix, Vector, Vector]:
    """Z-score normalize each column of a matrix."""
    means = column_means(mat)
    stds = [s if s > 1e-12 else 1.0 for s in column_stds(mat)]
    out = [[(float(row[c]) - means[c]) / stds[c] for c in range(len(means))] for row in mat]
    return out, means, stds


def covariance_matrix(mat: Sequence[Sequence[float]], *, ddof: int = 1) -> Matrix:
    if not mat:
        return []
    n = len(mat)
    dim = len(mat[0])
    means = column_means(mat)
    centered = [[float(row[d]) - means[d] for d in range(dim)] for row in mat]
    denom = max(1, n - ddof)
    cov = zeros(dim, dim)
    for row in centered:
        for i in range(dim):
            ri = row[i]
            for j in range(i, dim):
                cov[i][j] += ri * row[j]
    for i in range(dim):
        for j in range(i, dim):
            val = cov[i][j] / denom
            cov[i][j] = val
            cov[j][i] = val
    return cov


def gram_schmidt(vectors: Sequence[Sequence[float]]) -> Matrix:
    """Modified Gram-Schmidt orthonormalization."""
    basis: Matrix = []
    for raw in vectors:
        v = [float(x) for x in raw]
        for b in basis:
            proj = vec_dot(v, b)
            v = [vi - proj * bi for vi, bi in zip(v, b)]
        n = vec_norm(v)
        if n > 1e-10:
            basis.append(vec_scale(v, 1.0 / n))
    return basis


def cholesky_decompose(sym_pos_def: Sequence[Sequence[float]]) -> Matrix:
    """Compute lower-triangular Cholesky factor L such that A = L L^T."""
    n = len(sym_pos_def)
    low = zeros(n, n)
    for i in range(n):
        for j in range(i + 1):
            acc = sum(low[i][k] * low[j][k] for k in range(j))
            val = float(sym_pos_def[i][j]) - acc
            if i == j:
                if val <= 0.0:
                    raise ValueError("Matrix is not positive definite")
                low[i][j] = math.sqrt(val)
            else:
                low[i][j] = val / low[j][j]
    return low


def cholesky_solve(sym_pos_def: Sequence[Sequence[float]], rhs: Sequence[float]) -> Vector:
    """Solve Ax = b for symmetric positive-definite A via Cholesky factorization."""
    low = cholesky_decompose(sym_pos_def)
    n = len(low)
    y = [0.0] * n
    for i in range(n):
        acc = sum(low[i][k] * y[k] for k in range(i))
        y[i] = (float(rhs[i]) - acc) / low[i][i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        acc = sum(low[k][i] * x[k] for k in range(i + 1, n))
        x[i] = (y[i] - acc) / low[i][i]
    return x


def top_eigenpairs(
    sym_matrix: Sequence[Sequence[float]],
    *,
    num_components: int = 2,
    max_iters: int = 80,
    tol: float = 1e-9,
) -> list[tuple[float, Vector]]:
    """Estimate leading eigenpairs of a symmetric matrix using deflated power iteration."""
    n = len(sym_matrix)
    work = [[float(v) for v in row] for row in sym_matrix]
    pairs: list[tuple[float, Vector]] = []
    for comp in range(min(n, num_components)):
        v = vec_normalize([math.sin((i + 1.0) * (comp + 1.7)) + 0.5 for i in range(n)])
        eigval = 0.0
        for _ in range(max_iters):
            nxt = matvec(work, v)
            nn = vec_norm(nxt)
            if nn <= 1e-14:
                break
            nxt_unit = vec_scale(nxt, 1.0 / nn)
            eigval = vec_dot(nxt_unit, matvec(work, nxt_unit))
            diff = vec_norm(vec_sub(nxt_unit, v))
            v = nxt_unit
            if diff < tol:
                break
        pairs.append((eigval, v))
        for i in range(n):
            for j in range(n):
                work[i][j] -= eigval * v[i] * v[j]
    return pairs


def ridge_regression(
    x_mat: Sequence[Sequence[float]],
    y_vec: Sequence[float],
    *,
    alpha: float = 1e-3,
) -> Vector:
    """Solve regularized least squares min ||Xw - y||^2 + alpha ||w||^2."""
    xt = transpose(x_mat)
    xtx = matmul(xt, x_mat)
    for i in range(len(xtx)):
        xtx[i][i] += alpha
    xty = matvec(xt, y_vec)
    return cholesky_solve(xtx, xty)


def frobenius_norm(mat: Sequence[Sequence[float]]) -> float:
    return math.sqrt(sum(float(v) * float(v) for row in mat for v in row))


def matrix_trace(mat: Sequence[Sequence[float]]) -> float:
    return sum(float(mat[i][i]) for i in range(min(len(mat), len(mat[0]) if mat else 0)))


class RandomProjector:
    """Johnson-Lindenstrauss Gaussian random projection for dimensionality reduction."""

    def __init__(self, input_dim: int, output_dim: int, *, seed: int = 42) -> None:
        if input_dim <= 0 or output_dim <= 0:
            raise ValueError("Dimensions must be positive")
        self.input_dim = input_dim
        self.output_dim = output_dim
        rng = random.Random(seed)
        scale = 1.0 / math.sqrt(output_dim)
        self.matrix: Matrix = [
            [rng.gauss(0.0, scale) for _ in range(input_dim)]
            for _ in range(output_dim)
        ]

    def transform_one(self, vector: Sequence[float]) -> Vector:
        if len(vector) != self.input_dim:
            raise ValueError(f"Expected vector of length {self.input_dim}, got {len(vector)}")
        return matvec(self.matrix, vector)

    def transform(self, vectors: Sequence[Sequence[float]]) -> Matrix:
        return [self.transform_one(v) for v in vectors]

    def distortion_ratio(self, vectors: Sequence[Sequence[float]]) -> dict[str, float]:
        """Measure pairwise distance preservation ratio (projected / original)."""
        if len(vectors) < 2:
            return {"mean": 1.0, "min": 1.0, "max": 1.0}
        projected = self.transform(vectors)
        ratios: list[float] = []
        limit = min(len(vectors), 40)
        for i in range(limit):
            for j in range(i + 1, limit):
                orig = vec_norm(vec_sub(vectors[i], vectors[j]))
                if orig <= 1e-12:
                    continue
                proj = vec_norm(vec_sub(projected[i], projected[j]))
                ratios.append(proj / orig)
        if not ratios:
            return {"mean": 1.0, "min": 1.0, "max": 1.0}
        return {
            "mean": sum(ratios) / len(ratios),
            "min": min(ratios),
            "max": max(ratios),
        }
