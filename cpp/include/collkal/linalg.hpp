#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace collkal::linalg {

struct Matrix {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<double> data;

    Matrix() = default;
    Matrix(std::size_t r, std::size_t c, double fill = 0.0)
        : rows(r), cols(c), data(r * c, fill) {}

    double& operator()(std::size_t r, std::size_t c) noexcept {
        return data[r * cols + c];
    }

    double operator()(std::size_t r, std::size_t c) const noexcept {
        return data[r * cols + c];
    }

    static Matrix identity(std::size_t n) {
        Matrix m(n, n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            m(i, i) = 1.0;
        }
        return m;
    }

    static Matrix from_rows(const std::vector<std::vector<float>>& rows_vec) {
        if (rows_vec.empty()) {
            return {};
        }
        const std::size_t r = rows_vec.size();
        const std::size_t c = rows_vec.front().size();
        Matrix out(r, c, 0.0);
        for (std::size_t i = 0; i < r; ++i) {
            if (rows_vec[i].size() != c) {
                throw std::invalid_argument("Jagged rows in Matrix::from_rows");
            }
            for (std::size_t j = 0; j < c; ++j) {
                out(i, j) = static_cast<double>(rows_vec[i][j]);
            }
        }
        return out;
    }

    Matrix transpose() const {
        Matrix out(cols, rows, 0.0);
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t c = 0; c < cols; ++c) {
                out(c, r) = (*this)(r, c);
            }
        }
        return out;
    }

    double frobenius_norm() const noexcept {
        double sum = 0.0;
        for (double v : data) {
            sum += v * v;
        }
        return std::sqrt(sum);
    }

    double trace() const {
        if (rows != cols) {
            throw std::invalid_argument("Trace requires a square matrix");
        }
        double sum = 0.0;
        for (std::size_t i = 0; i < rows; ++i) {
            sum += (*this)(i, i);
        }
        return sum;
    }
};

inline Matrix matmul(const Matrix& a, const Matrix& b) {
    if (a.cols != b.rows) {
        throw std::invalid_argument("Matrix dimension mismatch in matmul");
    }
    Matrix out(a.rows, b.cols, 0.0);
    for (std::size_t i = 0; i < a.rows; ++i) {
        for (std::size_t k = 0; k < a.cols; ++k) {
            const double aik = a(i, k);
            for (std::size_t j = 0; j < b.cols; ++j) {
                out(i, j) += aik * b(k, j);
            }
        }
    }
    return out;
}

inline std::vector<double> matvec(const Matrix& a, const std::vector<double>& x) {
    if (a.cols != x.size()) {
        throw std::invalid_argument("Matrix/vector dimension mismatch in matvec");
    }
    std::vector<double> out(a.rows, 0.0);
    for (std::size_t i = 0; i < a.rows; ++i) {
        double sum = 0.0;
        for (std::size_t j = 0; j < a.cols; ++j) {
            sum += a(i, j) * x[j];
        }
        out[i] = sum;
    }
    return out;
}

inline std::vector<double> column_means(const Matrix& x) {
    std::vector<double> means(x.cols, 0.0);
    if (x.rows == 0) {
        return means;
    }
    for (std::size_t r = 0; r < x.rows; ++r) {
        for (std::size_t c = 0; c < x.cols; ++c) {
            means[c] += x(r, c);
        }
    }
    const double inv = 1.0 / static_cast<double>(x.rows);
    for (double& m : means) {
        m *= inv;
    }
    return means;
}

inline Matrix center_columns(const Matrix& x, const std::vector<double>& means) {
    if (means.size() != x.cols) {
        throw std::invalid_argument("Mean vector length mismatch");
    }
    Matrix out(x.rows, x.cols, 0.0);
    for (std::size_t r = 0; r < x.rows; ++r) {
        for (std::size_t c = 0; c < x.cols; ++c) {
            out(r, c) = x(r, c) - means[c];
        }
    }
    return out;
}

inline Matrix covariance_matrix(const Matrix& x, bool sample = true) {
    if (x.rows < 2 || x.cols == 0) {
        throw std::invalid_argument("Covariance requires at least 2 rows and 1 column");
    }
    const auto means = column_means(x);
    const auto centered = center_columns(x, means);
    const auto ct = centered.transpose();
    Matrix cov = matmul(ct, centered);
    const double denom = static_cast<double>(sample ? (x.rows - 1) : x.rows);
    const double inv = 1.0 / denom;
    for (double& v : cov.data) {
        v *= inv;
    }
    return cov;
}

inline Matrix cholesky(const Matrix& a) {
    if (a.rows != a.cols) {
        throw std::invalid_argument("Cholesky requires a square matrix");
    }
    const std::size_t n = a.rows;
    Matrix l(n, n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            double sum = a(i, j);
            for (std::size_t k = 0; k < j; ++k) {
                sum -= l(i, k) * l(j, k);
            }
            if (i == j) {
                if (sum <= 0.0) {
                    throw std::runtime_error("Matrix is not positive definite");
                }
                l(i, j) = std::sqrt(sum);
            } else {
                l(i, j) = sum / l(j, j);
            }
        }
    }
    return l;
}

inline std::vector<double> solve_cholesky(const Matrix& a, const std::vector<double>& b) {
    if (a.rows != a.cols || a.rows != b.size()) {
        throw std::invalid_argument("Dimension mismatch in solve_cholesky");
    }
    const std::size_t n = a.rows;
    const Matrix l = cholesky(a);
    std::vector<double> y(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        double sum = b[i];
        for (std::size_t k = 0; k < i; ++k) {
            sum -= l(i, k) * y[k];
        }
        y[i] = sum / l(i, i);
    }
    std::vector<double> x(n, 0.0);
    for (std::size_t i = n; i-- > 0;) {
        double sum = y[i];
        for (std::size_t k = i + 1; k < n; ++k) {
            sum -= l(k, i) * x[k];
        }
        x[i] = sum / l(i, i);
    }
    return x;
}

inline std::vector<double> ridge_regression(
    const Matrix& x,
    const std::vector<double>& y,
    double alpha = 1e-4) {
    if (x.rows != y.size()) {
        throw std::invalid_argument("Row count mismatch in ridge_regression");
    }
    const Matrix xt = x.transpose();
    Matrix xtx = matmul(xt, x);
    for (std::size_t i = 0; i < xtx.rows; ++i) {
        xtx(i, i) += alpha;
    }
    const std::vector<double> xty = matvec(xt, y);
    return solve_cholesky(xtx, xty);
}

struct EigenPair {
    double value = 0.0;
    std::vector<double> vector;
};

inline EigenPair power_iteration(
    const Matrix& a,
    std::size_t max_iters = 200,
    double tol = 1e-9,
    std::uint64_t seed = 42) {
    if (a.rows != a.cols || a.rows == 0) {
        throw std::invalid_argument("power_iteration requires a non-empty square matrix");
    }
    const std::size_t n = a.rows;
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> dist(0.0, 1.0);
    std::vector<double> v(n, 0.0);
    double norm = 0.0;
    for (double& x : v) {
        x = dist(rng);
        norm += x * x;
    }
    norm = std::sqrt(norm);
    for (double& x : v) {
        x /= norm;
    }
    double eigenvalue = 0.0;
    for (std::size_t iter = 0; iter < max_iters; ++iter) {
        auto w = matvec(a, v);
        double wnorm = 0.0;
        for (double x : w) {
            wnorm += x * x;
        }
        wnorm = std::sqrt(wnorm);
        if (wnorm <= 1e-15) {
            break;
        }
        for (double& x : w) {
            x /= wnorm;
        }
        double next_val = 0.0;
        const auto aw = matvec(a, w);
        for (std::size_t i = 0; i < n; ++i) {
            next_val += w[i] * aw[i];
        }
        double diff = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double d = w[i] - v[i];
            diff += d * d;
        }
        v = std::move(w);
        if (std::abs(next_val - eigenvalue) < tol && std::sqrt(diff) < tol) {
            eigenvalue = next_val;
            break;
        }
        eigenvalue = next_val;
    }
    return {eigenvalue, std::move(v)};
}

inline std::vector<EigenPair> top_eigenpairs(
    const Matrix& symmetric,
    std::size_t k,
    std::size_t max_iters = 200,
    std::uint64_t seed = 42) {
    if (symmetric.rows != symmetric.cols) {
        throw std::invalid_argument("top_eigenpairs requires a square matrix");
    }
    const std::size_t count = std::min(k, symmetric.rows);
    Matrix deflated = symmetric;
    std::vector<EigenPair> pairs;
    pairs.reserve(count);
    for (std::size_t c = 0; c < count; ++c) {
        auto ep = power_iteration(deflated, max_iters, 1e-9, seed + c * 97);
        for (std::size_t i = 0; i < deflated.rows; ++i) {
            for (std::size_t j = 0; j < deflated.cols; ++j) {
                deflated(i, j) -= ep.value * ep.vector[i] * ep.vector[j];
            }
        }
        pairs.push_back(std::move(ep));
    }
    return pairs;
}

inline Matrix pca_project(
    const std::vector<std::vector<float>>& vectors,
    std::size_t target_dim) {
    if (vectors.empty() || target_dim == 0) {
        return {};
    }
    const Matrix x = Matrix::from_rows(vectors);
    const auto means = column_means(x);
    const Matrix centered = center_columns(x, means);
    const Matrix cov = covariance_matrix(centered, x.rows > 1);
    const std::size_t k = std::min(target_dim, x.cols);
    const auto pairs = top_eigenpairs(cov, k);
    Matrix basis(x.cols, k, 0.0);
    for (std::size_t c = 0; c < k; ++c) {
        for (std::size_t r = 0; r < x.cols; ++r) {
            basis(r, c) = pairs[c].vector[r];
        }
    }
    return matmul(centered, basis);
}

class RandomProjector {
public:
    RandomProjector(std::size_t input_dim, std::size_t output_dim, std::uint64_t seed = 1337)
        : input_dim_(input_dim), output_dim_(output_dim), weights_(output_dim, input_dim, 0.0) {
        if (input_dim == 0 || output_dim == 0) {
            throw std::invalid_argument("RandomProjector dimensions must be positive");
        }
        std::mt19937_64 rng(seed);
        std::normal_distribution<double> dist(0.0, 1.0 / std::sqrt(static_cast<double>(output_dim)));
        for (double& w : weights_.data) {
            w = dist(rng);
        }
    }

    std::size_t input_dim() const noexcept { return input_dim_; }
    std::size_t output_dim() const noexcept { return output_dim_; }

    std::vector<float> project(const std::vector<float>& vec) const {
        if (vec.size() != input_dim_) {
            throw std::invalid_argument("Input vector dimension mismatch");
        }
        std::vector<float> out(output_dim_, 0.0f);
        for (std::size_t r = 0; r < output_dim_; ++r) {
            double sum = 0.0;
            for (std::size_t c = 0; c < input_dim_; ++c) {
                sum += weights_(r, c) * static_cast<double>(vec[c]);
            }
            out[r] = static_cast<float>(sum);
        }
        return out;
    }

    std::vector<std::vector<float>> project_batch(
        const std::vector<std::vector<float>>& vectors) const {
        std::vector<std::vector<float>> out;
        out.reserve(vectors.size());
        for (const auto& v : vectors) {
            out.push_back(project(v));
        }
        return out;
    }

private:
    std::size_t input_dim_;
    std::size_t output_dim_;
    Matrix weights_;
};

}  // namespace collkal::linalg
