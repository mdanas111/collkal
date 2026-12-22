#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace collkal::telemetry {

struct HistogramSnapshot {
    std::string name;
    std::uint64_t count = 0;
    double mean = 0.0;
    double min_value = 0.0;
    double max_value = 0.0;
    double p50 = 0.0;
    double p90 = 0.0;
    double p95 = 0.0;
    double p99 = 0.0;
};

class LatencyHistogram {
public:
    explicit LatencyHistogram(std::string name = "latency", std::size_t max_samples = 4096)
        : name_(std::move(name)), max_samples_(max_samples) {
        if (max_samples == 0) {
            throw std::invalid_argument("max_samples must be positive");
        }
    }

    void observe(double value) {
        std::lock_guard<std::mutex> lock(mu_);
        if (samples_.size() >= max_samples_) {
            samples_.pop_front();
        }
        samples_.push_back(value);
        ++count_;
        total_ += value;
        min_v_ = std::min(min_v_, value);
        max_v_ = std::max(max_v_, value);
    }

    HistogramSnapshot snapshot() const {
        std::lock_guard<std::mutex> lock(mu_);
        HistogramSnapshot snap;
        snap.name = name_;
        snap.count = count_;
        if (count_ == 0) {
            return snap;
        }
        snap.mean = total_ / static_cast<double>(count_);
        snap.min_value = min_v_;
        snap.max_value = max_v_;
        std::vector<double> sorted(samples_.begin(), samples_.end());
        std::sort(sorted.begin(), sorted.end());
        auto pct = [&](double p) -> double {
            const double idx = (p / 100.0) * static_cast<double>(sorted.size() - 1);
            const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
            const std::size_t hi = static_cast<std::size_t>(std::ceil(idx));
            if (lo == hi) return sorted[lo];
            const double frac = idx - static_cast<double>(lo);
            return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
        };
        snap.p50 = pct(50.0);
        snap.p90 = pct(90.0);
        snap.p95 = pct(95.0);
        snap.p99 = pct(99.0);
        return snap;
    }

    void reset() {
        std::lock_guard<std::mutex> lock(mu_);
        samples_.clear();
        count_ = 0;
        total_ = 0.0;
        min_v_ = std::numeric_limits<double>::infinity();
        max_v_ = -std::numeric_limits<double>::infinity();
    }

private:
    std::string name_;
    std::size_t max_samples_;
    mutable std::mutex mu_;
    std::deque<double> samples_;
    std::uint64_t count_ = 0;
    double total_ = 0.0;
    double min_v_ = std::numeric_limits<double>::infinity();
    double max_v_ = -std::numeric_limits<double>::infinity();
};

class ScopedTimer {
public:
    explicit ScopedTimer(LatencyHistogram& hist)
        : hist_(hist), start_(std::chrono::steady_clock::now()) {}

    ~ScopedTimer() {
        const auto elapsed = std::chrono::steady_clock::now() - start_;
        const double ms = std::chrono::duration<double, std::milli>(elapsed).count();
        hist_.observe(ms);
    }

    ScopedTimer(const ScopedTimer&) = delete;
    ScopedTimer& operator=(const ScopedTimer&) = delete;

private:
    LatencyHistogram& hist_;
    std::chrono::steady_clock::time_point start_;
};

class MetricsRegistry {
public:
    std::int64_t inc(const std::string& name, std::int64_t delta = 1) {
        std::lock_guard<std::mutex> lock(mu_);
        return (counters_[name] += delta);
    }

    void set_gauge(const std::string& name, double value) {
        std::lock_guard<std::mutex> lock(mu_);
        gauges_[name] = value;
    }

    LatencyHistogram& histogram(const std::string& name, std::size_t max_samples = 4096) {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = histograms_.find(name);
        if (it == histograms_.end()) {
            it = histograms_.emplace(name, std::make_unique<LatencyHistogram>(name, max_samples)).first;
        }
        return *(it->second);
    }

    std::string to_json() const {
        std::lock_guard<std::mutex> lock(mu_);
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(4);
        oss << "{\"counters\":{";
        bool first = true;
        for (const auto& [k, v] : counters_) {
            if (!first) oss << ',';
            first = false;
            oss << '"' << k << "\":" << v;
        }
        oss << "},\"gauges\":{";
        first = true;
        for (const auto& [k, v] : gauges_) {
            if (!first) oss << ',';
            first = false;
            oss << '"' << k << "\":" << v;
        }
        oss << "},\"histograms\":{";
        first = true;
        for (const auto& [k, ptr] : histograms_) {
            if (!first) oss << ',';
            first = false;
            const auto snap = ptr->snapshot();
            oss << '"' << k << "\":{\"count\":" << snap.count
                << ",\"mean_ms\":" << snap.mean
                << ",\"p50_ms\":" << snap.p50
                << ",\"p95_ms\":" << snap.p95
                << ",\"p99_ms\":" << snap.p99 << '}';
        }
        oss << "}}";
        return oss.str();
    }

private:
    mutable std::mutex mu_;
    std::unordered_map<std::string, std::int64_t> counters_;
    std::unordered_map<std::string, double> gauges_;
    std::unordered_map<std::string, std::unique_ptr<LatencyHistogram>> histograms_;
};

}  // namespace collkal::telemetry
