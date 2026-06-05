#include "metal_context.hpp"
#include "metal_qmatvec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mach-o/dyld.h>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Options {
    uint32_t n = 4096;
    uint32_t k = 4096;
    std::string kernel = "naive";
    uint32_t reps = 50;
    uint32_t seed = 1234;
    bool validate = true;
};

struct CorrectnessMetrics {
    double max_abs_err = 0.0;
    double rmse = 0.0;
    double max_ref_abs = 0.0;
    bool passed = false;
};

struct LatencyMetrics {
    double best_ms = 0.0;
    double avg_ms = 0.0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
};

void usage(const char *argv0) {
    std::cerr
        << "Usage: " << argv0 << " [options]\n\n"
        << "Options:\n"
        << "  --n OUTPUT_ROWS\n"
        << "  --k INPUT_COLUMNS        must be a multiple of 32\n"
        << "  --kernel naive|rowgroup\n"
        << "  --reps TIMING_REPS\n"
        << "  --seed RANDOM_SEED\n"
        << "  --no-validate\n"
        << "  --help\n";
}

uint32_t parse_u32(const char *value, const std::string &name) {
    char *end = nullptr;
    unsigned long parsed = std::strtoul(value, &end, 10);
    if (end == value || *end != '\0' || parsed > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("invalid value for " + name + ": " + value);
    }
    return static_cast<uint32_t>(parsed);
}

Options parse_options(int argc, char **argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto require_value = [&](const std::string &name) -> const char * {
            if (i + 1 >= argc) {
                throw std::runtime_error(name + " requires a value");
            }
            return argv[++i];
        };

        if (arg == "--n") {
            options.n = parse_u32(require_value(arg), arg);
        } else if (arg == "--k") {
            options.k = parse_u32(require_value(arg), arg);
        } else if (arg == "--kernel") {
            options.kernel = require_value(arg);
        } else if (arg == "--reps") {
            options.reps = parse_u32(require_value(arg), arg);
        } else if (arg == "--seed") {
            options.seed = parse_u32(require_value(arg), arg);
        } else if (arg == "--no-validate") {
            options.validate = false;
        } else if (arg == "--help" || arg == "-h") {
            usage(argv[0]);
            std::exit(0);
        } else {
            throw std::runtime_error("unknown option: " + arg);
        }
    }

    if (options.n == 0) {
        throw std::runtime_error("--n must be greater than zero");
    }
    if (options.k == 0 || options.k % metalq4::kQ40BlockSize != 0) {
        throw std::runtime_error("--k must be greater than zero and a multiple of 32");
    }
    if (options.reps == 0) {
        throw std::runtime_error("--reps must be greater than zero");
    }
    (void)metalq4::parse_kernel_name(options.kernel);
    return options;
}

uint16_t fp32_to_fp16_bits(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));

    const uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t mantissa = bits & 0x007fffffu;
    int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xffu) - 127;

    if (exponent == 128) {
        if (mantissa == 0) {
            return static_cast<uint16_t>(sign | 0x7c00u);
        }
        return static_cast<uint16_t>(sign | 0x7c00u | (mantissa >> 13) | 1u);
    }

    int32_t half_exponent = exponent + 15;
    if (half_exponent >= 31) {
        return static_cast<uint16_t>(sign | 0x7c00u);
    }

    if (half_exponent <= 0) {
        if (half_exponent < -10) {
            return static_cast<uint16_t>(sign);
        }

        mantissa |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - half_exponent);
        uint32_t half_mantissa = mantissa >> shift;
        const uint32_t round_bit = (mantissa >> (shift - 1)) & 1u;
        half_mantissa += round_bit;
        return static_cast<uint16_t>(sign | half_mantissa);
    }

    uint32_t half_mantissa = mantissa >> 13;
    if ((mantissa & 0x00001000u) != 0) {
        ++half_mantissa;
        if (half_mantissa == 0x400u) {
            half_mantissa = 0;
            ++half_exponent;
            if (half_exponent >= 31) {
                return static_cast<uint16_t>(sign | 0x7c00u);
            }
        }
    }

    return static_cast<uint16_t>(sign |
                                 (static_cast<uint32_t>(half_exponent) << 10) |
                                 half_mantissa);
}

float fp16_bits_to_fp32(uint16_t half) {
    const uint32_t sign = (static_cast<uint32_t>(half & 0x8000u)) << 16;
    uint32_t exponent = (half >> 10) & 0x1fu;
    uint32_t mantissa = half & 0x03ffu;
    uint32_t bits = 0;

    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            exponent = 1;
            while ((mantissa & 0x0400u) == 0) {
                mantissa <<= 1;
                --exponent;
            }
            mantissa &= 0x03ffu;
            bits = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
        }
    } else if (exponent == 31) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
    }

    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

std::vector<float> make_random_vector(size_t count, std::mt19937 &rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> values(count);
    for (float &value : values) {
        value = dist(rng);
    }
    return values;
}

std::vector<uint8_t> quantize_q4_0(const std::vector<float> &weights,
                                   uint32_t n,
                                   uint32_t k) {
    const uint32_t blocks_per_row = k / metalq4::kQ40BlockSize;
    std::vector<uint8_t> qweights(static_cast<size_t>(n) * blocks_per_row *
                                  metalq4::kQ40BlockBytes);

    for (uint32_t row = 0; row < n; ++row) {
        for (uint32_t block = 0; block < blocks_per_row; ++block) {
            const size_t w_base = static_cast<size_t>(row) * k +
                                  static_cast<size_t>(block) * metalq4::kQ40BlockSize;
            const size_t q_base = (static_cast<size_t>(row) * blocks_per_row + block) *
                                  metalq4::kQ40BlockBytes;

            float max_abs = 0.0f;
            float max_value = 0.0f;
            for (uint32_t i = 0; i < metalq4::kQ40BlockSize; ++i) {
                const float value = weights[w_base + i];
                const float abs_value = std::fabs(value);
                if (abs_value > max_abs) {
                    max_abs = abs_value;
                    max_value = value;
                }
            }

            const float d = max_value / -8.0f;
            const float id = d == 0.0f ? 0.0f : 1.0f / d;
            const uint16_t d_bits = fp32_to_fp16_bits(d);
            qweights[q_base] = static_cast<uint8_t>(d_bits & 0xffu);
            qweights[q_base + 1] = static_cast<uint8_t>(d_bits >> 8);

            for (uint32_t i = 0; i < 16; ++i) {
                const float x0 = weights[w_base + i] * id;
                const float x1 = weights[w_base + 16 + i] * id;
                const int q0 = std::clamp(static_cast<int>(x0 + 8.5f), 0, 15);
                const int q1 = std::clamp(static_cast<int>(x1 + 8.5f), 0, 15);
                qweights[q_base + 2 + i] = static_cast<uint8_t>(q0 | (q1 << 4));
            }
        }
    }

    return qweights;
}

std::vector<float> cpu_q4_0_matvec(const std::vector<uint8_t> &qweights,
                                   const std::vector<float> &x,
                                   uint32_t n,
                                   uint32_t k) {
    const uint32_t blocks_per_row = k / metalq4::kQ40BlockSize;
    std::vector<float> y(n, 0.0f);

    for (uint32_t row = 0; row < n; ++row) {
        float acc = 0.0f;
        for (uint32_t block = 0; block < blocks_per_row; ++block) {
            const size_t q_base = (static_cast<size_t>(row) * blocks_per_row + block) *
                                  metalq4::kQ40BlockBytes;
            const uint16_t d_bits = static_cast<uint16_t>(qweights[q_base]) |
                                    (static_cast<uint16_t>(qweights[q_base + 1]) << 8);
            const float d = fp16_bits_to_fp32(d_bits);
            const uint32_t x_base = block * metalq4::kQ40BlockSize;

            for (uint32_t i = 0; i < 16; ++i) {
                const uint8_t packed = qweights[q_base + 2 + i];
                const float w0 = static_cast<float>(static_cast<int>(packed & 0x0f) - 8) * d;
                const float w1 = static_cast<float>(static_cast<int>(packed >> 4) - 8) * d;
                acc += w0 * x[x_base + i];
                acc += w1 * x[x_base + 16 + i];
            }
        }
        y[row] = acc;
    }

    return y;
}

CorrectnessMetrics compare_outputs(const std::vector<float> &ref,
                                   const std::vector<float> &got) {
    if (ref.size() != got.size()) {
        throw std::runtime_error("cannot compare outputs with different lengths");
    }

    CorrectnessMetrics metrics;
    double sum_sq = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double diff = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        metrics.max_abs_err = std::max(metrics.max_abs_err, std::fabs(diff));
        metrics.max_ref_abs = std::max(metrics.max_ref_abs, std::fabs(static_cast<double>(ref[i])));
        sum_sq += diff * diff;
    }
    metrics.rmse = std::sqrt(sum_sq / static_cast<double>(ref.size()));

    const double tolerance = 5.0e-3 * std::max(1.0, metrics.max_ref_abs);
    metrics.passed = metrics.max_abs_err <= tolerance;
    return metrics;
}

double percentile(std::vector<double> sorted, double p) {
    if (sorted.empty()) {
        return 0.0;
    }
    std::sort(sorted.begin(), sorted.end());
    const double rank = p * static_cast<double>(sorted.size() - 1);
    const size_t lower = static_cast<size_t>(std::floor(rank));
    const size_t upper = static_cast<size_t>(std::ceil(rank));
    if (lower == upper) {
        return sorted[lower];
    }
    const double weight = rank - static_cast<double>(lower);
    return sorted[lower] * (1.0 - weight) + sorted[upper] * weight;
}

LatencyMetrics summarize_latency(const std::vector<double> &latency_ms) {
    LatencyMetrics metrics;
    metrics.best_ms = *std::min_element(latency_ms.begin(), latency_ms.end());
    metrics.avg_ms = std::accumulate(latency_ms.begin(), latency_ms.end(), 0.0) /
                     static_cast<double>(latency_ms.size());
    metrics.p50_ms = percentile(latency_ms, 0.50);
    metrics.p95_ms = percentile(latency_ms, 0.95);
    return metrics;
}

std::filesystem::path executable_dir(const char *argv0) {
    char buffer[4096];
    uint32_t size = sizeof(buffer);
    if (_NSGetExecutablePath(buffer, &size) == 0) {
        return std::filesystem::weakly_canonical(buffer).parent_path();
    }
    return std::filesystem::weakly_canonical(argv0).parent_path();
}

std::string find_shader_directory(const char *argv0) {
    std::vector<std::filesystem::path> candidates;
    candidates.emplace_back("shaders/metal");
    const std::filesystem::path exe_dir = executable_dir(argv0);
    candidates.emplace_back(exe_dir / "shaders/metal");
    candidates.emplace_back(exe_dir / "../shaders/metal");
#ifdef METAL_Q4_SOURCE_DIR
    candidates.emplace_back(std::filesystem::path(METAL_Q4_SOURCE_DIR) / "shaders/metal");
#endif

    for (const auto &candidate : candidates) {
        if (std::filesystem::exists(candidate / "q4_0_matvec_naive.metal") &&
            std::filesystem::exists(candidate / "q4_0_matvec_rowgroup.metal")) {
            return candidate.string();
        }
    }

    throw std::runtime_error("could not locate shaders/metal directory");
}

std::string mib(size_t bytes) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(2)
        << static_cast<double>(bytes) / (1024.0 * 1024.0) << " MiB";
    return out.str();
}

} // namespace

int main(int argc, char **argv) {
    try {
        const Options options = parse_options(argc, argv);
        const metalq4::MetalQ4Kernel kernel = metalq4::parse_kernel_name(options.kernel);

        metalq4::MetalContext context;
        const std::string shader_dir = find_shader_directory(argv[0]);
        metalq4::MetalQ4Matvec matvec(context, options.n, options.k, kernel, shader_dir);

        std::mt19937 rng(options.seed);
        std::vector<float> weights =
            make_random_vector(static_cast<size_t>(options.n) * options.k, rng);
        std::vector<float> x = make_random_vector(options.k, rng);
        std::vector<uint8_t> qweights = quantize_q4_0(weights, options.n, options.k);
        weights.clear();
        weights.shrink_to_fit();

        std::vector<float> reference;
        if (options.validate) {
            reference = cpu_q4_0_matvec(qweights, x, options.n, options.k);
        }

        metalq4::MetalQ4MatvecResult result = matvec.run(qweights, x, options.reps);

        CorrectnessMetrics correctness;
        if (options.validate) {
            correctness = compare_outputs(reference, result.y);
        }

        const LatencyMetrics latency = summarize_latency(result.latency_ms);
        const size_t qweight_bytes = qweights.size();
        const size_t x_bytes = x.size() * sizeof(float);
        const size_t y_bytes = static_cast<size_t>(options.n) * sizeof(float);
        const size_t buffer_footprint = qweight_bytes + x_bytes + y_bytes;
        const double logical_bytes =
            static_cast<double>(qweight_bytes) +
            static_cast<double>(static_cast<uint64_t>(options.n) * options.k) * sizeof(float) +
            static_cast<double>(y_bytes);
        const double rows_per_sec = static_cast<double>(options.n) / (latency.p50_ms / 1000.0);
        const double bandwidth_gbps = logical_bytes / (latency.p50_ms / 1000.0) / 1.0e9;

        std::cout << std::fixed << std::setprecision(6);
        std::cout << "Metal Q4_0 matvec\n";
        std::cout << "  device: " << context.device_name() << "\n";
        std::cout << "  shape: N=" << options.n << " K=" << options.k << "\n";
        std::cout << "  kernel: " << metalq4::to_string(kernel) << "\n";
        std::cout << "  reps: " << options.reps << "\n";
        std::cout << "  timing_source: " << result.timing_source << "\n";
        std::cout << "  shader_dir: " << shader_dir << "\n\n";

        if (options.validate) {
            std::cout << "correctness\n";
            std::cout << "  max_abs_err: " << correctness.max_abs_err << "\n";
            std::cout << "  RMSE: " << correctness.rmse << "\n";
            std::cout << "  validation: " << (correctness.passed ? "PASS" : "FAIL") << "\n\n";
        } else {
            std::cout << "correctness\n";
            std::cout << "  validation: skipped (--no-validate)\n\n";
        }

        std::cout << "performance\n";
        std::cout << "  best_latency_ms: " << latency.best_ms << "\n";
        std::cout << "  avg_latency_ms: " << latency.avg_ms << "\n";
        std::cout << "  p50_latency_ms: " << latency.p50_ms << "\n";
        std::cout << "  p95_latency_ms: " << latency.p95_ms << "\n";
        std::cout << "  rows_per_sec: " << rows_per_sec << "\n";
        std::cout << "  effective_memory_bandwidth_GBps: " << bandwidth_gbps << "\n";
        std::cout << "  bits_per_weight: " << metalq4::kQ40BitsPerWeight << "\n";
        std::cout << "  qweight_bytes: " << qweight_bytes << "\n";
        std::cout << "  approximate_buffer_footprint: " << mib(buffer_footprint) << "\n";

        return options.validate && !correctness.passed ? 2 : 0;
    } catch (const std::exception &error) {
        std::cerr << "error: " << error.what() << "\n\n";
        usage(argv[0]);
        return 1;
    }
}
