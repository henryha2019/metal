#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace metalq4 {

class MetalContext;

constexpr uint32_t kQ40BlockSize = 32;
constexpr uint32_t kQ40BlockBytes = 18;
constexpr double kQ40BitsPerWeight = 4.5;

enum class MetalQ4Kernel {
    Naive,
    Rowgroup,
};

const char *to_string(MetalQ4Kernel kernel);
MetalQ4Kernel parse_kernel_name(const std::string &name);

struct MetalQ4MatvecResult {
    std::vector<float> y;
    std::vector<double> latency_ms;
    std::string timing_source;
};

class MetalQ4Matvec {
public:
    MetalQ4Matvec(MetalContext &context,
                  uint32_t n,
                  uint32_t k,
                  MetalQ4Kernel kernel,
                  std::string shader_directory);
    ~MetalQ4Matvec();

    MetalQ4Matvec(const MetalQ4Matvec &) = delete;
    MetalQ4Matvec &operator=(const MetalQ4Matvec &) = delete;

    MetalQ4MatvecResult run(const std::vector<uint8_t> &qweights,
                            const std::vector<float> &x,
                            uint32_t reps);

    size_t expected_weight_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace metalq4
