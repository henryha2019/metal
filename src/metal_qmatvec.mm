#include "metal_qmatvec.hpp"

#include "metal_context.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace metalq4 {
namespace {

struct MatvecParams {
    uint32_t n;
    uint32_t k;
    uint32_t blocks_per_row;
    uint32_t block_stride;
    uint32_t rowgroup_size;
};

static_assert(sizeof(MatvecParams) == 20, "MSL parameter layout expects five uint32 fields");

std::string read_text_file(const std::filesystem::path &path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("failed to open Metal shader source: " + path.string());
    }

    std::ostringstream buffer;
    buffer << input.rdbuf();
    return buffer.str();
}

std::string error_to_string(NSError *error) {
    if (error == nil) {
        return {};
    }
    NSString *description = [error localizedDescription];
    const char *utf8 = description == nil ? nullptr : [description UTF8String];
    return utf8 == nullptr ? std::string{} : std::string(utf8);
}

NSString *ns_string(const std::string &value) {
    return [NSString stringWithUTF8String:value.c_str()];
}

NSUInteger choose_power_of_two_threads(NSUInteger max_threads, NSUInteger preferred) {
    NSUInteger capped = std::min(max_threads, preferred);
    NSUInteger value = 1;
    while (value * 2 <= capped) {
        value *= 2;
    }
    return value;
}

const char *shader_file_for_kernel(MetalQ4Kernel kernel) {
    switch (kernel) {
        case MetalQ4Kernel::Naive:
            return "q4_0_matvec_naive.metal";
        case MetalQ4Kernel::Rowgroup:
            return "q4_0_matvec_rowgroup.metal";
    }
    return "";
}

const char *function_for_kernel(MetalQ4Kernel kernel) {
    switch (kernel) {
        case MetalQ4Kernel::Naive:
            return "q4_0_matvec_naive";
        case MetalQ4Kernel::Rowgroup:
            return "q4_0_matvec_rowgroup";
    }
    return "";
}

} // namespace

const char *to_string(MetalQ4Kernel kernel) {
    switch (kernel) {
        case MetalQ4Kernel::Naive:
            return "naive";
        case MetalQ4Kernel::Rowgroup:
            return "rowgroup";
    }
    return "unknown";
}

MetalQ4Kernel parse_kernel_name(const std::string &name) {
    if (name == "naive") {
        return MetalQ4Kernel::Naive;
    }
    if (name == "rowgroup") {
        return MetalQ4Kernel::Rowgroup;
    }
    throw std::runtime_error("invalid --kernel value: expected naive or rowgroup");
}

struct MetalQ4Matvec::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pipeline = nil;
    uint32_t n = 0;
    uint32_t k = 0;
    MetalQ4Kernel kernel = MetalQ4Kernel::Naive;
    NSUInteger rowgroup_threads = 1;
};

MetalQ4Matvec::MetalQ4Matvec(MetalContext &context,
                             uint32_t n,
                             uint32_t k,
                             MetalQ4Kernel kernel,
                             std::string shader_directory)
    : impl_(std::make_unique<Impl>()) {
    if (n == 0) {
        throw std::runtime_error("--n must be greater than zero");
    }
    if (k == 0 || k % kQ40BlockSize != 0) {
        throw std::runtime_error("--k must be greater than zero and a multiple of 32");
    }

    @autoreleasepool {
        impl_->device = (__bridge id<MTLDevice>)context.device_handle();
        impl_->queue = (__bridge id<MTLCommandQueue>)context.command_queue_handle();
        impl_->n = n;
        impl_->k = k;
        impl_->kernel = kernel;

        const std::filesystem::path shader_path =
            std::filesystem::path(shader_directory) / shader_file_for_kernel(kernel);
        const std::string source_text = read_text_file(shader_path);
        NSString *source = [[NSString alloc] initWithBytes:source_text.data()
                                                    length:source_text.size()
                                                  encoding:NSUTF8StringEncoding];

        NSError *library_error = nil;
        id<MTLLibrary> library = [impl_->device newLibraryWithSource:source
                                                             options:nil
                                                               error:&library_error];
        if (library == nil) {
            throw std::runtime_error("failed to compile Metal shader " + shader_path.string() + ": " +
                                     error_to_string(library_error));
        }

        id<MTLFunction> function = [library newFunctionWithName:ns_string(function_for_kernel(kernel))];
        if (function == nil) {
            throw std::runtime_error("failed to find Metal function " +
                                     std::string(function_for_kernel(kernel)));
        }

        NSError *pipeline_error = nil;
        impl_->pipeline = [impl_->device newComputePipelineStateWithFunction:function
                                                                       error:&pipeline_error];
        if (impl_->pipeline == nil) {
            throw std::runtime_error("failed to create Metal compute pipeline: " +
                                     error_to_string(pipeline_error));
        }

        if ([impl_->pipeline maxTotalThreadsPerThreadgroup] == 0) {
            throw std::runtime_error("Metal pipeline reports zero max threads per threadgroup");
        }
        impl_->rowgroup_threads =
            choose_power_of_two_threads([impl_->pipeline maxTotalThreadsPerThreadgroup], 256);
    }
}

MetalQ4Matvec::~MetalQ4Matvec() = default;

size_t MetalQ4Matvec::expected_weight_bytes() const {
    return static_cast<size_t>(impl_->n) * (impl_->k / kQ40BlockSize) * kQ40BlockBytes;
}

MetalQ4MatvecResult MetalQ4Matvec::run(const std::vector<uint8_t> &qweights,
                                       const std::vector<float> &x,
                                       uint32_t reps) {
    if (qweights.size() != expected_weight_bytes()) {
        throw std::runtime_error("qweight byte count does not match N x K Q4_0 layout");
    }
    if (x.size() != impl_->k) {
        throw std::runtime_error("input vector length does not match K");
    }
    if (reps == 0) {
        throw std::runtime_error("--reps must be greater than zero");
    }

    MetalQ4MatvecResult result;
    result.y.resize(impl_->n);
    result.latency_ms.reserve(reps);

    @autoreleasepool {
        id<MTLBuffer> w_buffer = [impl_->device newBufferWithBytes:qweights.data()
                                                            length:qweights.size()
                                                           options:MTLResourceStorageModeShared];
        id<MTLBuffer> x_buffer = [impl_->device newBufferWithBytes:x.data()
                                                            length:x.size() * sizeof(float)
                                                           options:MTLResourceStorageModeShared];
        id<MTLBuffer> y_buffer = [impl_->device newBufferWithLength:result.y.size() * sizeof(float)
                                                            options:MTLResourceStorageModeShared];

        if (w_buffer == nil || x_buffer == nil || y_buffer == nil) {
            throw std::runtime_error("failed to allocate one or more Metal buffers");
        }

        MatvecParams params = {
            impl_->n,
            impl_->k,
            impl_->k / kQ40BlockSize,
            kQ40BlockBytes,
            static_cast<uint32_t>(impl_->rowgroup_threads),
        };

        uint32_t gpu_timing_count = 0;
        uint32_t host_timing_count = 0;

        for (uint32_t rep = 0; rep < reps; ++rep) {
            id<MTLCommandBuffer> command_buffer = [impl_->queue commandBuffer];
            if (command_buffer == nil) {
                throw std::runtime_error("failed to create Metal command buffer");
            }

            auto host_start = std::chrono::high_resolution_clock::now();

            id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
            if (encoder == nil) {
                throw std::runtime_error("failed to create Metal compute command encoder");
            }

            [encoder setComputePipelineState:impl_->pipeline];
            [encoder setBuffer:w_buffer offset:0 atIndex:0];
            [encoder setBuffer:x_buffer offset:0 atIndex:1];
            [encoder setBuffer:y_buffer offset:0 atIndex:2];
            [encoder setBytes:&params length:sizeof(params) atIndex:3];

            if (impl_->kernel == MetalQ4Kernel::Naive) {
                const NSUInteger max_threads = [impl_->pipeline maxTotalThreadsPerThreadgroup];
                const NSUInteger tpg = std::min<NSUInteger>(choose_power_of_two_threads(max_threads, 256),
                                                            std::max<NSUInteger>(1, impl_->n));
                [encoder dispatchThreads:MTLSizeMake(impl_->n, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
            } else {
                [encoder dispatchThreadgroups:MTLSizeMake(impl_->n, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(impl_->rowgroup_threads, 1, 1)];
            }

            [encoder endEncoding];
            [command_buffer commit];
            [command_buffer waitUntilCompleted];

            auto host_end = std::chrono::high_resolution_clock::now();

            if ([command_buffer status] == MTLCommandBufferStatusError) {
                throw std::runtime_error("Metal command buffer failed: " +
                                         error_to_string([command_buffer error]));
            }

            double elapsed_ms = std::chrono::duration<double, std::milli>(host_end - host_start).count();
            bool used_gpu_timing = false;
            if ([command_buffer GPUStartTime] > 0.0 &&
                [command_buffer GPUEndTime] >= [command_buffer GPUStartTime]) {
                elapsed_ms = ([command_buffer GPUEndTime] - [command_buffer GPUStartTime]) * 1000.0;
                used_gpu_timing = true;
            }

            if (used_gpu_timing) {
                ++gpu_timing_count;
            } else {
                ++host_timing_count;
            }
            result.latency_ms.push_back(elapsed_ms);
        }

        std::memcpy(result.y.data(), [y_buffer contents], result.y.size() * sizeof(float));

        if (gpu_timing_count == reps) {
            result.timing_source = "Metal command-buffer GPU timestamps";
        } else if (host_timing_count == reps) {
            result.timing_source = "host high-resolution wall-clock";
        } else {
            result.timing_source = "mixed Metal GPU timestamps and host wall-clock";
        }
    }

    return result;
}

} // namespace metalq4
