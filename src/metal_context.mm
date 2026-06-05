#include "metal_context.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdexcept>

namespace metalq4 {

struct MetalContext::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    std::string device_name;
};

static std::string to_string(NSString *value) {
    if (value == nil) {
        return {};
    }
    const char *utf8 = [value UTF8String];
    return utf8 == nullptr ? std::string{} : std::string(utf8);
}

MetalContext::MetalContext() : impl_(std::make_unique<Impl>()) {
    @autoreleasepool {
        impl_->device = MTLCreateSystemDefaultDevice();
        if (impl_->device == nil) {
            throw std::runtime_error("Metal is unavailable: MTLCreateSystemDefaultDevice returned nil");
        }

        impl_->queue = [impl_->device newCommandQueue];
        if (impl_->queue == nil) {
            throw std::runtime_error("Metal is unavailable: failed to create MTLCommandQueue");
        }

        impl_->device_name = to_string([impl_->device name]);
    }
}

MetalContext::~MetalContext() = default;
MetalContext::MetalContext(MetalContext &&) noexcept = default;
MetalContext &MetalContext::operator=(MetalContext &&) noexcept = default;

const std::string &MetalContext::device_name() const {
    return impl_->device_name;
}

void *MetalContext::device_handle() const {
    return (__bridge void *)impl_->device;
}

void *MetalContext::command_queue_handle() const {
    return (__bridge void *)impl_->queue;
}

} // namespace metalq4
