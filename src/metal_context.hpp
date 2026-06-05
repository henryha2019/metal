#pragma once

#include <memory>
#include <string>

namespace metalq4 {

class MetalContext {
public:
    MetalContext();
    ~MetalContext();

    MetalContext(const MetalContext &) = delete;
    MetalContext &operator=(const MetalContext &) = delete;

    MetalContext(MetalContext &&) noexcept;
    MetalContext &operator=(MetalContext &&) noexcept;

    const std::string &device_name() const;

    void *device_handle() const;
    void *command_queue_handle() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace metalq4
