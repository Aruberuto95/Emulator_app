#pragma once
#include "rust/cxx.h"
#include <memory>
#include <cstdint>

namespace n64 {
struct VideoDims;
struct RendererMeta;
class Renderer {
public:
    explicit Renderer(rust::Slice<std::uint8_t> rdram);
    ~Renderer();
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;
    std::uint64_t process(rust::Slice<const std::uint8_t> dmem, rust::Slice<std::uint32_t> registers);
    void set_register(std::uint32_t index, std::uint32_t value);
    void wait_pending();
    VideoDims scanout(bool render, rust::Slice<std::uint32_t> out);
    void copy_scanout(rust::Slice<std::uint32_t> out);
    void synchronize();
    RendererMeta capture(rust::Slice<std::uint32_t> registers,
                         rust::Slice<std::uint32_t> pending,
                         rust::Slice<std::uint8_t> hidden_ram,
                         rust::Slice<std::uint8_t> tmem);
    void restore(rust::Slice<const std::uint32_t> registers,
                 rust::Slice<const std::uint32_t> pending,
                 rust::Slice<const std::uint8_t> hidden_ram,
                 rust::Slice<const std::uint8_t> tmem,
                 std::uint32_t frame_index,
                 std::uint32_t primitive_index);
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
std::unique_ptr<Renderer> create_renderer(rust::Slice<std::uint8_t> rdram);
}
