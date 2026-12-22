#include "n64-engine/cpp/renderer.hpp"
#include "n64-engine/src/bridge.rs.h"
#include "rdp_device.hpp"
#include "context.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace n64 {
static_assert(sizeof(RDP::RGBA) == sizeof(std::uint32_t), "RGBA must be 4 bytes");
static_assert(offsetof(RDP::RGBA, r) == 0 && offsetof(RDP::RGBA, g) == 1 &&
              offsetof(RDP::RGBA, b) == 2 && offsetof(RDP::RGBA, a) == 3,
              "RGBA layout must match packed little-endian RGBA32");

static bool is_state_command(unsigned op) {
    return (op >= 0x2a && op <= 0x2f) || (op >= 0x37 && op <= 0x3f);
}

static std::uint32_t scissor_area(const std::uint32_t* scissor) {
    const auto x0 = ((scissor[0] >> 12) & 4095) >> 2;
    const auto y0 = (scissor[0] & 4095) >> 2;
    const auto x1 = ((scissor[1] >> 12) & 4095) >> 2;
    const auto y1 = (scissor[1] & 4095) >> 2;
    return (x1 > x0 && y1 > y0) ? (x1 - x0) * (y1 - y0) : 5000;
}

static void copy_colors_rgba(rust::Slice<std::uint32_t> out,
                             const std::vector<RDP::RGBA>& colors) {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ || defined(_WIN32)
    std::memcpy(out.data(), colors.data(), colors.size() * sizeof(std::uint32_t));
#else
    for (std::size_t i = 0; i < colors.size(); ++i) {
        const auto& p = colors[i];
        out[i] = std::uint32_t(p.r) | (std::uint32_t(p.g) << 8) |
                 (std::uint32_t(p.b) << 16) | (std::uint32_t(p.a) << 24);
    }
#endif
}

struct Renderer::Impl {
    // Destruction runs in reverse order: processor, device, then Vulkan instance.
    Vulkan::Context context;
    Vulkan::Device device;
    std::unique_ptr<RDP::CommandProcessor> processor;
    rust::Slice<std::uint8_t> ram;
    std::vector<std::uint32_t> commands;
    std::vector<RDP::RGBA> colors;
    std::uint32_t region = 5000;
    std::uint64_t pending_timeline = 0;
    // Hardware state commands, followed by eight tile descriptors and sizes.
    std::array<std::uint32_t, 160> state{};

    void remember(const std::uint32_t* words, unsigned op) {
        unsigned slot;
        if (is_state_command(op)) slot = op * 2;
        else if (op == 0x35) slot = 128 + ((words[1] >> 24) & 7) * 2;
        else if (op == 0x32 || op == 0x30 || op == 0x33 || op == 0x34)
            slot = 144 + ((words[1] >> 24) & 7) * 2;
        else return;
        state[slot] = slot >= 144 ? (words[0] & 0x00ffffff) | 0x32000000 : words[0];
        state[slot + 1] = words[1];
    }

    explicit Impl(rust::Slice<std::uint8_t> memory) : ram(memory) {
        if (!Vulkan::Context::init_loader(nullptr) ||
            !context.init_instance_and_device(nullptr, 0, nullptr, 0))
            throw std::runtime_error("N64 requires a compatible Vulkan device");
        device.set_context(context);
        processor = std::make_unique<RDP::CommandProcessor>(device, ram.data(), 0,
            ram.size(), ram.size() / 2,
            RDP::COMMAND_PROCESSOR_FLAG_HOST_VISIBLE_HIDDEN_RDRAM_BIT |
            RDP::COMMAND_PROCESSOR_FLAG_HOST_VISIBLE_TMEM_BIT);
        if (!processor->device_is_supported())
            throw std::runtime_error("GPU does not support paraLLEl-RDP requirements");
        commands.reserve(65536);
    }
};

Renderer::Renderer(rust::Slice<std::uint8_t> ram) : impl(std::make_unique<Impl>(ram)) {}
Renderer::~Renderer() = default;

std::unique_ptr<Renderer> create_renderer(rust::Slice<std::uint8_t> ram) {
    if ((ram.size() != 0x400000 && ram.size() != 0x800000) ||
        reinterpret_cast<std::uintptr_t>(ram.data()) % 65536 != 0)
        throw std::runtime_error("Invalid N64 RDRAM allocation");
    return std::make_unique<Renderer>(ram);
}

void Renderer::synchronize() {
    impl->processor->idle();
    impl->pending_timeline = 0;
}

void Renderer::wait_pending() {
    if (impl->pending_timeline != 0) {
        const auto timeline = impl->pending_timeline;
        impl->pending_timeline = 0;
        impl->processor->wait_for_timeline(timeline);
    }
}

void Renderer::set_register(std::uint32_t i, std::uint32_t v) {
    if (i < 14) impl->processor->set_vi_register(static_cast<RDP::VIRegister>(i), v);
}

std::uint64_t Renderer::process(rust::Slice<const std::uint8_t> dmem,
                                rust::Slice<std::uint32_t> regs) {
    if (regs.size() != 8 || dmem.size() < 4096)
        throw std::runtime_error("Invalid RDP register or DMEM span");
    const auto current = regs[2] & 0xfffff8u;
    const auto end = regs[1] & 0xfffff8u;
    if (end <= current) return 0;
    if ((end - current) / 4 + impl->commands.size() > 65536)
        throw std::runtime_error("RDP command buffer limit exceeded");
    if (regs[3] & 1) {
        for (auto address = current; address < end; address += 4) {
            const auto a = address & 4095;
            impl->commands.push_back(
                (std::uint32_t(dmem[a]) << 24) | (std::uint32_t(dmem[a + 1]) << 16) |
                (std::uint32_t(dmem[a + 2]) << 8) | dmem[a + 3]);
        }
    } else {
        if (end > impl->ram.size())
            throw std::runtime_error("RDP DMA outside RDRAM");
        const auto words = (end - current) / 4;
        const auto base = impl->commands.size();
        impl->commands.resize(base + words);
        std::memcpy(impl->commands.data() + base, impl->ram.data() + current,
                    words * sizeof(std::uint32_t));
    }
    regs[2] = regs[1];
    static constexpr auto lengths = [] {
        std::array<unsigned, 64> a{};
        for (auto& n : a) n = 2;
        a[8] = 8; a[9] = 12; a[10] = 24; a[11] = 28;
        a[12] = 24; a[13] = 28; a[14] = 40; a[15] = 44;
        a[36] = 4; a[37] = 4;
        return a;
    }();
    std::size_t consumed = 0;
    const auto total = impl->commands.size();
    std::uint64_t timer = 0;
    while (consumed + 2 <= total) {
        const auto* words = impl->commands.data() + consumed;
        const auto op = (words[0] >> 24) & 63;
        const auto count = lengths[op];
        if (consumed + count > total) break;
        if (op >= 8) impl->processor->enqueue_command(count, words);
        impl->remember(words, op);
        if (op == 0x2d) impl->region = scissor_area(words);
        if (op == 0x29) {
            // Defer host wait until DP interrupt fires so CPU/RSP overlap GPU work.
            impl->pending_timeline = impl->processor->signal_timeline();
            timer = impl->region;
        }
        consumed += count;
    }
    if (consumed == total) {
        impl->commands.clear();
    } else if (consumed != 0) {
        const auto rem = total - consumed;
        std::memmove(impl->commands.data(), impl->commands.data() + consumed,
                     rem * sizeof(std::uint32_t));
        impl->commands.resize(rem);
    }
    return timer;
}

VideoDims Renderer::scanout(bool render, rust::Slice<std::uint32_t> out) {
    if (!render) {
        // Skipped presentation still retires GPU resources and advances VI noise.
        impl->processor->set_frame_index(impl->processor->get_frame_index() + 1);
        impl->processor->begin_frame_context();
        return VideoDims{0, 0, 0};
    }
    unsigned width = 0, height = 0;
    impl->processor->scanout_sync(impl->colors, width, height);
    impl->pending_timeline = 0;
    const auto count = std::size_t(width) * height;
    if (width > 2048 || height > 2048 || impl->colors.size() != count)
        throw std::runtime_error("Invalid N64 scanout dimensions");
    if (count > out.size()) {
        return VideoDims{width, height, static_cast<std::uint32_t>(count)};
    }
    if (count != 0) copy_colors_rgba(out, impl->colors);
    impl->processor->begin_frame_context();
    return VideoDims{width, height, 0};
}

void Renderer::copy_scanout(rust::Slice<std::uint32_t> out) {
    if (out.size() < impl->colors.size())
        throw std::runtime_error("Scanout destination too small");
    if (!impl->colors.empty()) copy_colors_rgba(out, impl->colors);
    impl->processor->begin_frame_context();
}

RendererMeta Renderer::capture(rust::Slice<std::uint32_t> registers,
                               rust::Slice<std::uint32_t> pending,
                               rust::Slice<std::uint8_t> hidden_ram,
                               rust::Slice<std::uint8_t> tmem) {
    synchronize();
    const auto hidden_size = impl->processor->get_hidden_rdram_size();
    const auto unread = impl->commands.size();
    if (registers.size() != 160 || pending.size() < unread ||
        hidden_ram.size() != hidden_size || tmem.size() != 4096)
        throw std::runtime_error("Invalid RDP capture buffer layout");
    std::memcpy(registers.data(), impl->state.data(), 160 * sizeof(std::uint32_t));
    if (unread != 0)
        std::memcpy(pending.data(), impl->commands.data(), unread * sizeof(std::uint32_t));
    auto* hidden = static_cast<const std::uint8_t*>(impl->processor->begin_read_hidden_rdram());
    auto* tmem_ptr = static_cast<const std::uint8_t*>(impl->processor->get_tmem());
    if (!hidden || !tmem_ptr) throw std::runtime_error("Cannot map RDP snapshot memory");
    std::memcpy(hidden_ram.data(), hidden, hidden_size);
    std::memcpy(tmem.data(), tmem_ptr, 4096);
    return RendererMeta{
        static_cast<std::uint32_t>(unread),
        impl->processor->get_frame_index(),
        impl->processor->get_primitive_index(),
    };
}

void Renderer::restore(rust::Slice<const std::uint32_t> registers,
                       rust::Slice<const std::uint32_t> pending,
                       rust::Slice<const std::uint8_t> hidden_ram,
                       rust::Slice<const std::uint8_t> tmem,
                       std::uint32_t frame_index,
                       std::uint32_t primitive_index) {
    if (registers.size() != 160 || pending.size() > 43 || tmem.size() != 4096 ||
        hidden_ram.size() != impl->processor->get_hidden_rdram_size())
        throw std::runtime_error("Invalid RDP snapshot layout");
    // Validate all commands before submitting any work.
    for (unsigned i = 0; i < 160; i += 2) {
        const auto w = registers[i];
        if (!w && !registers[i + 1]) continue;
        const unsigned op = (w >> 24) & 63;
        const unsigned expected = i < 128 ? i / 2 : i < 144 ? 0x35 : 0x32;
        if (op != expected || (i < 128 && !is_state_command(op)) ||
            (i >= 128 && ((registers[i + 1] >> 24) & 7) != (i % 16) / 2))
            throw std::runtime_error("Invalid RDP snapshot command");
    }
    synchronize();
    std::memcpy(impl->state.data(), registers.data(), 160 * sizeof(std::uint32_t));
    for (unsigned i = 0; i < 160; i += 2) {
        if (impl->state[i] || impl->state[i + 1])
            impl->processor->enqueue_command(2, impl->state.data() + i);
    }
    synchronize();
    auto* hidden = impl->processor->begin_read_hidden_rdram();
    auto* tmem_ptr = impl->processor->get_tmem();
    if (!hidden || !tmem_ptr) throw std::runtime_error("Cannot map RDP snapshot memory");
    std::memcpy(hidden, hidden_ram.data(), hidden_ram.size());
    std::memcpy(tmem_ptr, tmem.data(), tmem.size());
    impl->processor->end_write_hidden_rdram();
    impl->processor->end_write_tmem();
    impl->processor->set_frame_index(frame_index);
    impl->processor->set_primitive_index(primitive_index);
    impl->commands.assign(pending.begin(), pending.end());
    impl->region = scissor_area(impl->state.data() + 0x2d * 2);
}
}
