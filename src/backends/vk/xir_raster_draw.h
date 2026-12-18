#pragma once

#include <array>
#include <volk.h>
#include <luisa/backends/ext/raster_cmd.h>
#include "buffer.h"

namespace lc::vk {

class CommandBuffer;
class RasterShader;

// One recording batch owns all views and framebuffers through its retirement
// pool. Reuse a framebuffer only inside that batch, never across image lifetimes.
class XIRRasterDraw {
private:
    VkFramebuffer _framebuffer{};
    VkExtent2D _extent{};
    std::array<luisa::compute::Argument::Texture, 9u> _attachments{};
    uint32_t _count{};
    uint8_t _samples{};
    std::array<size_t, 8u> _multisample_indices{};
    BufferView _counter;
    BufferView _data;

    // Valid only until vkCmdEndRenderPass. Empty draws preserve this state.
    const luisa::compute::DrawRasterSceneCommand *_previous{};
    std::array<uint32_t, 4u> _strides{};
    std::array<VkBuffer, 4u> _buffers{};
    std::array<VkDeviceSize, 4u> _offsets{};
    VkBuffer _indices{};
    VkDeviceSize _index_offset{};
    VkIndexType _index_type{};
    uint32_t _object{};
    uint32_t _base_instance{};

    void _prepare_framebuffer(CommandBuffer &cmd, const luisa::compute::DrawRasterSceneCommand &draw,
                              VkRenderPass pass) noexcept;
    void _read_prints(CommandBuffer &cmd, const RasterShader &shader) const noexcept;

public:
    [[nodiscard]] static bool can_merge(const RasterShader &shader, const luisa::compute::DrawRasterSceneCommand &draw) noexcept;
    static void preprocess(CommandBuffer &cmd, const RasterShader &shader,
                           const luisa::compute::DrawRasterSceneCommand &draw) noexcept;
    void bind_printers(CommandBuffer &cmd, VkDescriptorSet set, uint32_t &index) noexcept;
    void encode(CommandBuffer &cmd, RasterShader &shader,
                const luisa::compute::DrawRasterSceneCommand &draw, bool last) noexcept;
};

}// namespace lc::vk
