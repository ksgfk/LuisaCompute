#pragma once

#include <luisa/runtime/raster/raster_state.h>

namespace lc::raster {
using luisa::compute::RasterState;

[[nodiscard]] inline constexpr uint8_t color_mask(uint32_t color_count) noexcept {
    return static_cast<uint8_t>((1u << color_count) - 1u);
}

// Canonicalize fields that do not affect pipeline creation. Stencil reference
// is dynamic and must be set at draw time, even after a pipeline cache hit.
[[nodiscard]] inline RasterState pipeline_state(RasterState state, uint32_t color_count) noexcept {
    auto &blend = state.blend_state;
    blend.target_mask &= color_mask(color_count);
    if (!blend.enable_blend || !blend.target_mask) { blend = {}; }
    if (!state.depth_state.enable_depth) { state.depth_state = {}; }
    if (!state.stencil_state.enable_stencil) { state.stencil_state = {}; }
    state.stencil_state.reference = 0u;
    return state;
}

}// namespace lc::raster
